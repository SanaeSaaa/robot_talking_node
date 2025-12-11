#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import wave

import rospy
from std_msgs.msg import Int8, String
import sounddevice as sd
import numpy as np
import dashscope

# 默认使用北京地域，可被参数 api_url 覆盖
dashscope.base_http_api_url = 'https://dashscope.aliyuncs.com/api/v1'


class WhisperVoiceNode:
    """
    用阿里云 Qwen3-ASR 替代本地 Whisper 的语音识别节点。
    已修复同步问题：严格等待 TTS 播放完成后再启动下一次录音
    """
    def __init__(self):
        # 初始化 ROS1 节点（节点名保持原来的 whisper_voice_node）
        rospy.init_node('whisper_voice_node', anonymous=True)

        # ========= 基本录音参数（保持原参数名，方便在 launch 里配置） =========
        self.model_size = rospy.get_param('~model_size', 'base')  # 仅保留兼容意义
        self.duration = rospy.get_param('~recording_duration', 5)
        self.fs = rospy.get_param('~sample_rate', 16000)

        # 录音临时文件路径（可在 launch 里用 temp_audio_path 配置）
        self.temp_audio_path = rospy.get_param(
            '~temp_audio_path',
            '/tmp/qwen_asr_input.wav'
        )

        # ========= 阿里云 Qwen3-ASR 相关配置，从参数服务器读取 =========
        self.api_url = rospy.get_param(
            '~api_url',
            'https://dashscope.aliyuncs.com/api/v1'
        )
        dashscope.base_http_api_url = self.api_url

        self.api_key = rospy.get_param('~api_key', '')
        self.asr_model = rospy.get_param(
            '~model',
            'qwen3-asr-flash'
        )
        self.language = rospy.get_param('~language', '')
        self.enable_itn = rospy.get_param('~enable_itn', True)

        if not self.api_key:
            rospy.logerr("未从参数 '~api_key' 读取到阿里云 API Key，无法调用 Qwen3-ASR！")
        else:
            rospy.loginfo(
                f"Qwen3-ASR 配置完成: api_url={self.api_url}, model={self.asr_model}"
            )

        # ========= 核心状态 =========
        self.awake_flag = 0          # 0: 休眠, 1: 唤醒
        self.is_processing = False   # 标记是否处于“提问→回答”流程中

        # ========= 话题订阅 / 发布 =========
        # 唤醒信号
        self.awake_flag_sub = rospy.Subscriber(
            'awake_flag',
            Int8,
            self.awake_flag_callback,
            queue_size=10
        )

        # 识别结果发布给 LLM（保持话题名 llm/input 不变）
        self.voice_result_pub = rospy.Publisher(
            'llm/input',
            String,
            queue_size=10
        )

        # 🔹 新增：发布给“机器人移动”逻辑的指令（只是发布文字，别人去实现真正移动）
        self.motion_cmd_pub = rospy.Publisher(
            'robot_move_cmd',     # 话题名你可以在 launch 里统一约定
            String,
            queue_size=10
        )

        # TTS 播报完成信号（关键：用于同步录音时机）
        self.answer_done_sub = rospy.Subscriber(
            'llm/answer_done',
            String,
            self.answer_done_callback,
            queue_size=10
        )

        rospy.loginfo("Qwen3-ASR 语音识别节点已启动，等待唤醒信号...")

    # ----------------------------------------------------------------------
    # 回调与流程控制
    # ----------------------------------------------------------------------
    def awake_flag_callback(self, msg: Int8):
        """处理唤醒 / 休眠信号，唤醒时启动首次录音"""
        previous_flag = self.awake_flag
        self.awake_flag = msg.data

        if self.awake_flag == 1 and previous_flag == 0:
            rospy.loginfo("已唤醒，启动首次录音（请说话...）")
            # 唤醒后立即启动首次录音（仅在未处理中时）
            if not self.is_processing:
                self.record_and_recognize()
        elif self.awake_flag == 0 and previous_flag == 1:
            rospy.loginfo("已休眠，停止语音识别")
            # 休眠时强制重置流程状态
            self.is_processing = False

    def answer_done_callback(self, msg: String):
        """
        收到 TTS 回答完成信号，本轮会话结束，等待下一次唤醒

        注意：只对“走对话流程”的情况有效；
        如果是移动指令那条路，我们在发布移动指令后已经把 is_processing 置回 False 了。
        """
        if self.is_processing:
            rospy.loginfo("机器人回答完成，本轮会话结束，等待下一次唤醒")
            self.is_processing = False

    # ----------------------------------------------------------------------
    # 录音与文件保存
    # ----------------------------------------------------------------------
    def _save_wav(self, audio: np.ndarray, path: str):
        """把 float32 [-1, 1] 的音频保存为 16kHz/16bit 单声道 WAV 文件"""
        audio = np.clip(audio, -1.0, 1.0)
        audio_int16 = (audio * 32767).astype(np.int16)

        os.makedirs(os.path.dirname(path), exist_ok=True)

        with wave.open(path, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # 16bit = 2 bytes
            wf.setframerate(self.fs)
            wf.writeframes(audio_int16.tobytes())

    # ----------------------------------------------------------------------
    # 调用阿里云 Qwen3-ASR
    # ----------------------------------------------------------------------
    def _call_qwen_asr(self, wav_path: str) -> str:
        """调用阿里云 qwen3-asr-flash 进行识别，返回文字"""
        if not self.api_key:
            rospy.logerr("未配置 api_key 参数，无法调用 Qwen3-ASR 接口")
            return ""

        audio_file_uri = "file://" + os.path.abspath(wav_path)

        messages = [
            {
                "role": "system",
                "content": [{"text": ""}]
            },
            {
                "role": "user",
                "content": [{"audio": audio_file_uri}]
            }
        ]

        asr_options = {
            "enable_itn": self.enable_itn
        }
        if self.language:
            asr_options["language"] = self.language

        rospy.loginfo(
            f"调用 Qwen3-ASR 识别，模型: {self.asr_model}, 文件: {audio_file_uri}"
        )

        try:
            response = dashscope.MultiModalConversation.call(
                api_key=self.api_key,
                model=self.asr_model,
                messages=messages,
                result_format="message",
                asr_options=asr_options
            )
        except Exception as e:
            rospy.logerr(f"调用 Qwen3-ASR 失败: {e}")
            return ""

        data = getattr(response, "output", response)

        try:
            choices = data["choices"]
            content_list = choices[0]["message"]["content"]
            text = content_list[0].get("text", "").strip()
            return text
        except Exception as e:
            rospy.logerr(
                f"解析 Qwen3-ASR 返回结果失败: {e}, 原始返回: {response}"
            )
            return ""

    # ----------------------------------------------------------------------
    # 意图判断 + 分发
    # ----------------------------------------------------------------------
    def _is_motion_command(self, text: str) -> bool:
        """
        判断这段文本是不是“让机器人移动”的指令。

        现在先留空，直接返回 False。
        后面可以在这里实现：
          - 关键词规则（前进、后退、左转、右转、走到XXX 等）
          - 或者调用大模型做意图分类 + 数据解析
        """
        # TODO: 在这里实现具体的移动指令识别逻辑
        return False

    def _handle_motion_command(self, text: str):
        """
        把“移动相关”的指令发送给机器人运动模块。
        这里你只负责把原始文本发出去，真正的运动由别的节点来实现。
        """
        rospy.loginfo(f"识别到移动相关指令，发布到 robot_move_cmd: {text}")
        msg = String()
        msg.data = text
        self.motion_cmd_pub.publish(msg)

    # ----------------------------------------------------------------------
    # 主流程：录音 → 保存文件 → 调用 ASR → 发布结果
    # ----------------------------------------------------------------------
    def record_and_recognize(self):
        """执行录音→识别→发布结果的完整流程，仅在处理状态为 False 时执行"""
        if self.is_processing:
            rospy.logdebug("当前正在处理中，跳过重复录音")
            return

        self.is_processing = True  # 标记为处理中，阻止重复触发
        rospy.loginfo(f"开始录音（{self.duration} 秒，请说话...）")

        try:
            # 录音
            recording = sd.rec(
                int(self.duration * self.fs),
                samplerate=self.fs,
                channels=1,
                dtype=np.float32
            )
            sd.wait()  # 等待录音结束

            audio = recording[:, 0]

            # 保存为临时 wav 文件
            self._save_wav(audio, self.temp_audio_path)

            # 调用阿里云 ASR
            rospy.loginfo("录音结束，开始调用 Qwen3-ASR 识别...")
            text = self._call_qwen_asr(self.temp_audio_path)

            if not text:
                rospy.loginfo("未识别到有效语音，等待下一次触发")
                # 未识别到内容时，手动重置状态（允许重新录音）
                self.is_processing = False
                return

            rospy.loginfo(f"识别结果: {text}")

            # 在这里做“分流”：移动指令 vs 对话指令
            if self._is_motion_command(text):
                # 是移动类指令：发给运动模块
                self._handle_motion_command(text)
                # 对于这类指令，通常没有 TTS 回复，所以这里直接结束本轮
                self.is_processing = False
            else:
                # 普通对话：发给 LLM 节点继续处理（再走 TTS）
                msg = String()
                msg.data = text
                self.voice_result_pub.publish(msg)
                # 此时不重置 is_processing，需等待 TTS 完成信号（llm/answer_done）

        except Exception as e:
            rospy.logerr(f"录音或识别流程出错: {str(e)}")
            # 出错时重置状态，允许重新尝试
            self.is_processing = False

    # ----------------------------------------------------------------------
    # 运行
    # ----------------------------------------------------------------------
    def spin(self):
        rospy.spin()


if __name__ == '__main__':
    try:
        node = WhisperVoiceNode()
        node.spin()
    except rospy.ROSInterruptException:
        pass
