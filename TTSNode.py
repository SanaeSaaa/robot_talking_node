#!/home/zengxin/voice_ws/src/xf_mic_asr_offline_vm/venv_ros1/bin/python3
# -*- coding: utf-8 -*-

import rospy
from std_msgs.msg import String

import os
import json
import tempfile
import subprocess

import requests


class TextToSpeechNode:
    def __init__(self):
        # 初始化 ROS1 节点
        rospy.init_node('text_to_speech', anonymous=True)

        # 创建发布者（发布“回答完成”信号）
        self.answer_done_pub = rospy.Publisher(
            'llm/answer_done',
            String,
            queue_size=10
        )

        # 创建订阅者（订阅 LLM 最终回答文本）
        rospy.Subscriber(
            'llm/final_answer',
            String,
            self.llm_answer_callback
        )

        # ===== 新增：订阅人脸识别发来的姓名 =====
        # 人脸识别节点只需要向该话题发布 String，例如 "张三"
        rospy.Subscriber(
            'face/name',          # 如果你的人脸识别话题名不同，这里改成一致即可
            String,
            self.face_name_callback
        )

        # ===== 阿里云百炼 TTS 配置 =====
        # 默认使用北京地域的 url
        self.api_url = rospy.get_param(
            "~api_url",
            "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
        )
        # 模型名
        self.model = rospy.get_param("~model", "qwen3-tts-flash")
        # 声音、语言类型（可以在 launch 里通过参数改）
        self.voice = rospy.get_param("~voice", "Cherry")
        self.language_type = rospy.get_param("~language_type", "Chinese")

        # 从环境变量或 ROS 参数中读取 API Key
        self.api_key = os.environ.get("DASHSCOPE_API_KEY")
        if not self.api_key:
            self.api_key = rospy.get_param("~api_key", "")

        if not self.api_key:
            rospy.logwarn("未找到 DASHSCOPE_API_KEY 环境变量，也未在参数 ~api_key 中指定，将在请求时失败。")

        rospy.loginfo("TTS 节点启动：订阅 /llm/final_answer 和 /face/name，完成后发布 /llm/answer_done（使用阿里云 HTTP TTS）")

    # ====== 下面是 HTTP 请求 + 播放的核心逻辑 ======
    def synthesize_and_play(self, text):
        """调用阿里云 TTS，将文字转成语音并在本机播放"""
        if not self.api_key:
            raise RuntimeError("未配置 API Key")

        headers = {
            "Authorization": "Bearer " + self.api_key,
            "Content-Type": "application/json"
        }

        payload = {
            "model": self.model,
            "input": {
                "text": text,
                "voice": self.voice,
                "language_type": self.language_type
            }
        }

        rospy.loginfo("向阿里云百炼 TTS 发送请求中...")
        try:
            resp = requests.post(
                self.api_url,
                headers=headers,
                data=json.dumps(payload),
                timeout=60
            )
        except Exception as e:
            raise RuntimeError("请求阿里云 TTS 接口失败: %s" % str(e))

        if resp.status_code != 200:
            raise RuntimeError(
                "阿里云 TTS HTTP 状态码异常：%s，返回：%s" %
                (resp.status_code, resp.text)
            )

        try:
            resp_json = resp.json()
        except Exception as e:
            raise RuntimeError("解析阿里云 TTS 返回 JSON 失败: %s" % str(e))

        audio_info = resp_json.get("output", {}).get("audio", {})
        audio_url = audio_info.get("url")
        if not audio_url:
            raise RuntimeError("阿里云 TTS 返回中未找到 audio.url 字段：%s" % resp.text)

        rospy.loginfo("TTS 音频地址：%s" % audio_url)

        # 下载 wav 文件到临时路径
        try:
            audio_resp = requests.get(audio_url, stream=True, timeout=60)
            audio_resp.raise_for_status()
        except Exception as e:
            raise RuntimeError("下载 TTS 音频失败: %s" % str(e))

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                for chunk in audio_resp.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                tmp_path = f.name

            rospy.loginfo("音频已保存到临时文件：%s，开始播放..." % tmp_path)

            # 使用 aplay 播放（你也可以换成 ffplay 或其他播放器）
            subprocess.run(["aplay", tmp_path], check=True)

            rospy.loginfo("语音播放完成")

        finally:
            # 删除临时文件
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    # ====== 原有：LLM 回答文本回调 ======
    def llm_answer_callback(self, msg):
        """收到文本后调用 HTTP TTS，完成后发布“回答完成”信号"""
        text = msg.data.strip()
        if not text:
            rospy.loginfo("收到空文本，跳过合成")
            self.answer_done_pub.publish(String(data="empty"))
            return

        rospy.loginfo("收到待合成文本：%s..." % text[:50])

        try:
            self.synthesize_and_play(text)
            rospy.loginfo("语音合成并播放成功")
            # —— 保持原有逻辑：成功后发布 "done"
            self.answer_done_pub.publish(String(data="done"))
        except Exception as e:
            rospy.logerr("HTTP TTS 合成或播放失败：%s" % str(e))
            # —— 保持原有逻辑：失败后发布 "error"
            self.answer_done_pub.publish(String(data="error"))

    # ====== 新增：人脸识别姓名回调 ======
    def face_name_callback(self, msg):
        """
        人脸识别节点发送人名到 'face/name' 话题，例如：'张三'
        这里拼成一句问候语“你好，张三”，直接用 TTS 播放。
        """
        name = msg.data.strip()
        if not name:
            rospy.loginfo("收到空人名，跳过人脸问候")
            return

        greet_text = "你好，" + name
        rospy.loginfo("收到人脸识别姓名：%s，准备播放问候语：%s", name, greet_text)

        try:
            self.synthesize_and_play(greet_text)
            rospy.loginfo("人脸问候语音播放成功")
            # 如果你后面想根据这个信号自动唤醒 ASR，可以订阅 llm/answer_done 并判断这个字符串
            self.answer_done_pub.publish(String(data="face_greet_done"))
        except Exception as e:
            rospy.logerr("人脸问候 TTS 合成或播放失败：%s", str(e))
            self.answer_done_pub.publish(String(data="face_greet_error"))

    def spin(self):
        rospy.spin()


if __name__ == '__main__':
    try:
        node = TextToSpeechNode()
        node.spin()
    except rospy.ROSInterruptException:
        pass
