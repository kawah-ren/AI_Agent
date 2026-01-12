import os

# 解决 OMP: Error #15 运行时冲突错误
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import time
import json
import threading
import requests
import re
import numpy as np
import pyaudio
from queue import Queue


# ========== 1. 执行层 (Execution Layer) ==========

class ExecutionLayer:
    """
    负责具体的动作执行：[TTS 语音生成与播放]、[工具调用]
    """

    def __init__(self):
        # Cartesia 配置
        self.api_key = "sk_car_LjjfDwRMSRy1fpJY4iBc43"
        self.voice_id = "c961b81c-a935-4c17-bfb3-ba2239de8c2f"
        self.model_id = "sonic-3"

        # 播放配置
        self.p = pyaudio.PyAudio()
        self.stream = None

    def speak_with_cartesia(self, text):
        """
        使用 Cartesia Sonic 3 生成语音并播放
        """
        # 清洗文本，Cartesia 对纯净文本识别更好
        text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9，。？！、；]', '', text)
        if not text.strip(): return

        print(f"🔊 [TTS] Cartesia 正在合成: {text}")
        url = "https://api.cartesia.ai/tts/bytes"

        header = {
            "X-API-Key": self.api_key,
            "Cartesia-Version": "2024-06-10",
            "Content-Type": "application/json"
        }

        payload = {
            "model_id": self.model_id,
            "transcript": text,
            "voice": {"mode": "id", "id": self.voice_id},
            "output_format": {
                "container": "raw",
                "encoding": "pcm_s16le",
                "sample_rate": 24000
            }
        }

        try:
            response = requests.post(url, json=payload, headers=header, timeout=10)
            if response.status_code == 200:
                self._play_audio(response.content)
            else:
                print(f"❌ Cartesia API 错误: {response.status_code}")
        except Exception as e:
            print(f"❌ TTS 播放失败: {e}")

    def _play_audio(self, audio_bytes):
        """播放生成的 PCM 音频数据"""
        try:
            stream = self.p.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=24000,
                output=True
            )
            stream.write(audio_bytes)
            stream.stop_stream()
            stream.close()
        except Exception as e:
            print(f"播放流错误: {e}")


# ========== 2. 调研层 (Research Layer) ==========

class ResearchLayer:
    """
    负责收集上下文信息
    """

    def get_context(self, text):
        # 简单模拟：如果提到费用，提供价格上下文
        if "钱" in text or "费用" in text:
            return "【调研背景：我们的 AI 服务目前基础版 299/月，专业版 999/月】"
        return ""


# ========== 3. 编排器 (Voice Orchestrator) ==========

class VoiceSalesOrchestrator:
    """
    核心编排器：集成 ASR、LLM、TTS 流程
    """

    def __init__(self, llm_url, llm_key, llm_model):
        self.llm_url = llm_url
        self.llm_key = llm_key
        self.llm_model = llm_model

        # 组件初始化
        self.executor = ExecutionLayer()
        self.researcher = ResearchLayer()

        # ASR 配置 (基于你的本地路径)
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.asr_path = os.path.join(self.base_dir, "faster_whisper_medium")

        import faster_whisper
        self.asr_model = faster_whisper.WhisperModel(
            model_size_or_path=self.asr_path,
            device="cuda",
            compute_type="float16"
        )

        # 状态变量
        self.audio_queue = Queue()
        self.stop_flag = False
        self.is_speaking = False
        self.transcript_buffer = ""

    def audio_capture_thread(self):
        """语音层：实时采集线程"""
        p = pyaudio.PyAudio()
        stream = p.open(format=pyaudio.paInt16, channels=1, rate=16000, input=True, frames_per_buffer=1024)
        while not self.stop_flag:
            data = stream.read(1024, exception_on_overflow=False)
            if not self.is_speaking:  # 机器人说话时，忽略麦克风输入（简单消噪）
                self.audio_queue.put(np.frombuffer(data, dtype=np.int16))
            else:
                while not self.audio_queue.empty(): self.audio_queue.get()
        stream.close()
        p.terminate()

    def realtime_asr_thread(self):
        """语音层：实时识别线程"""
        sample_rate = 16000
        buffer = []
        while not self.stop_flag:
            if not self.audio_queue.empty():
                buffer.append(self.audio_queue.get())
                if len(np.concatenate(buffer)) >= sample_rate * 1.5:
                    audio_np = np.concatenate(buffer).astype(np.float32) / 32768.0
                    try:
                        segments, _ = self.asr_model.transcribe(audio_np, beam_size=5, language="zh", vad_filter=True)
                        text = "".join([s.text for s in segments])
                        if text.strip():
                            self.transcript_buffer += text
                            print(f"📝 实时识别: {self.transcript_buffer}")
                    except:
                        pass
                    buffer = buffer[-int(0.5 * sample_rate / 1024):]
            else:
                time.sleep(0.01)

    def handle_brain_and_voice(self, user_text):
        """大脑层：流式决策并驱动执行层"""
        print(f"\n🧠 [大脑层] 分析输入: {user_text}")

        # 1. 调研层增强上下文
        context = self.researcher.get_context(user_text)

        # 2. 调用 Qwen (流式)
        payload = {
            "model": self.llm_model,
            "messages": [
                {"role": "system", "content": "你是一个口语化的语音助手，回答要极其简短，不要超过30个字。"},
                {"role": "user", "content": f"{context}\n\n用户说：{user_text}"}
            ],
            "stream": True
        }

        try:
            self.is_speaking = True
            response = requests.post(
                self.llm_url,
                json=payload,
                headers={"Authorization": f"Bearer {self.llm_key}"},
                stream=True,
                timeout=60
            )

            sentence_buffer = ""
            print("🤖 AI: ", end="", flush=True)

            # 分句正则表达式
            split_pattern = re.compile(r'([。？！；?!;])')

            for line in response.iter_lines():
                if line:
                    line_str = line.decode('utf-8').strip()
                    if line_str.startswith('data: '): line_str = line_str[6:]
                    if line_str == '[DONE]': break
                    try:
                        data = json.loads(line_str)
                        content = data['choices'][0]['delta'].get('content', '')
                        if not content: continue

                        print(content, end="", flush=True)
                        sentence_buffer += content

                        # 实时分句发送给 Cartesia TTS
                        parts = split_pattern.split(sentence_buffer)
                        if len(parts) > 1:
                            for i in range(0, len(parts) - 1, 2):
                                full_s = parts[i] + parts[i + 1]
                                self.executor.speak_with_cartesia(full_s)
                            sentence_buffer = parts[-1]
                    except:
                        continue

            if sentence_buffer.strip():
                self.executor.speak_with_cartesia(sentence_buffer)

            print("\n")
            self.is_speaking = False

        except Exception as e:
            print(f"❌ 大脑层处理出错: {e}")
            self.is_speaking = False

    def run(self):
        """启动编排器"""
        print("🚀 自销售 AI 代理启动中...")
        threading.Thread(target=self.audio_capture_thread, daemon=True).start()
        threading.Thread(target=self.realtime_asr_thread, daemon=True).start()

        self.executor.speak_with_cartesia("你好，我是你的语音助手，有什么可以帮你的吗？")

        try:
            while not self.stop_flag:
                current_text = self.transcript_buffer.strip()
                # 停顿检测：用户说话超过3个字且停顿1.2秒后触发
                if len(current_text) >= 3 and not self.is_speaking:
                    time.sleep(1.2)
                    if self.transcript_buffer.strip() != current_text: continue

                    user_input = self.transcript_buffer
                    self.transcript_buffer = ""  # 抢占式清空

                    if "退出" in user_input: break

                    self.handle_brain_and_voice(user_input)
                time.sleep(0.1)
        except KeyboardInterrupt:
            self.stop_flag = True


# ========== 4. 运行入口 ==========

if __name__ == "__main__":
    URL = "http://65.108.32.144:8000/v1/chat/completions"
    KEY = "your-key-here"
    MODEL = "Qwen-32B-GPTQ"

    orchestrator = VoiceSalesOrchestrator(URL, KEY, MODEL)
    orchestrator.run()