import os
import sys

# ========== 第一步：最先设置环境变量（关键！必须在导入ChatTTS前） ==========
# 1. 禁用所有自动下载
os.environ["CHATTTS_NO_DOWNLOAD"] = "1"
# 2. 指定模型根路径（包含asset和config的目录）
os.environ["CHATTTS_CACHE"] = r"E:\Work NO_ONE_AI\Voice conversation\ChatTTS_Models"
# 3. 强制优先加载.pt文件（不找safetensors）
os.environ["CHATTTS_PREFER_PT"] = "1"
# 4. 其他必要配置
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import pyaudio
import numpy as np
import faster_whisper
import requests
import sounddevice as sd
import threading
from queue import Queue
import time
import traceback

# ========== GPU配置 ==========
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cuda":
    torch.cuda.set_device(0)
    torch.cuda.empty_cache()
    print(f"✅ 已启用RTX 5060加速，设备：{torch.cuda.get_device_name(0)}")
    print(f"✅ GPU算力：{torch.cuda.get_device_capability(0)} | CUDA版本：{torch.version.cuda}")
else:
    print("⚠️ 未检测到GPU，使用CPU")

# ====================== 初始化ASR ======================
try:
    asr_model = faster_whisper.WhisperModel(
        model_size_or_path=r"E:\Work NO_ONE_AI\Voice conversation\faster_whisper_base",
        device=DEVICE,
        compute_type="float16" if DEVICE == "cuda" else "int8",
    )
    print("ASR模型初始化成功（已适配RTX 5060 GPU/CPU）")
except Exception as e:
    print(f"ASR模型初始化失败：{e}")
    exit(1)

# ====================== 初始化TTS（核心修复：正确配置custom_path） ======================
try:
    import ChatTTS

    chat_tts = ChatTTS.Chat()

    # 关键：指定custom_path为ChatTTS_Models根目录（包含asset和config的目录）
    # 这样ChatTTS会直接读取该目录下的asset（.pt）和config（yaml），不会生成嵌套路径
    chat_tts.load(
        source="local",
        custom_path=r"E:\Work NO_ONE_AI\Voice conversation\ChatTTS_Models",
        compile=False,  # 适配移动GPU，避免编译错误
        # force_redownload=False,  # 强制不重新下载
        device=torch.device(DEVICE)  # 指定RTX 5060
    )

    print("✅ TTS模型初始化成功（加载本地asset+config+RTX 5060 GPU加速）")
except Exception as e:
    print(f"TTS模型初始化失败：{e}")
    traceback.print_exc()
    exit(1)

# ====================== 配置和功能函数 ======================
USE_MOCK_QWEN = False  # 确保这里是 False，才会调用远程服务器
QWEN_API_URL = "http://65.108.32.144:8000/v1/chat/completions"
QWEN_MODEL = "Qwen-32B-GPTQ"  # 确保这个名字和你之前那个异步代码里的一样
QWEN_API_KEY = "your-key-here" #  这里一定要和能运行的那个文件一致

QWEN_HEADERS = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {QWEN_API_KEY}" #
}


audio_queue = Queue()
stop_flag = False
transcript_buffer = ""


def audio_capture():
    global stop_flag
    sample_rate = 16000
    chunk_size = 1024
    dtype = np.int16
    try:
        p = pyaudio.PyAudio()
        stream = p.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=sample_rate,
            input=True,
            frames_per_buffer=chunk_size,
            input_device_index=None
        )
        while not stop_flag:
            data = stream.read(chunk_size, exception_on_overflow=False)
            audio_data = np.frombuffer(data, dtype=dtype)
            audio_queue.put(audio_data)
        stream.stop_stream()
        stream.close()
        p.terminate()
    except Exception as e:
        print(f"音频采集出错：{e}")
        stop_flag = True


def realtime_asr():
    global transcript_buffer
    sample_rate = 16000
    buffer = []
    while not stop_flag:
        if not audio_queue.empty():
            audio_data = audio_queue.get()
            buffer.append(audio_data)
            if len(np.concatenate(buffer)) >= sample_rate * 1:
                audio_np = np.concatenate(buffer).astype(np.float32) / 32768.0
                try:
                    segments, _ = asr_model.transcribe(
                        audio_np, beam_size=5, language="zh", vad_filter=True
                    )
                    for segment in segments:
                        transcript_buffer += segment.text
                        print(f"实时转写：{transcript_buffer}")
                except Exception as e:
                    print(f"ASR转写出错：{e}")
                buffer = buffer[-int(0.5 * sample_rate / 1024):]
        else:
            time.sleep(0.01)


def call_qwen32b(prompt):
    if USE_MOCK_QWEN:
        return "模拟回复：你好！"

    max_retries = 3  # 遇到 502 自动重试 3 次
    for i in range(max_retries):
        try:
            payload = {
                "model": QWEN_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.7
            }
            response = requests.post(
                QWEN_API_URL,
                json=payload,
                headers=QWEN_HEADERS,
                timeout=60
            )

            if response.status_code == 200:
                res_data = response.json()
                return res_data["choices"][0]["message"]["content"].strip()

            elif response.status_code == 502:
                print(f"⚠️ 服务器繁忙 (502)，正在进行第 {i + 1} 次重试...")
                time.sleep(2)  # 等待 2 秒再重试
                continue

            else:
                print(f"DEBUG: 服务器返回详情 - {response.text}")
                return f"服务器返回错误代码：{response.status_code}"

        except Exception as e:
            if i == max_retries - 1:
                return f"连接服务器失败：{str(e)}"
            time.sleep(1)
    return "服务器多次尝试无响应，请检查后端状态。"


def tts_play(text):
    global transcript_buffer
    try:
        from zhconv import convert
        import re
        text = convert(text, 'zh-cn')
        # 核心修复 1：更严谨地过滤字符，只保留 ChatTTS 喜欢的纯中文和基础标点，去掉特殊符号
        text = re.sub(r'[^\u4e00-\u9fa5，。？]', '', text)
        text = text[:100] if len(text) > 100 else text

        if not text.strip(): return False

        # 核心修复 2：在播放前清空 ASR 缓冲区，防止 AI 听到自己的声音再次触发
        transcript_buffer = ""

        # 调用ChatTTS生成语音（适配旧版本参数）
        wavs = chat_tts.infer(
            text=text,
            stream=False,
            use_decoder=True,
            # device=DEVICE
        )

        wav = np.concatenate(wavs).flatten()
        wav = (wav / np.max(np.abs(wav)) * 32767).astype(np.int16)
        p = pyaudio.PyAudio()
        stream = p.open(format=pyaudio.paInt16, channels=1, rate=24000, output=True)
        for i in range(0, len(wav), 1024):
            stream.write(wav[i:i + 1024].tobytes())
        stream.stop_stream()
        stream.close()
        p.terminate()

        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        return True
    except Exception as e:
        print(f"TTS播放失败：{e}")
        traceback.print_exc()
        return False


# ====================== 主函数 ======================
def main():
    global stop_flag, transcript_buffer
    print("=" * 50)
    print("本地语音对话Agent已启动（RTX 5060加速版）")
    print("说明：1. 说话后等待1-2秒触发回答  2. 说'退出'或按Ctrl+C结束")
    print("=" * 50)

    capture_thread = threading.Thread(target=audio_capture, daemon=True)
    asr_thread = threading.Thread(target=realtime_asr, daemon=True)
    capture_thread.start()
    asr_thread.start()

    # 在 main 函数的主循环中修改：
    try:
        while not stop_flag:
            current_text = transcript_buffer.strip()
            # 提高门槛，减少背景噪音误触发
            if len(current_text) >= 6:
                user_text = current_text
                transcript_buffer = ""  # 立即清理防止二次触发

                if "退出" in user_text:
                    stop_flag = True
                    break

                print(f"\n🎤 用户：{user_text}")
                ai_answer = call_qwen32b(user_text)
                print(f"🤖 AI：{ai_answer}")

                # 重点：播放前和播放后都要清理缓存
                transcript_buffer = ""
                tts_play(ai_answer)
                # 播放完后休息 0.5 秒再接受录音，防止录入 AI 声音的尾音
                time.sleep(0.5)
                transcript_buffer = ""

            time.sleep(0.1)


    except KeyboardInterrupt:
        stop_flag = True
        print("\n检测到Ctrl+C，正在结束...")
        tts_play("对话已终止，下次再见～")
    finally:
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        time.sleep(1)
        print("程序已退出")


if __name__ == "__main__":
    main()