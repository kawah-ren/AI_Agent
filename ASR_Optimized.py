import os
import sys

# ========== 第一步：获取当前脚本路径并设置相对路径 ==========
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

ASR_RELATIVE_PATH = os.path.join(BASE_DIR, "faster_whisper_medium")
TTS_RELATIVE_PATH = os.path.join(BASE_DIR, "ChatTTS_Models")

# 设置离线模式和路径
os.environ["CHATTTS_NO_DOWNLOAD"] = "1"
os.environ["CHATTTS_CACHE"] = TTS_RELATIVE_PATH
os.environ["CHATTTS_PREFER_PT"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import torch
import pyaudio
import numpy as np
import faster_whisper
import requests
import threading
from queue import Queue
import time
import traceback
import re
import json

# ========== GPU配置 ==========
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cuda":
    torch.cuda.set_device(0)
    torch.cuda.empty_cache()
    print(f"✅ 已启用 GPU 加速，设备：{torch.cuda.get_device_name(0)}")

# ====================== 1. ASR模型加载 ======================
try:
    if not os.path.exists(ASR_RELATIVE_PATH):
        print(f"⚠️ 警告: ASR模型路径未找到: {ASR_RELATIVE_PATH}")

    asr_model = faster_whisper.WhisperModel(
        model_size_or_path=ASR_RELATIVE_PATH,
        device=DEVICE,
        compute_type="float16" if DEVICE == "cuda" else "int8"
    )
    print("✅ ASR模型初始化成功")
except Exception as e:
    print(f"❌ ASR模型初始化失败：{e}")
    exit(1)

# ====================== 2. TTS模型加载 ======================
ORAL_LEVEL = 2
LAUGH_LEVEL = 0
BREAK_LEVEL = 4

try:
    import ChatTTS
    import logging

    logging.getLogger('ChatTTS').setLevel(logging.ERROR)
    chat_tts = ChatTTS.Chat()
    print("正在加载 TTS 模型...")
    chat_tts.load(source="local", custom_path=TTS_RELATIVE_PATH, compile=False, device=torch.device(DEVICE))
    if hasattr(chat_tts, 'use_tqdm'): chat_tts.use_tqdm = False
    print("✅ TTS模型已加载")
except Exception as e:
    print(f"❌ TTS模型初始化失败：{e}")
    exit(1)

# ====================== 配置与流式处理变量 ======================
# 关键修正：确保 URL 包含完整路径
QWEN_API_URL = "http://65.108.32.144:8000/v1/chat/completions"
QWEN_MODEL = "Qwen-32B-GPTQ"
QWEN_API_KEY = "your-key-here"
QWEN_HEADERS = {"Content-Type": "application/json", "Authorization": f"Bearer {QWEN_API_KEY}"}

SYSTEM_PROMPT = "你是一个专业的语音助手。请用简洁、口语化的中文回答。不要输出 Markdown 符号。"
GREETING = "你好！我是你的语音助手。我已经准备好了，想聊点什么？"

audio_queue = Queue()
tts_text_queue = Queue()
stop_flag = False
transcript_buffer = ""
is_speaking = False


# ====================== 功能函数 ======================

def audio_capture():
    global stop_flag
    sample_rate = 16000
    chunk_size = 1024
    try:
        p = pyaudio.PyAudio()
        stream = p.open(format=pyaudio.paInt16, channels=1, rate=sample_rate, input=True, frames_per_buffer=chunk_size)
        while not stop_flag:
            data = stream.read(chunk_size, exception_on_overflow=False)
            if not is_speaking:
                audio_queue.put(np.frombuffer(data, dtype=np.int16))
            else:
                while not audio_queue.empty(): audio_queue.get()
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
            buffer.append(audio_queue.get())
            if len(np.concatenate(buffer)) >= sample_rate * 1.5:
                audio_np = np.concatenate(buffer).astype(np.float32) / 32768.0
                try:
                    segments, _ = asr_model.transcribe(audio_np, beam_size=5, language="zh", vad_filter=True)
                    text_segment = "".join([s.text for s in segments])
                    if text_segment.strip():
                        transcript_buffer += text_segment
                        print(f"📝 实时识别: {transcript_buffer}")
                except:
                    pass
                buffer = buffer[-int(0.5 * sample_rate / 1024):]
        else:
            time.sleep(0.01)


def tts_worker():
    global is_speaking
    while not stop_flag:
        try:
            text = tts_text_queue.get(timeout=1)
            if not text: continue
            is_speaking = True
            play_sentence(text)
            tts_text_queue.task_done()
            if tts_text_queue.empty(): is_speaking = False
        except:
            time.sleep(0.1)


def play_sentence(text):
    try:
        text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9，。？！、；]', '', text)
        if not text.strip(): return
        print(f"🔊 播放: {text}")
        refine_prompt = f'[oral_{ORAL_LEVEL}][laugh_{LAUGH_LEVEL}][break_{BREAK_LEVEL}]'
        wavs = chat_tts.infer(text=[text], use_decoder=True,
                              params_refine_text=ChatTTS.Chat.RefineTextParams(prompt=refine_prompt))
        if not wavs: return
        wav = np.concatenate(wavs).flatten()
        wav = (wav / np.max(np.abs(wav)) * 32767).astype(np.int16)
        p = pyaudio.PyAudio()
        stream = p.open(format=pyaudio.paInt16, channels=1, rate=24000, output=True)
        stream.write(wav.tobytes())
        stream.stop_stream()
        stream.close()
        p.terminate()
    except:
        traceback.print_exc()


def stream_call_qwen(prompt):
    """流式调用 LLM 并分句送入 TTS 队列"""
    try:
        print(f"\n📡 正在连接服务器回复: {prompt[:20]}...")
        payload = {
            "model": QWEN_MODEL,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
            "temperature": 0.7,
            "stream": True
        }

        response = requests.post(QWEN_API_URL, json=payload, headers=QWEN_HEADERS, stream=True, timeout=60)

        if response.status_code != 200:
            print(f"❌ 服务器返回错误: {response.status_code}")
            return

        sentence_buffer = ""
        split_pattern = re.compile(r'([。？！；?!;])')

        print("🤖 AI: ", end="", flush=True)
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
                    parts = split_pattern.split(sentence_buffer)
                    if len(parts) > 1:
                        for i in range(0, len(parts) - 1, 2):
                            full_sentence = parts[i] + parts[i + 1]
                            if full_sentence.strip(): tts_text_queue.put(full_sentence)
                        sentence_buffer = parts[-1]
                except:
                    continue
        if sentence_buffer.strip(): tts_text_queue.put(sentence_buffer)
        print("\n")
    except Exception as e:
        print(f"\n❌ 网络连接或流处理出错: {e}")


def main():
    global stop_flag, transcript_buffer, is_speaking
    print("\n🚀 语音助手已就绪")
    threading.Thread(target=audio_capture, daemon=True).start()
    threading.Thread(target=realtime_asr, daemon=True).start()
    threading.Thread(target=tts_worker, daemon=True).start()
    tts_text_queue.put(GREETING)

    try:
        while not stop_flag:
            current_text = transcript_buffer.strip()
            # 这里的 1.2 秒是判断“说话停止”的关键
            if len(current_text) >= 3 and not is_speaking:
                time.sleep(1.2)
                if transcript_buffer.strip() != current_text: continue
                user_input = transcript_buffer
                transcript_buffer = ""
                if "退出" in user_input:
                    stop_flag = True
                    break
                print(f"\n🎤 你说：{user_input}")
                stream_call_qwen(user_input)
            time.sleep(0.1)
    except KeyboardInterrupt:
        stop_flag = True


if __name__ == "__main__":
    main()