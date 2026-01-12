import asyncio
import os
import logging
from openai import AsyncOpenAI  # 使用异步客户端以配合TTS
from split_text import split_text_by_period_smart
from Voice_T_To_v import generate_one_segment, play_audio_sync, OUTPUT_DIR, VOICE_ID, MODEL_ID, API_KEY as CARTESIA_KEY

# --- 配置区 ---
LLM_API_BASE = "http://65.108.32.144:8000/v1"  # 你的服务器IP
LLM_API_KEY = "your-key-here"
LLM_MODEL = "Qwen-32B-GPTQ"
TXT_FILENAME = "llm_output.txt"

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


async def llm_producer(text_queue):
    """
    LLM 生产者：
    1. 请求大模型
    2. 流式写入 TXT
    3. 智能切分句子并推送到 text_queue 供 TTS 使用
    """
    client = AsyncOpenAI(base_url=LLM_API_BASE, api_key=LLM_API_KEY)

    question = "请用英文介绍一下你自己，模仿著名游戏英雄联盟中亚索的说话方式。"  # 你可以在这里修改问题
    print(f"User: {question}")

    # 清空或新建txt文件
    with open(TXT_FILENAME, "w", encoding="utf-8") as f:
        f.write("")

    response = await client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": question}],
        stream=True,
        temperature=0.7,
        max_tokens=2048  # 适当限制
    )

    buffer = ""
    print("LLM 正在生成:", end="", flush=True)

    # 打开文件准备追加写入
    with open(TXT_FILENAME, "a", encoding="utf-8") as txt_file:
        async for chunk in response:
            content = chunk.choices[0].delta.content
            if content:
                # 1. 实时流式写入 TXT
                txt_file.write(content)
                txt_file.flush()  # 确保立即写入硬盘

                # 2. 打印到控制台
                print(content, end="", flush=True)

                # 3. 缓冲处理
                buffer += content

                # 4. 尝试切分句子 (只有当出现标点时才尝试，减少计算量)
                if content in ['.', '!', '?', '\n']:
                    # 使用你的智能切分逻辑
                    sentences = split_text_by_period_smart(buffer)

                    # 关键逻辑：
                    # 如果分出了多句话，说明前面的句子肯定结束了。
                    # 如果只有一句话，可能还没说完（例如 "Dr."），我们要留着它。
                    # 但为了响应速度，如果句子很长了也可以强制切分，这里保持原逻辑完整性，采用“留一法”

                    if len(sentences) > 1:
                        # 将除了最后一句（可能未完成）之外的所有句子发送给 TTS
                        for sent in sentences[:-1]:
                            await text_queue.put(sent)

                        # 重置 buffer 为剩下的部分
                        buffer = sentences[-1]

                    # 特殊情况：如果是换行符，且buffer里有内容，通常意味着段落结束
                    elif content == '\n' and sentences:
                        for sent in sentences:
                            await text_queue.put(sent)
                        buffer = ""

        # 循环结束，处理 buffer 中剩余的内容
        if buffer.strip():
            sentences = split_text_by_period_smart(buffer)
            for sent in sentences:
                await text_queue.put(sent)

    print("\n[LLM 生成结束]")
    await text_queue.put(None)  # 发送结束信号


async def tts_worker(text_queue, audio_queue, file_record_list):
    """
    TTS 中转站：
    从 text_queue 取文字 -> 生成音频 -> 放入 audio_queue
    """
    from cartesia import AsyncCartesia
    client = AsyncCartesia(api_key=CARTESIA_KEY)  # 重新初始化以免跨循环问题

    counter = 0
    while True:
        text = await text_queue.get()
        if text is None:
            await audio_queue.put(None)  # 通知播放器结束
            text_queue.task_done()
            break

        text = text.strip()
        if not text:
            continue

        counter += 1
        filename = f"stream_{counter:03d}.wav"
        filepath = os.path.join(OUTPUT_DIR, filename)

        print(f"\n[TTS 生成中] ({counter}): {text[:20]}...")

        # 复用你的生成函数 (注意：这里直接调用库或者复用原逻辑，这里简单复用原逻辑)
        # 由于原 generate_one_segment 内部使用了 client (全局变量)，
        # 为了稳健性，我们在本文件直接调用 cartesia client
        try:
            with open(filepath, "wb") as f:
                bytes_iter = client.tts.bytes(
                    model_id=MODEL_ID,
                    transcript=text,
                    voice={"mode": "id", "id": VOICE_ID},
                    language="en",
                    output_format={"container": "wav", "sample_rate": 44100, "encoding": "pcm_s16le"},
                )
                async for chunk in bytes_iter:
                    f.write(chunk)

            file_record_list.append(filepath)
            await audio_queue.put(filepath)  # 通知播放器

        except Exception as e:
            print(f"[TTS Error] {e}")

        text_queue.task_done()


async def player_worker(audio_queue):
    """
    播放器：从 audio_queue 取路径 -> 播放
    """
    print("\n[播放器启动] 等待音频...")
    while True:
        filepath = await audio_queue.get()
        if filepath is None:
            audio_queue.task_done()
            break

        print(f" >> [正在播放] {os.path.basename(filepath)}")
        await asyncio.to_thread(play_audio_sync, filepath)  # 在线程中播放防止阻塞
        audio_queue.task_done()

    print("[播放全部结束]")


async def main():
    # 0. 初始化
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    # 共享队列
    text_queue = asyncio.Queue()
    audio_queue = asyncio.Queue()
    generated_files = []

    # 1. 启动所有任务
    # LLM 生产文字 -> TTS 生产音频 -> Player 消费音频
    # 使用 gather 并发运行
    await asyncio.gather(
        llm_producer(text_queue),
        tts_worker(text_queue, audio_queue, generated_files),
        player_worker(audio_queue)
    )

    # 2. 清理文件
    print("\n" + "=" * 40)
    print("开始清理临时文件...")
    for filepath in generated_files:
        try:
            if os.path.exists(filepath):
                os.remove(filepath)
        except Exception:
            pass
    try:
        os.rmdir(OUTPUT_DIR)
    except:
        pass
    print("程序结束。")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n强制停止")