import asyncio
import datetime
import os
import wave
import pyaudio
from cartesia import AsyncCartesia
from split_text import split_text_by_period_smart

# --- 配置区 ---
API_KEY = "sk_car_LjjfDwRMSRy1fpJY4iBc43"
VOICE_ID = "c961b81c-a935-4c17-bfb3-ba2239de8c2f"  # Sonic
MODEL_ID = "sonic-3"
OUTPUT_DIR = "temp_voice_cache"

client = AsyncCartesia(api_key=API_KEY)


# --- 核心功能函数 ---

async def generate_one_segment(text, filepath):
    """
    生成单个音频文件的函数
    """
    try:
        # 打开文件流
        with open(filepath, "wb") as f:
            bytes_iter = client.tts.bytes(
                model_id=MODEL_ID,
                transcript=text,
                voice={"mode": "id", "id": VOICE_ID},
                language="en",
                output_format={
                    "container": "wav",
                    "sample_rate": 44100,
                    "encoding": "pcm_s16le",
                },
            )
            async for chunk in bytes_iter:
                f.write(chunk)
        return True
    except Exception as e:
        print(f"Error generating {filepath}: {e}")
        return False


def play_audio_sync(filepath):
    """
    同步播放音频（将在独立线程运行）
    """
    if not os.path.exists(filepath):
        return

    try:
        wf = wave.open(filepath, 'rb')
        p = pyaudio.PyAudio()
        stream = p.open(format=p.get_format_from_width(wf.getsampwidth()),
                        channels=wf.getnchannels(),
                        rate=wf.getframerate(),
                        output=True)

        chunk_size = 1024
        data = wf.readframes(chunk_size)
        while data:
            stream.write(data)
            data = wf.readframes(chunk_size)

        stream.stop_stream()
        stream.close()
        p.terminate()
        wf.close()
    except Exception as e:
        print(f"Playback error: {e}")


# --- 生产者与消费者逻辑 ---

async def audio_producer(sentences, queue, file_record_list):
    """
    生产者：负责按顺序一个接一个地生成音频，放入队列
    """
    session_id = datetime.datetime.now().strftime("%H%M%S")

    print(f"--- 开始生成任务 (共 {len(sentences)} 句) ---")

    for i, text in enumerate(sentences, 1):
        # 1. 构建唯一文件名，防止覆盖 (session + index)
        filename = f"part_{session_id}_{i:03d}.wav"
        filepath = os.path.join(OUTPUT_DIR, filename)

        print(f"-> [生成中] 第 {i} 句: {text[:30]}...")

        # 2. 串行等待：await 保证了上一句生成完，才会进行下一句
        success = await generate_one_segment(text, filepath)

        if success:
            # 记录文件路径以便后续删除
            file_record_list.append(filepath)
            # 将生成的音频路径放入队列，通知播放器可以播放了
            await queue.put(filepath)
            print(f"v  [生成完成] 第 {i} 句入队")
        else:
            print(f"x  [生成失败] 跳过第 {i} 句")

    # 3. 放入 None 作为结束信号
    await queue.put(None)
    print("--- 所有生成任务已完成 ---")


async def audio_consumer(queue):
    """
    消费者：负责从队列里取音频并播放
    """
    print("--- 播放器就绪 ---")

    while True:
        # 等待队列中有新的文件
        filepath = await queue.get()

        # 如果收到 None，说明生产者已经不再生产了，退出循环
        if filepath is None:
            queue.task_done()
            break

        print(f"O  [正在播放] {os.path.basename(filepath)}")

        # 使用 to_thread 避免播放阻塞主事件循环（保证播放时，生成器还在后台跑）
        await asyncio.to_thread(play_audio_sync, filepath)

        print(f"O  [播放结束] {os.path.basename(filepath)}")
        queue.task_done()

    print("--- 所有播放任务已完成 ---")


async def main(text):
    # 0. 准备工作
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)



    # 文本切分
    sentences = split_text_by_period_smart(text)
    sentences = [s.strip() for s in sentences if s.strip()]  # 清洗空行

    # 初始化队列和文件记录列表
    audio_queue = asyncio.Queue()
    generated_files = []

    # 1. 并发启动生产者和消费者
    # producer 和 consumer 会同时运行
    # producer 会尽量快地生成放到 queue 里
    # consumer 会从 queue 里拿出来播放
    await asyncio.gather(
        audio_producer(sentences, audio_queue, generated_files),
        audio_consumer(audio_queue)
    )

    # 2. 清理工作 (所有播放结束后执行)
    print("\n" + "=" * 40)
    print("开始清理临时文件...")
    for filepath in generated_files:
        try:
            if os.path.exists(filepath):
                os.remove(filepath)
                print(f"已删除: {os.path.basename(filepath)}")
        except Exception as e:
            print(f"删除失败 {filepath}: {e}")

    # 尝试删除目录（如果为空）
    try:
        os.rmdir(OUTPUT_DIR)
        print("已删除临时目录")
    except:
        pass

    print("程序全部结束。")


if __name__ == "__main__":

    sp = """Hello, my name is Sonic, 
                and I am the fastest hedgehog alive from the vibrant world of Mobius. 
                I live for adventure, speed, and freedom, constantly racing against my rival, 
                Dr. Eggman, to protect the planet and its Chaos Emeralds. 
                My passion is running at supersonic speeds across stunning landscapes, 
                feeling the wind rush past me. 
                I cherish my friendships with loyal companions like Tails and Knuckles, 
                as we face every challenge together. Life is an incredible, high-speed journey, 
                and I’m always ready for the next exciting mission."""

    try:
        asyncio.run(main(sp))
    except KeyboardInterrupt:
        print("\n用户手动停止，建议手动清理 temp_voice_cache 文件夹")