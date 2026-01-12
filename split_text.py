
def split_text_by_period_smart(text):
    """
    智能分句：处理句号和缩写
    这是最稳定可靠的版本
    英文句子切割
    """
    if not text:
        return []

    # 常见缩写列表（末尾有点的）
    abbreviations = ['Dr.', 'Mr.', 'Mrs.', 'Ms.', 'Prof.', 'U.S.', 'etc.', 'e.g.', 'i.e.', 'a.m.', 'p.m.']

    sentences = []
    buffer = ""
    words = text.split()

    for word in words:
        buffer += word + " "

        # 检查是否以句号结束
        if word.endswith('.'):
            is_abbreviation = False

            # 检查是否是缩写
            for abbr in abbreviations:
                if word == abbr:
                    is_abbreviation = True
                    break

            # 如果不是缩写，则可能是一个句子结束
            if not is_abbreviation:
                # 检查下一个单词是否以大写字母开头（如果是，说明是新句子）
                next_word_index = words.index(word) + 1 if word in words else -1
                if next_word_index < len(words):
                    next_word = words[next_word_index]
                    if next_word and next_word[0].isupper():
                        sentences.append(buffer.strip())
                        buffer = ""

    # 添加最后一个句子
    if buffer.strip():
        sentences.append(buffer.strip())

    # 如果没有找到句子，使用简单分割
    if not sentences:
        parts = text.split('.')
        sentences = [p.strip() + '.' for p in parts if p.strip()]

    return sentences
if __name__ == '__main__':

    sp="""Hello, my name is Sonic, 
                and I am the fastest hedgehog alive from the vibrant world of Mobius. 
                I live for adventure, speed, and freedom, constantly racing against my rival, 
                Dr. Eggman, to protect the planet and its Chaos Emeralds. 
                My passion is running at supersonic speeds across stunning landscapes, 
                feeling the wind rush past me. 
                I cherish my friendships with loyal companions like Tails and Knuckles, 
                as we face every challenge together. Life is an incredible, high-speed journey, 
                and I’m always ready for the next exciting mission."""


    split_sp = split_text_by_period_smart(sp)
    for i,num in enumerate(split_sp,1):
        print(f"{i}位结果:   {num}")