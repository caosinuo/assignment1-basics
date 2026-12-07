import regex as re
from collections import Counter
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

def pretokenization(text:str,special_tokens_list:list[str]):
    if not special_tokens_list:                 #不按特殊token分段
        split_list = [text]
    else:
        sorted_special_tokens = sorted(special_tokens_list, key=len,reverse=True)
        escaped_special_tokens:list[str]=[]     #先escape，再join成总表达式，最后split
        for i in sorted_special_tokens:
            escaped_special_tokens.append(re.escape(i))
        joined_special_tokens = "|".join(escaped_special_tokens)
        split_list = re.split(joined_special_tokens,text)
    Counters:Counter[bytes] = Counter()                         #记录每个pre-token分段出现的次数，便于后面用count加权计算
    for i in split_list:
        for match in re.finditer(PAT, i):
            Counters[match.group(0).encode("utf-8")] +=1                #分段预分词
    return Counters

if __name__ == "__main__":
    print(pretokenization("hi hi hi!",[]))