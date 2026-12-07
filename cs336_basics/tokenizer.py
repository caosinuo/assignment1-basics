from typing import Iterable, Iterator
import regex as re
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
from .byte_pairs import merge_sequence
import json
from tests.common import gpt2_bytes_to_unicode

def iter_pretokens(text)->Iterator[bytes]:                          #根据预分词的正则表达式用迭代器返回一个bytes
    for match in re.finditer(PAT, text):
        yield match.group(0).encode("utf-8")

class Tokenizer:
    def __init__(self, vocab:dict[int, bytes], merges:list[tuple[bytes, bytes]], special_tokens:list[str] | None = None) -> None:
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens or []
        for special_token in self.special_tokens:                               #special的去重逻辑，防止一个special_token初始化两次
            if special_token.encode("utf-8") in self.vocab.values():
                continue
            i = 0
            while i in self.vocab:
                i += 1
            self.vocab[i] = special_token.encode("utf-8")                      #special tokens加入词表做初始化
    
    def decode(self, ID_list:list[int]):                    #把ID_list里的ID解码成vocab里对应的bytes加入list里，把这个list join成一个str，用utf-8解码
        bytes_list:list[bytes] = []                     
        for ID in ID_list:
            bytes_list.append(self.vocab[ID])
        Bytes = b"".join(bytes_list)
        output = Bytes.decode("utf-8", errors="replace")
        return output

    def encode(self, input:str):                        
        ID_list:list[int] = []
        bytes2ID = {value:key for key, value in self.vocab.items()}     #反转一下vocab的键值，后面需要遍历byte找ID存入ID_list
        if not self.special_tokens:
            parts = [input]
        else:
            sorted_special_tokens = sorted(self.special_tokens, key=len,reverse=True)
            escaped_special_tokens:list[str]=[]
            for i in sorted_special_tokens:
                escaped_special_tokens.append(re.escape(i))
            joined_special_tokens = "|".join(escaped_special_tokens)
            parts = re.split(f"({joined_special_tokens})", input)               #按照特殊token切割并保留特殊token在parts里
        for part in parts:
            if part in self.special_tokens:                                     #特殊token就直接找对应ID加入list中
                ID_list.append(bytes2ID[part.encode("utf-8")])
                continue
            for piece in iter_pretokens(part):                                  #文本，正常解析即可
                tokens:tuple[bytes, ...] = tuple(piece[i:i+1] for i in range(len(piece)))       #每个piece拆成一个个单byte，存入tokens
                for pair in self.merges:
                    tokens = merge_sequence(tokens, pair)                   #对每个merges里的pair都更新一下tokens
                for token_bytes in tokens:
                    ID_list.append(bytes2ID[token_bytes])
        return ID_list

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        pending:str = ""                                              #用于表示已经读到但还没输出的文本，每次将新的piece接到后面，找到确认好的预分词边界，左侧encode，右侧保留
        sorted_special_tokens = sorted(self.special_tokens, key=len,reverse=True)
        escaped_special_tokens:list[str]=[]
        for i in sorted_special_tokens:
            escaped_special_tokens.append(re.escape(i))
        joined_special_tokens = "|".join(escaped_special_tokens)
        for piece in iterable:
            pending += piece
            last:int = 0                                                    #pending从last指向的下标开始
            scan_limit:int = len(pending)                                   #每次读取的文本的上限，初始设为pending的长度
            for special in self.special_tokens:                             #改循环在遍历所有的specialtoken，避免一个specialtoken被切开，如果一段文本的末尾是一个specialtoken的开头，就让last停在这个specialtoken的前面
                for length in range(1, len(special)):                       
                    prefix = special[:length]
                    if pending.endswith(prefix):
                        start = len(pending) - length
                        scan_limit = min(scan_limit, start)
            if self.special_tokens:                                   #没有special token的时候，pending会被”“空字符串切成一个个单字符，加入条件避免该情况
                for match in re.finditer(joined_special_tokens, pending):
                    if match.end() <= scan_limit:                             #这段文本没有超过文本上限，直接把last设为这个specialtoken的末尾
                        last = match.end()
                    elif match.start() < scan_limit:                          #specialtoken的头尾正好跨过了文本上限，如果正常切会破坏这个特殊token，因此要讲文本上限缩短
                        scan_limit = match.start()
                        break
            for i in range(last, scan_limit - 1):
                if not pending[i].isspace() and pending[i+1].isspace():       #第i位不是空格且i+1是空格
                    last = i+1
            if last > 0:                                                  
                yield from self.encode(pending[:last])
                pending = pending[last:]
        yield from self.encode(pending)

    @classmethod
    def from_files(cls, vocab_filepath:str, merges_filepath:str, special_tokens:list[str] | None = None):
        with open(vocab_filepath) as f:                             #读取vocab的内容并更新vocab
            raw = json.load(f)
            byte_to_char = gpt2_bytes_to_unicode()
            char_to_byte = {char: byte for byte, char in byte_to_char.items()}
            vocab:dict[int,bytes] = {}
            for token_text, token_id in raw.items():
                piece = bytes([char_to_byte[token_char] for token_char in token_text])
                vocab[token_id] = piece
        with open(merges_filepath) as f:                            #merges
            merges:list[tuple[bytes, bytes]] = []
            for line in f:
                splited_list = line.split()
                bytes0 = bytes([char_to_byte[ch] for ch in splited_list[0]])
                bytes1 = bytes([char_to_byte[ch] for ch in splited_list[1]])
                tuple_bytes:tuple[bytes, bytes] = (bytes0, bytes1)
                merges.append(tuple_bytes)
        return cls(vocab, merges, special_tokens)


#if __name__ == "__main__":
