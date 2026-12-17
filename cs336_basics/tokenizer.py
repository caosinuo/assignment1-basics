from functools import lru_cache
import json
from typing import Iterable, Iterator

import regex as re

from .byte_pairs import merge_sequence
from .pretokenization import PAT

PRETOKEN = re.compile(PAT)
SINGLE_BYTES = tuple(bytes([i]) for i in range(256))


def iter_pretokens(text:str) -> Iterator[bytes]:
    for match in PRETOKEN.finditer(text):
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

        self.bytes2ID = {value: key for key, value in self.vocab.items()}
        self.merge_rank = {pair: i for i, pair in enumerate(merges)}       #越早学到的合并规则优先级越高
        self.special_pattern = None
        if self.special_tokens:
            ordered = sorted(self.special_tokens, key=len, reverse=True)
            pattern = "|".join(re.escape(token) for token in ordered)
            self.special_pattern = re.compile(f"({pattern})")              #保留分隔符，重叠时优先匹配长token
        self._cached_piece = lru_cache(maxsize=65536)(self._encode_piece)   #缓存只在当前分词器内使用

    def decode(self, ID_list:list[int]):                    #把ID_list里的ID解码成vocab里对应的bytes加入list里，把这个list join成一个str，用utf-8解码
        bytes_list:list[bytes] = []                     
        for ID in ID_list:
            bytes_list.append(self.vocab[ID])
        Bytes = b"".join(bytes_list)
        output = Bytes.decode("utf-8", errors="replace")
        return output

    def _encode_piece(self, piece:bytes) -> tuple[int, ...]:
        tokens = tuple(SINGLE_BYTES[i] for i in piece)
        limit = len(self.merges)
        while len(tokens) > 1:
            best = limit
            for pair in zip(tokens, tokens[1:]):                          #只查当前片段中实际相邻的pair
                rank = self.merge_rank.get(pair, limit)
                if rank < best:
                    best = rank
            if best == limit:                                             #没有可用的合并规则
                break
            tokens = merge_sequence(tokens, self.merges[best])             #从左到右合并所有不重叠的匹配
        return tuple(self.bytes2ID[token] for token in tokens)

    def encode(self, input:str) -> list[int]:
        ID_list:list[int] = []
        parts = self.special_pattern.split(input) if self.special_pattern else [input]
        for index, part in enumerate(parts):
            if index % 2 == 1:                                            #分隔符在奇数位置，直接写入特殊token的ID
                ID_list.append(self.bytes2ID[part.encode("utf-8")])
                continue
            for piece in iter_pretokens(part):
                if len(piece) > 128:                                      #长片段不放进缓存
                    ID_list.extend(self._encode_piece(piece))
                else:
                    ID_list.extend(self._cached_piece(piece))
        return ID_list

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        pending:str = ""                                              #用于表示已经读到但还没输出的文本，每次将新的piece接到后面，找到确认好的预分词边界，左侧encode，右侧保留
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
            if self.special_pattern:
                for match in self.special_pattern.finditer(pending):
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
        from tests.common import gpt2_bytes_to_unicode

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
