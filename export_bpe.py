"""把现有训练存档拆成 Tokenizer.from_files 接受的词表和合并表。"""
import argparse
import json
from pathlib import Path
from cs336_basics.encode_dataset import load_bpe, EOT
from cs336_basics.tokenizer import Tokenizer
from tests.common import gpt2_bytes_to_unicode


def export(source:Path, size:int, target:Path):
    vocab, merges = load_bpe(source, size)
    alphabet = gpt2_bytes_to_unicode()

    def to_text(token:bytes) -> str:
        return "".join(alphabet[b] for b in token)

    target.mkdir(parents=True, exist_ok=False)
    vocab_path = target / "vocab.json"
    merges_path = target / "merges.txt"
    raw = {to_text(token):idx for idx, token in vocab.items()}
    with vocab_path.open("x", encoding="utf-8") as file:
        json.dump(raw, file, ensure_ascii=False)
    with merges_path.open("x", encoding="utf-8") as file:
        for a, b in merges:
            file.write(f"{to_text(a)} {to_text(b)}\n")
    restored = Tokenizer.from_files(str(vocab_path), str(merges_path), [EOT])
    assert restored.vocab == vocab and restored.merges == merges
    print(target, len(vocab), len(merges))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("size", type=int)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    export(args.source, args.size, args.target)
