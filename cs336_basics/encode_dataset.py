import argparse
import ast
import fcntl
import hashlib
import json
import mmap
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .tokenizer import Tokenizer

EOT = "<|endoftext|>"
MARKER = EOT.encode("utf-8")
tokenizer: Tokenizer


def load_bpe(path:Path, vocab_size:int):
    vocab, merges = ast.literal_eval(path.read_text(encoding="utf-8"))     #读取train_bpe保存的(vocab, merges)
    if len(vocab) != vocab_size or set(vocab) != set(range(vocab_size)):
        raise ValueError(f"{path} 的词表大小或ID范围有误")
    if vocab.get(256) != MARKER or len(merges) != vocab_size - 257:
        raise ValueError(f"{path} 的特殊token或合并次数不匹配")
    return vocab, merges


def init_worker(vocab, merges):
    global tokenizer
    tokenizer = Tokenizer(vocab, merges, [EOT])                         #每个进程只初始化一次，后续复用缓存


def chunk_ranges(path:Path, start:int, chunk_size:int):
    with path.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
        while start < len(data):
            position = data.find(MARKER, start + chunk_size)
            end = len(data) if position == -1 else position + len(MARKER)
            yield start, end                                            #完整保留分隔符和文件结尾的正文
            start = end


def encode_chunk(path:Path, start:int, end:int):
    with path.open("rb") as file:
        file.seek(start)
        raw = file.read(end - start)
    ids = tokenizer.encode(raw.decode("utf-8"))
    count = raw.count(MARKER)
    if len(raw) != end - start or ids.count(256) != count:
        raise ValueError(f"{path} 在字节区间 [{start}, {end}) 读入或分隔符计数出错")
    if b"".join(map(tokenizer.vocab.__getitem__, ids)) != raw:           #验证编码能还原原文，包含换行和空格
        raise ValueError(f"{path} 在字节区间 [{start}, {end}) 解码不一致")
    return np.asarray(ids, dtype=np.uint16).tobytes(), count


def ordered_chunks(pool, path:Path, start:int, chunk_size:int, workers:int):
    pending = deque()
    for left, right in chunk_ranges(path, start, chunk_size):
        pending.append((right, pool.submit(encode_chunk, path, left, right)))
        if len(pending) >= 2 * workers:                                 #限制等待写盘的块数，按原文顺序取出
            end, job = pending.popleft()
            yield end, job.result()
    while pending:
        end, job = pending.popleft()
        yield end, job.result()


def encode_file(pool, source:Path, target:Path, bpe_hash:str, workers:int, chunk_size:int):
    stat = source.stat()
    size = stat.st_size
    if size == 0:
        raise ValueError(f"{source} 是空文件")
    identity = {"source": str(source.resolve()), "bytes": size, "mtime_ns": stat.st_mtime_ns,
                "bpe_sha256": bpe_hash, "dtype": "uint16"}
    partial = target.with_suffix(".bin.part")
    progress = target.with_suffix(".jsonl")
    with progress.open("a+", encoding="utf-8") as log:
        fcntl.flock(log, fcntl.LOCK_EX | fcntl.LOCK_NB)                 #同一个输出文件只允许一个写入进程
        log.seek(0)
        header = log.readline()
        if not header:
            if target.exists() or partial.exists():
                raise FileExistsError(f"{target} 已有数据，请使用新的输出目录")
            print(json.dumps(identity), file=log, flush=True)
        elif json.loads(header) != identity:
            raise ValueError(f"{target} 的输入文件或词表已更改，请使用新的输出目录")

        start = tokens = markers = 0
        elapsed = 0.0
        for line in log:
            row = json.loads(line)
            start, tokens, markers = row["input_bytes"], row["tokens"], row["eot"]
            elapsed = row["seconds"]
        if target.exists():
            if start != size or target.stat().st_size != tokens * 2:
                raise ValueError(f"{target} 和进度记录不一致")
            print(f"已完成，跳过 {target}  tokens={tokens:,}", flush=True)
            return
        if tokens and (not partial.exists() or partial.stat().st_size < tokens * 2):
            raise ValueError(f"{partial} 缺少已记录的数据")

        print(f"开始 {source.name}  {start:,}/{size:,} bytes", flush=True)
        begin = last_report = time.perf_counter()
        with partial.open("r+b" if partial.exists() else "xb") as out:
            out.seek(tokens * 2)                                       #从上次完整写入的块末尾继续
            for end, (encoded, count) in ordered_chunks(pool, source, start, chunk_size, workers):
                out.write(encoded)
                out.flush()
                tokens += len(encoded) // 2
                markers += count
                now = time.perf_counter()
                seconds = elapsed + (now - begin)
                row = {"input_bytes": end, "tokens": tokens, "eot": markers, "seconds": seconds}
                print(json.dumps(row), file=log, flush=True)
                if now - last_report >= 10 or end == size:
                    speed = (end - start) / (now - begin)
                    print(f"{source.name} {100 * end / size:.2f}%  tokens={tokens:,}  "
                          f"{speed / 2**20:.2f} MiB/s  剩余约 {(size-end)/speed/60:.1f} 分钟", flush=True)
                    last_report = now
        if partial.stat().st_size != tokens * 2 or source.stat().st_mtime_ns != stat.st_mtime_ns:
            raise ValueError(f"{source} 的输入或输出长度需要检查")
        partial.rename(target)                                         #所有块校验完成后才交给训练脚本
        print(f"保存 {target}  tokens={tokens:,}  bytes/token={size / tokens:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="用各自的BPE词表并行编码TinyStories和OpenWebText")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/encoded"))
    parser.add_argument("--tinystories-bpe", type=Path, help="TinyStories的bpe.txt")
    parser.add_argument("--owt-bpe", type=Path, help="OpenWebText的bpe.txt")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--chunk-mib", type=int, default=1)
    parser.add_argument("--split", choices=["train", "valid", "both"], default="both")
    args = parser.parse_args()
    if not (args.tinystories_bpe or args.owt_bpe):
        parser.error("至少指定一份bpe.txt")
    if args.workers < 1 or args.chunk_mib < 1:
        parser.error("进程数和分块大小必须为正数")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    datasets = [
        ("tinystories", args.tinystories_bpe, 10000, "TinyStoriesV2-GPT4-"),
        ("owt", args.owt_bpe, 32000, "owt_"),
    ]
    for name, bpe, vocab_size, prefix in datasets:
        if not bpe:
            continue
        vocab, merges = load_bpe(bpe, vocab_size)
        bpe_hash = hashlib.sha256(bpe.read_bytes()).hexdigest()
        with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                                 initargs=(vocab, merges)) as pool:
            for split in ("valid", "train"):
                if args.split not in ("both", split):
                    continue
                source = args.data_dir / f"{prefix}{split}.txt"
                target = args.out_dir / f"{name}_{split}.bin"
                encode_file(pool, source, target, bpe_hash, args.workers, args.chunk_mib * 2**20)


if __name__ == "__main__":
    main()
