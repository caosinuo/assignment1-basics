import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from .checkpoint import load_checkpoint, save_checkpoint
from .data import get_batch
from .loss import cross_entropy
from .optimizer import AdamW, get_lr_cosine_schedule, gradient_clipping
from .transformer import TransformerLM


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练 Transformer 语言模型", allow_abbrev=False)
    parser.add_argument("--train-data", type=Path, help="训练集，使用 uint16 的 .bin 或一维整数 .npy")
    parser.add_argument("--val-data", type=Path, help="验证集，格式与训练集相同")
    parser.add_argument("--out-dir", type=Path, help="本次运行的空目录，默认在 runs 下新建")
    parser.add_argument("--resume", type=Path, help="从指定的 .pt 和同目录的 config.json 恢复")
    parser.add_argument("--device", default="auto", help="auto、cpu、mps、cuda 或 cuda:0")
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--variant", choices=["base","no_norm","post_norm","nope","silu","tied"], default="base")
    parser.add_argument("--eval-size", type=int, default=64)
    parser.add_argument("--packed", action="store_true", help="使用按原抽样顺序预先取出的完整窗口")
    parser.add_argument("--stop-at", type=int, help="先保存这一阶段，沿用完整学习率计划")
    parser.add_argument("--time-limit", type=int, help="训练时间限制，单位秒")
    # TinyStories的基础模型配置
    parser.add_argument("--vocab-size", type=int, default=10000)
    parser.add_argument("--context-length", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--d-ff", type=int, default=1344)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=16)
    parser.add_argument("--rope-theta", type=float, default=10000.0)

    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--steps", type=int, default=20000, help="含已完成步数在内的总训练步数")
    parser.add_argument("--max-lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, help="默认预热总步数的5%%，最多1000步")
    parser.add_argument("--cosine-steps", type=int, help="余弦退火结束的步数，默认等于总步数")
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0, help="设为0时关闭梯度裁剪")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=2000)

    args = parser.parse_args()
    if args.resume:
        args.resume = args.resume.resolve()
        # 恢复原模型和训练计划，允许重新指定设备、语料位置和输出目录
        config = json.loads(args.resume.with_name("config.json").read_text(encoding="utf-8"))
        for key in ("resume", "out_dir", "device", "stop_at", "time_limit"):
            config.pop(key, None)
        config.setdefault("variant", "base")
        parser.set_defaults(**config)
        args = parser.parse_args()
        for key in ("vocab_size", "context_length", "d_model", "d_ff", "num_layers", "num_heads",
                    "rope_theta", "beta1", "beta2", "eps", "weight_decay", "variant", "batch_size"):
            if getattr(args, key) != config[key]:
                parser.error(f"续训时需要保持 {key} 与存档一致")

    if args.train_data is None or args.val_data is None:
        parser.error("首次训练需要指定 --train-data 和 --val-data")
    if args.warmup_steps is None:
        args.warmup_steps = min(1000, args.steps // 20)
    if args.cosine_steps is None:
        args.cosine_steps = args.steps
    if not 0 <= args.warmup_steps < args.cosine_steps:
        parser.error("需要满足 0 <= warmup_steps < cosine_steps")
    if not 0 <= args.min_lr <= args.max_lr or args.grad_clip < 0:
        parser.error("学习率范围或梯度裁剪阈值无效")
    if not (0 <= args.beta1 < 1 and 0 <= args.beta2 < 1 and args.eps > 0 and args.weight_decay >= 0):
        parser.error("AdamW 参数无效")
    if min(args.steps, args.batch_size, args.context_length, args.eval_batches, args.eval_every,
           args.save_every, args.log_every, args.vocab_size, args.num_layers, args.d_model, args.d_ff) <= 0:
        parser.error("训练步数、模型维度、批量大小和记录间隔都必须为正数")

    if args.micro_batch_size <= 0 or args.batch_size % args.micro_batch_size:
        parser.error("batch-size 需要是 micro-batch-size 的整数倍")
    args.train_data = args.train_data.resolve()
    args.val_data = args.val_data.resolve()
    if args.out_dir is None:
        args.out_dir = Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if args.device == "auto":
        if torch.cuda.is_available():
            args.device = "cuda"
        elif torch.backends.mps.is_available():
            args.device = "mps"
        else:
            args.device = "cpu"
    return args


def load_tokens(path:Path, context_length:int, vocab_size:int) -> np.ndarray:
    if path.suffix == ".npy":
        tokens = np.load(path, mmap_mode="r", allow_pickle=False)
    elif path.suffix == ".bin":
        tokens = np.memmap(path, dtype=np.uint16, mode="r")
    else:
        raise ValueError(f"{path} 需要先编码成 .bin 或 .npy 格式的 token ID")

    if tokens.ndim != 1 or tokens.dtype.kind not in "iu" or len(tokens) <= context_length:
        raise ValueError(f"{path} 应为长度大于 context_length 的一维整数数组")
    sample = tokens[:4096]                                          #只抽查开头，避免将大文件全部读入内存
    if sample.min() < 0 or sample.max() >= vocab_size:
        raise ValueError(f"{path} 中的 token ID 超出了词表范围")
    return tokens


@torch.no_grad()
def evaluate(model:TransformerLM, dataset:np.ndarray, args:argparse.Namespace) -> float:
    model.eval()
    total_loss = torch.zeros((), device=args.device)
    # 固定验证样本，退出后恢复get_batch使用的CPU随机状态
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(args.seed + 1)
        for i in range(args.eval_batches):
            inputs, targets = read_batch(dataset, args, i, args.eval_size)
            # 验证不需要保存梯度。小 batch 实验也使用相同的固定验证集。
            eval_micro = min(32, args.eval_size)
            for x, y in zip(inputs.split(eval_micro), targets.split(eval_micro)):
                total_loss += cross_entropy(model(x), y) * (len(x) / args.eval_size)
    model.train()
    return total_loss.item() / args.eval_batches


def read_batch(data, args, index, size):
    if not args.packed:
        return get_batch(data, size, args.context_length, args.device)
    windows = data.reshape(-1, size, args.context_length + 1)
    ids = torch.from_numpy(windows[index].astype(np.int64)).to(args.device)
    return ids[:, :-1], ids[:, 1:]


def save_step(model, optimizer, step:int, out_dir:Path) -> None:
    path = out_dir / f"step_{step:06d}.pt"
    temporary = path.with_suffix(".pt.part")                         #写完后再改名，避免误读中断时留下的半份存档
    with temporary.open("xb") as file:
        save_checkpoint(model, optimizer, step, file)
    temporary.rename(path)
    print(f"保存完成 {path}", flush=True)


def train(args:argparse.Namespace, model_class=TransformerLM) -> None:
    begin = time.monotonic()
    train_data = load_tokens(args.train_data, args.context_length, args.vocab_size)
    val_data = load_tokens(args.val_data, args.context_length, args.vocab_size)
    if args.packed:
        meta = json.loads(args.train_data.with_name("pack.json").read_text())
        for key in ("batch_size","context_length","eval_batches","vocab_size","seed"):
            if meta[key] != getattr(args,key):
                raise ValueError(f"所选配置与预取数据不符 {key}")
        if args.steps > meta["steps"] or args.eval_size != args.batch_size:
            raise ValueError("预取窗口数与训练或验证计划不符")
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise ValueError(f"{args.out_dir} 已有文件，请使用空目录或省略 --out-dir")

    deadline = begin + (args.time_limit or float("inf"))
    if args.device.startswith("cuda"):
        torch.set_float32_matmul_precision("high")
        gpu = torch.cuda.get_device_properties(0)
        print(f"{gpu.name}  {gpu.total_memory / 2**20:.0f} MiB  torch={torch.__version__}  TF32={torch.backends.cuda.matmul.allow_tf32}", flush=True)
    torch.manual_seed(args.seed)
    model = model_class(vocab_size=args.vocab_size, context_length=args.context_length,
                          d_model=args.d_model, num_layers=args.num_layers, num_heads=args.num_heads,
                          d_ff=args.d_ff, rope_theta=args.rope_theta, variant=args.variant).to(args.device)
    optimizer = AdamW(model.parameters(), lr=args.max_lr, betas=(args.beta1, args.beta2),
                      eps=args.eps, weight_decay=args.weight_decay)

    tokens_per_step = args.batch_size * args.context_length
    start_step = 0
    tokens_before = 0
    elapsed_before = 0.0
    if args.resume:
        start_step = load_checkpoint(args.resume, model, optimizer)
        if start_step >= args.steps:
            raise ValueError(f"已经完成 {start_step} 步，--steps 需要大于已完成的步数")
        tokens_before = start_step * tokens_per_step
        previous_log = args.resume.with_name("metrics.jsonl")
        if previous_log.exists():
            with previous_log.open(encoding="utf-8") as file:
                for line in file:
                    record = json.loads(line)
                    if record["step"] == start_step:
                        elapsed_before = record["elapsed_s"]
                        tokens_before = record["tokens"]
                        break

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "config.json").open("x", encoding="utf-8") as file:
        json.dump(vars(args), file, indent=2, default=str, ensure_ascii=False)
    print(f"输出目录 {args.out_dir.resolve()}", flush=True)
    print(f"device={args.device}  parameters={sum(p.numel() for p in model.parameters()):,}  "
          f"steps={start_step}/{args.steps}  tokens/step={tokens_per_step}", flush=True)

    model.train()
    loss_sum = torch.zeros((), device=args.device)
    last_step = start_step
    best = float("inf")
    unstable = 0
    start_time = last_time = time.perf_counter()
    with (args.out_dir / "metrics.jsonl").open("x", encoding="utf-8") as log:
        for step in range(start_step + 1, args.steps + 1):
            lr = get_lr_cosine_schedule(step, args.max_lr, args.min_lr, args.warmup_steps, args.cosine_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr                                    #每次更新前设置本步的学习率

            inputs, targets = read_batch(train_data, args, step-1, args.batch_size)
            optimizer.zero_grad(set_to_none=True)
            # 各小批次样本数相同，累积平均梯度后再做一次裁剪和更新
            for x, y in zip(inputs.split(args.micro_batch_size), targets.split(args.micro_batch_size)):
                loss = cross_entropy(model(x), y) * (args.micro_batch_size / args.batch_size)
                loss.backward()
                loss_sum += loss.detach()
            if args.grad_clip > 0:
                gradient_clipping(model.parameters(), args.grad_clip)
            optimizer.step()

            final = step == args.steps or step == args.stop_at or time.monotonic() >= deadline
            check_val = final or step % args.eval_every == 0
            save = final or step % args.save_every == 0
            if not (check_val or save or step == 1 or step % args.log_every == 0):
                continue

            count = step - last_step
            train_loss = loss_sum.item() / count
            speed = count * tokens_per_step / (time.perf_counter() - last_time)
            if not math.isfinite(train_loss):
                raise FloatingPointError(f"第 {step} 步训练损失异常，请检查学习率")
            tokens_seen = tokens_before + (step - start_step) * tokens_per_step
            record = {"step": step, "tokens": tokens_seen, "lr": lr,
                      "train_loss": train_loss, "tokens_per_s": speed}
            if args.device.startswith("cuda"):
                record["peak_gpu_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
            if check_val:
                val_loss = evaluate(model, val_data, args)
                if not math.isfinite(val_loss):
                    raise FloatingPointError(f"第 {step} 步验证损失异常")
                record["val_loss"] = val_loss
                record["val_perplexity"] = math.exp(val_loss) if val_loss < 709 else None
                best = min(best, val_loss)
                unstable = unstable + 1 if val_loss > max(2*best, math.log(args.vocab_size)+0.5) else 0
            record["wall_s"] = time.monotonic() - begin
            record["elapsed_s"] = elapsed_before + time.perf_counter() - start_time
            message = json.dumps(record, allow_nan=False)
            print(message, file=log, flush=True)
            print(message, flush=True)

            if unstable >= 3 or (check_val and val_loss > 100):
                raise FloatingPointError(f"step={step} extreme validation loss {val_loss}, best={best}")
            if save:
                save_step(model, optimizer, step, args.out_dir)
            if final:
                break
            loss_sum.zero_()
            last_step = step
            last_time = time.perf_counter()                         #训练吞吐量不计入验证和保存所用的时间


if __name__ == "__main__":
    try:
        train(parse_args())
    except FloatingPointError as error:
        print("DIVERGED", error, flush=True)
        raise SystemExit(42)
