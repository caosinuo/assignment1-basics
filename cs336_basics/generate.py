from __future__ import annotations
import argparse
import json
import math
from pathlib import Path

import torch

from .attention import softmax
from .transformer import TransformerLM
EOT = "<|endoftext|>"


def sample_next_token(logits:torch.Tensor, temperature:float, top_p:float) -> int:
    if not 0 < top_p <= 1 or temperature < 0 or not math.isfinite(temperature):
        raise ValueError("需要满足 0 < top_p <= 1 且 temperature >= 0")
    if temperature == 0:
        return logits.argmax().item()                                  #温度为0时直接选分数最高的token

    scores = logits.float()
    probabilities = softmax((scores - scores.max()) / temperature, dim=-1)
    if top_p == 1:
        return torch.multinomial(probabilities, 1).item()

    probs, ids = torch.sort(probabilities, descending=True)
    cumulative = torch.cumsum(probs, dim=-1)
    probs[1:] = probs[1:].masked_fill(cumulative[:-1] >= top_p, 0)     #保留第一次使累计概率达到top_p的token
    selected = torch.multinomial(probs / probs.sum(), 1)
    return ids[selected].item()


@torch.inference_mode()
def generate(model:TransformerLM, tokenizer:Tokenizer, prompt:str, max_new_tokens:int=256,
             temperature:float=0.8, top_p:float=0.9) -> str:
    end_id = tokenizer.bytes2ID[EOT.encode("utf-8")]
    ids = generate_ids(model, tokenizer.encode(prompt), end_id, max_new_tokens, temperature, top_p)
    return prompt + tokenizer.decode(ids)


@torch.inference_mode()
def generate_ids(model, prompt_ids, end_id, max_new_tokens=256, temperature=0.8, top_p=0.9):
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens 不能小于0")
    device = next(model.parameters()).device
    context = list(prompt_ids) or [end_id]
    generated:list[int] = []
    training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            window = context[-model.context_length:]                    #只保留模型能处理的最近一段上下文
            inputs = torch.tensor([window], dtype=torch.long, device=device)
            logits = model(inputs)[0, -1]                               #取最后一个位置预测下一个token的分数
            token_id = sample_next_token(logits, temperature, top_p)
            if token_id == end_id:
                break
            generated.append(token_id)
            context.append(token_id)
    finally:
        model.train(training)
    return generated


def main():
    from .encode_dataset import load_bpe
    from .tokenizer import Tokenizer
    parser = argparse.ArgumentParser(description="从训练存档生成文本")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--bpe", type=Path, required=True, help="训练语料对应的bpe.txt")
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, help="可选的输出文本路径，保留同名旧文件")
    args = parser.parse_args()

    config = json.loads(args.checkpoint.with_name("config.json").read_text(encoding="utf-8"))
    vocab, merges = load_bpe(args.bpe, config["vocab_size"])
    tokenizer = Tokenizer(vocab, merges, [EOT])

    model = TransformerLM(vocab_size=config["vocab_size"], context_length=config["context_length"],
                          d_model=config["d_model"], d_ff=config["d_ff"], num_layers=config["num_layers"],
                          num_heads=config["num_heads"], rope_theta=config["rope_theta"],
                          variant=config.get("variant","base"))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.to(args.device)
    torch.manual_seed(args.seed)
    text = generate(model, tokenizer, args.prompt, args.max_new_tokens, args.temperature, args.top_p)
    print(text)
    if args.output:
        with args.output.open("x", encoding="utf-8") as file:
            file.write(text)


if __name__ == "__main__":
    main()
