"""只读核对导出的词表、计分题中的理论量和日志，不需要原始语料或 GPU。"""
from pathlib import Path
import csv
import hashlib
import json
import math
import torch
from cs336_basics.encode_dataset import EOT, load_bpe
from cs336_basics.tokenizer import Tokenizer

root = Path(__file__).resolve().parent
records = root / "records"

def table(name):
    with (records / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_bpe():
    profile = json.loads((records / "bpe-profile.json").read_text())
    for name, size in [("tinystories", 10000), ("owt", 32000)]:
        combined = root / f"{name}-bpe.txt"
        assert hashlib.sha256(combined.read_bytes()).hexdigest() == profile[name]["bpe_sha256"]
        vocab, merges = load_bpe(combined, size)
        folder = root / "vocab" / name
        tok = Tokenizer.from_files(str(folder / "vocab.json"), str(folder / "merges.txt"), [EOT])
        assert tok.vocab == vocab and tok.merges == merges
        text = f"A story.  你好！{EOT}Next story."
        assert tok.decode(tok.encode(text)) == text
        longest = max(map(len, vocab.values()))
        print(name, len(vocab), len(merges), [v.decode() for v in vocab.values() if len(v) == longest])


def check_compute():
    V = 50257
    for row in table("transformer.csv"):
        L, D, T, H = (int(row[k]) for k in ("layers", "width", "length", "heads"))
        F = 8*D/3 if row["model"] == "XL-AdamW" else 64*round(8*D/3/64)
        P = 2*V*D + L*(4*D*D + 3*D*F + 2*D) + D
        forward = L*(8*T*D**2 + 4*T*T*D + 6*T*D*F) + 2*T*D*V
        assert int(row["params"]) == P and int(row["total_flops"]) == forward
        if row["model"] == "XL-AdamW":
            data = json.loads((records / "adamw.json").read_text())
            activation = 4*T*(L*(8*D + 4*F + 2*H*T) + D + 2*V)
            assert 16*P == data["fixed_bytes"] and activation == data["per_sequence_activation_bytes"]
            assert (80e9 - 16*P) // activation == data["max_batch_80GB"]
            hours = (3*1024*forward + 13*P)*400000 / (0.5*495e12) / 3600
            assert math.isclose(hours, data["hours"])
            print("XL / AdamW", int(P), "parameters,", round(hours, 2), "hours")
    losses = table("sgd.csv")
    for rate in [1, 10, 100, 1000]:
        torch.manual_seed(42)
        w = (torch.randn(10,10)*5).requires_grad_()
        for step, row in enumerate(losses, 1):
            loss = w.square().mean()
            assert math.isclose(loss.item(), float(row[f"loss_lr_{rate}"]), rel_tol=1e-5, abs_tol=1e-12)
            loss.backward()
            with torch.no_grad():
                w -= (rate / math.sqrt(step)) * w.grad
                w.grad = None
    print("SGD", len(losses), "iterations x 4 rates")


def check_metrics():
    expts = table("experiments.csv")
    val = table("validation.csv")
    assert len(expts) == 18
    for run in expts:
        points = [r for r in val if r["name"] == run["name"]]
        assert int(run["val_step"]) == int(points[-1]["step"])
        assert math.isclose(float(run["val_loss"]), float(points[-1]["val_loss"]))
        print(run["name"], run["state"], run["val_step"], round(float(run["val_loss"]), 4))
    pilots = table("pilot-repeats.csv")
    for seed in ["42", "43", "44"]:
        values = [next(float(p["val_loss"]) for p in pilots if p["seed"] == seed and
                       p["variant"] == variant and p["step"] == "400") for variant in ("base","tied")]
        print("CPU seed", seed, "shared - independent", round(values[1] - values[0], 4))



def check_tying():
    name = "tinystories-tying/"
    runs = table(name+"runs.csv")
    tests = table(name+"recheck.csv")
    logs = table(name+"metrics.csv")
    assert len(runs) == len(tests) == 9
    for seed in ["42", "43", "44"]:
        by_group = {r["group"]:r for r in runs if r["seed"]==seed}
        assert set(by_group)=={"original","matched","tied"}
        assert len({r["body_sha256"] for r in by_group.values()})==1
        assert by_group["matched"]["initial_sha256"]==by_group["tied"]["initial_sha256"]
        for group, summary in by_group.items():
            points = [r for r in logs if r["seed"]==seed and r["group"]==group and r["val_loss"]]
            assert [int(p["step"]) for p in points]==list(range(50,1001,50))
            assert int(points[-1]["tokens"])==512000
            value = float(points[-1]["val_loss"])
            check = next(r for r in tests if r["seed"]==seed and r["group"]==group)
            assert abs(float(check["reloaded_loss"])-value)<1e-6
            assert value==float(summary["val_loss"])
            assert int(summary["parameters"])==(1706624 if group=="tied" else 2986624)
            print("TinyStories", seed, group, round(value,4), "extra", round(float(check["extra_loss"]),4))
    indices = sorted(json.loads((records/name/"extra-starts.json").read_text()))
    assert len(indices)==256 and all(b-a>=129 for a,b in zip(indices,indices[1:]))


if __name__ == "__main__":
    check_bpe()
    check_compute()
    check_metrics()
    check_tying()
