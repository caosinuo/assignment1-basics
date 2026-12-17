"""在 Mac 用完整 OWT 语料预取固定种子会用到的窗口，保持原来的抽样顺序。"""
import hashlib
import json
from pathlib import Path
import os
import numpy as np
import torch
from .data import get_batch
from .transformer import TransformerLM


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    work = Path(__file__).resolve().parents[1]
    src = work / "data" / "encoded"
    target = work / "packed"
    target.mkdir(exist_ok=True)
    expected = {s.split()[1]:s.split()[0] for s in (work/"corpora.sha256").read_text().splitlines()}
    torch.manual_seed(42)
    # 与同一配置的 train.py 一样，初始化参数后再抽取语料，不训练模型。
    model = TransformerLM(32000,256,512,4,16,1344,10000)
    del model
    info = dict(seed=42,batch_size=64,context_length=256,steps=20000,eval_batches=10,
                vocab_size=32000,torch=str(torch.__version__),bpe_sha256=sha(work/"owt-bpe.txt"))
    for split,count in [("train",20000),("valid",10)]:
        source = src / f"owt_{split}.bin"
        first = json.loads(source.with_suffix(".jsonl").open().readline())
        if first["bpe_sha256"] != info["bpe_sha256"] or sha(source)!=expected[source.name]:
            raise ValueError("OWT 语料与词表校验失败")
        if split=="valid":
            torch.manual_seed(43)
        data = np.memmap(source,dtype=np.uint16,mode="r")
        training_state = torch.get_rng_state()
        out = target / source.name
        if out.exists():
            raise FileExistsError(f"保留已有 {out}，如已生成请直接使用。")
        partial = target / f"{source.name}.{os.getpid()}.part"
        with partial.open("xb") as f:
            for step in range(count):
                x,y = get_batch(data,64,256,"cpu")
                windows = torch.cat((x,y[:,-1:]), dim=1)
                f.write(windows.numpy().astype("<u2").tobytes())
                if (step+1)%5000==0:
                    print(split,step+1,flush=True)
        assert partial.stat().st_size == count*64*257*2
        original = torch.get_rng_state()
        torch.set_rng_state(training_state)
        packed = np.memmap(partial,mode="r",dtype="<u2",shape=(count,64,257))
        for i in range(count):
            if i in (0,1,count//2,count-1):
                x,y=get_batch(data,64,256,"cpu")
                assert np.array_equal(x.numpy(),packed[i,:,:-1]) and np.array_equal(y.numpy(),packed[i,:,1:])
            else:
                torch.randint(len(data)-256,(64,),device="cpu")
        assert torch.equal(torch.get_rng_state(),original)
        partial.rename(out)
        info[split]=dict(sha256=sha(out),bytes=out.stat().st_size,source_sha256=expected[source.name])
    with (target/"pack.json").open("x") as f:
        json.dump(info,f,indent=2)
    (target / "ready.json").write_text(json.dumps({"ready": True}))
    print(info)


if __name__ == "__main__":
    main()
