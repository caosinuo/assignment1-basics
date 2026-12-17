"""运行第 7 章实验。每个进程只训练一个模型，结束后释放 GPU。"""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PYTHON = [sys.executable, "-u", "-B", "-m"]
TOTAL = 1280000  # 处理的序列条数，乘 256 后为 327,680,000 个 token


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path, data):
    temp = path.with_suffix(f".{time.time_ns()}.tmp")
    with temp.open("x") as file:
        json.dump(data,file,indent=2,ensure_ascii=False,allow_nan=False)
    temp.replace(path)


def history(folder):
    # 中断后保留各次尝试，只采用最近一次成功恢复的分支。
    rows = {}
    for log in sorted(folder.glob("part-*/metrics.jsonl")):
        cfg = json.loads(log.with_name("config.json").read_text())
        step = int(Path(cfg["resume"]).stem.split("_")[-1]) if cfg.get("resume") else 0
        rows = {k:v for k,v in rows.items() if k <= step}
        for line in log.open():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if not line.endswith("\n"):
                    break
                raise
            rows[row["step"]] = row
    return list(rows.values())


def latest(folder):
    return max(folder.glob("part-*/step_*.pt"),
               key=lambda p:(int(p.stem.split("_")[-1]),p.parent.name), default=None)


def show(folder):
    if (folder/"status.json").exists():
        print((folder/"status.json").read_text())
    for path in sorted(folder.glob("*/result.json")):
        result = json.loads(path.read_text())
        print(path.parent.name,result["state"],result.get("step"),result.get("val_loss"))
    recent = max(folder.glob("*/part-*/metrics.jsonl"),key=lambda p:p.stat().st_mtime, default=None)
    if recent and recent.stat().st_size:
        print(recent.parent.parent.name,recent.read_text().splitlines()[-1])


class Experiments:
    def __init__(self, args):
        self.root = args.out.resolve()
        self.data = args.data.resolve()
        self.smoke = args.smoke
        self.root.mkdir(parents=True,exist_ok=True)
        self.lock = (self.root/"queue.lock").open("a")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.results = {}
        self.baseline = list(csv.DictReader((ROOT/"baseline.csv").open()))

    def status(self, stage, **extra):
        message = dict(stage=stage,updated=time.strftime("%Y-%m-%d %H:%M:%S %z"),**extra)
        write_json(self.root/"status.json", message)
        print(json.dumps(message,ensure_ascii=False),flush=True)

    def check(self):
        if self.smoke:
            return
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("需要可用的 GPU，未自动降级到 CPU")
        if shutil.disk_usage(self.root).free < 3*2**30:
            raise RuntimeError("剩余空间不足 3 GiB，请先检查磁盘")
        for line in (ROOT/"corpora.sha256").read_text().splitlines():
            digest, name = line.split()
            if name.startswith("tinystories") and sha(self.data/name)!=digest:
                raise ValueError(name+" 数据校验失败")

    def run(self, name, lr, variant="base", batch=64, micro=None, dataset="tinystories",
            probe=False, stop_at=None):
        folder = self.root/name
        folder.mkdir(exist_ok=True)
        resultfile = folder/"result.json"
        if resultfile.exists():
            result = json.loads(resultfile.read_text())
            if (result["lr"],result["variant"],result["batch"],result["dataset"]) != (lr,variant,batch,dataset):
                raise RuntimeError(f"{folder} 已有不同配置")
            self.results[name] = result
            return result
        owt = dataset=="owt"
        path = ROOT/"packed" if owt and not self.smoke else self.data
        steps = 4 if self.smoke else round(TOTAL/batch)
        period = max(1,round(steps/100))
        micro = micro or (32 if owt else batch)
        save_every = max(1,math.ceil(steps/(8 if batch==1 else 3)))
        warmup = max(1,round(steps/20))
        if probe:
            stop_at = min(steps,2000)
        if self.smoke:
            micro=min(4,batch)
            while batch%micro: micro-=1
        while True:
            checkpoint = latest(folder)
            target = stop_at or steps
            if checkpoint and int(checkpoint.stem.split("_")[-1])>=target:
                state = "probe" if probe else "done"
                break
            if shutil.disk_usage(folder).free < (10**6 if self.smoke else 1500000000):
                raise RuntimeError("磁盘可用空间不足，保留存档后暂停")
            part = folder/f"part-{time.time_ns()}"
            cmd = PYTHON+["cs336_basics.train","--device","cpu" if self.smoke else "cuda",
                  "--train-data",str(path/f"{dataset}_train.bin"),"--val-data",str(path/f"{dataset}_valid.bin"),
                  "--out-dir",str(part),"--variant",variant,"--vocab-size",str(32000 if owt else 10000),
                  "--batch-size",str(batch),"--micro-batch-size",str(micro),
                  "--steps",str(steps),"--warmup-steps",str(warmup),"--cosine-steps",str(steps),
                  "--max-lr",str(lr),"--min-lr",str(0.0001 if lr>0.0001 else lr/10),
                  "--d-ff",str(2048 if variant=="silu" else 1344),
                  "--log-every",str(max(1,period//20)),"--eval-every",str(period),
                  "--eval-batches","10","--save-every",str(save_every),"--seed","42"]
            if owt and not self.smoke:
                cmd.append("--packed")
            if checkpoint:
                cmd += ["--resume",str(checkpoint)]
            if stop_at:
                cmd += ["--stop-at",str(stop_at)]
            if self.smoke:
                cmd += ["--context-length","8","--d-model","16","--d-ff","64" if variant=="silu" else "48",
                        "--num-heads","2","--num-layers","1","--eval-size","4","--eval-batches","1","--vocab-size","10000"]
            self.status("running",name=name,variant=variant,peak=lr,batch=batch,micro=micro,
                        target=target,part=str(part),resume=str(checkpoint or ""))
            logfile = part.with_suffix(".log")
            with logfile.open("x") as log:
                print(json.dumps(cmd), file=log,flush=True)
                code = subprocess.call(cmd,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,
                                       pass_fds=(self.lock.fileno(),))
            last = logfile.read_text()[-2500:]
            if code==42 and "DIVERGED" in last:
                state="diverged"
                break
            if code and ("CUDA out of memory" in last or "OutOfMemoryError" in last) and micro>1:
                micro = next(i for i in range(micro//2,0,-1) if batch%i==0)
                self.status("retry_smaller_micro",name=name,micro=micro)
                continue
            if code:
                raise RuntimeError(f"{name} exit={code} {last}")
            checkpoint = part/f"step_{target:06d}.pt"
            if not checkpoint.is_file():
                raise RuntimeError(f"缺少存档 {checkpoint}")
            if stop_at and not probe and target < steps:
                self.status("checkpoint_test",name=name,step=target)
                return None
            state="probe" if probe else "done"
            break
        rows = history(folder)
        final = rows[-1] if rows else {}
        if state!="diverged" and (final.get("step")!=target or not math.isfinite(final["val_loss"])):
            raise ValueError(f"{name} 记录不完整")
        result=dict(name=name,state=state,lr=lr,variant=variant,batch=batch,micro=micro,
                    dataset=dataset,step=final.get("step",0),val_loss=final.get("val_loss"),
                    tokens=final.get("tokens",0),elapsed_s=final.get("elapsed_s",0))
        if state=="diverged":
            result["reason"]=last.strip().splitlines()[-1]
        else:
            result["checkpoint"]=str(checkpoint)
            result["sha256"]=sha(checkpoint)
        write_json(resultfile,result)
        self.results[name]=result
        self.status(state,**{k:v for k,v in result.items() if k!="state"})
        self.export()
        return result

    def export(self):
        keys=["name","state","lr","variant","batch","micro","dataset","step","val_loss","tokens","elapsed_s","reason","checkpoint","sha256"]
        with (self.root/"summary.csv").open("w",newline="") as file:
            writer=csv.DictWriter(file,fieldnames=keys)
            writer.writeheader()
            writer.writerows(self.results.values())
        with (self.root/"curves.csv").open("w",newline="") as file:
            keys=["name","step","tokens","elapsed_s","lr","train_loss","val_loss","val_perplexity","tokens_per_s","peak_gpu_mib"]
            writer=csv.DictWriter(file,fieldnames=keys,extrasaction="ignore")
            writer.writeheader()
            for name in self.results:
                rows=self.baseline if name=="lr_001" else history(self.root/name)
                for row in rows:
                    writer.writerow(dict(row,name=name))

    def max_batch(self):
        if self.smoke:
            return 16
        saved=self.root/"capacity.json"
        if saved.exists():
            return json.loads(saved.read_text())["batch"]
        low, high = 8, 16   # 以 8 条为单位，已知 64 可用
        def fits(n):
            cmd=PYTHON+["cs336_basics.capacity",str(n*8)]
            with (self.root/"capacity.log").open("a") as log:
                code=subprocess.call(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,pass_fds=(self.lock.fileno(),))
            if code not in (0,43):
                raise RuntimeError("显存探测失败，详见 capacity.log")
            return code==0
        while fits(high):
            low,high=high,high*2
        while high-low>1:
            mid=(low+high)//2
            if fits(mid): low=mid
            else: high=mid
        write_json(saved,{"batch":low*8,"first_oom":high*8,"unit":8})
        return low*8

    def openweb(self):
        if not self.smoke:
            folder=ROOT/"packed"
            if not (folder/"ready.json").is_file():
                return False
            info=json.loads((folder/"pack.json").read_text())
            for split in ("train","valid"):
                if sha(folder/f"owt_{split}.bin")!=info[split]["sha256"]:
                    raise RuntimeError("OWT 窗口文件校验失败")
            if sha(ROOT/"owt-bpe.txt")!=info["bpe_sha256"]:
                raise RuntimeError("OWT 分词器校验失败")
        r=self.run("owt",.001,dataset="owt")
        if r["state"]=="diverged":
            r=self.run("owt_lower",.0003,dataset="owt")
        if r["state"]=="done" and not self.smoke and not (self.root/"owt.txt").exists():
            subprocess.run(PYTHON+["cs336_basics.sample_owt",r["checkpoint"],str(self.root/"owt.txt")],check=True,cwd=ROOT)
        return True

    def all(self):
        self.check()
        r=self.baseline[-1]
        self.results["lr_001"]=dict(name="lr_001",state="baseline",lr=.001,variant="base",
             batch=64,dataset="tinystories",step=int(r["step"]),val_loss=float(r["val_loss"]),
             elapsed_s=float(r["elapsed_s"]),tokens=int(r["tokens"]))
        rates=[self.results["lr_001"]]
        for name,lr in [("lr_003",.003),("lr_0003",.0003),("lr_01",.01)]:
            rates.append(self.run(name,lr))
        if not any(r["state"]=="diverged" for r in rates):
            for lr in (.03,.1,.3,1.0):
                r=self.run("edge_"+str(lr),lr,probe=True)
                if r["state"]=="diverged" or self.smoke:
                    break
        winner=min((r for r in rates if r["state"] in ("baseline","done")),key=lambda r:r["val_loss"])
        peak=winner["lr"]
        write_json(self.root/"reference.json",winner)
        web_done=self.openweb()
        for variant in ("no_norm","post_norm","nope","silu"):
            self.run(variant,peak,variant)
            if variant=="no_norm":
                self.run("no_norm_lower",peak/10,variant)
        limit=self.max_batch()
        for b in sorted({16,128,limit}-{64}):
            run=self.run("batch_"+str(b),peak,batch=b,micro=b if b<=limit else 64)
            if run["state"]=="diverged":
                self.run("batch_"+str(b)+"_lower",peak/3,batch=b,micro=b if b<=limit else 64)
        if not web_done:
            web_done=self.openweb()
        small=self.run("batch_1",peak,batch=1)
        if small["state"]=="diverged":
            self.run("batch_1_lower",peak/3,batch=1)
        if not web_done and not self.openweb():
            self.status("waiting_for_owt",note="上传完成后重新运行同一命令，已完成的实验将跳过")
            return
        self.export()
        self.status("finished",runs=len(self.results),reference=winner["name"],
                    diverged=[k for k,v in self.results.items() if v["state"]=="diverged"])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["run","status","smoke"])
    parser.add_argument("--data",type=Path,default=ROOT/"data/encoded")
    parser.add_argument("--out",type=Path,default=ROOT/"results")
    args=parser.parse_args()
    if args.action=="status":
        show(args.out)
        return
    args.smoke=args.action=="smoke"
    if args.smoke and args.out.resolve()==ROOT/"results":
        parser.error("测试必须指定另外的 --out")
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        os.environ[key]="1"
    os.environ["PYTHONDONTWRITEBYTECODE"]="1"
    task=Experiments(args)
    try:
        task.all()
    except Exception as e:
        task.status("error",error=str(e))
        raise


if __name__=="__main__":
    main()
