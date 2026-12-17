"""在同样的 OWT 窗口和初值上对照权重共享，使用第 7 章的训练循环。"""
import argparse
from contextlib import redirect_stdout
from pathlib import Path
import json
import hashlib
import torch
import numpy as np
from cs336_basics import train
from cs336_basics.data import get_batch
from cs336_basics.transformer import TransformerLM

class PilotLM(TransformerLM):
    def __init__(self, **kwargs):
        tie = kwargs['variant'] == 'tied'
        super().__init__(**dict(kwargs,variant='tied'))
        # 两个模型以完全相同的数值开始。对照组允许输出矩阵单独训练。
        if not tie:
            self.lm_head.weight = torch.nn.Parameter(self.token_embeddings.weight.detach().clone())
        assert torch.equal(self.lm_head.weight, self.token_embeddings.weight)
        assert (self.lm_head.weight is self.token_embeddings.weight) == tie

def run(data, dest, init_seed=42):
    torch.set_num_threads(3)
    dest.mkdir(exist_ok=False,parents=True)
    windows=dest/'windows'
    windows.mkdir()
    size=4
    steps=400
    cfg=dict(batch_size=size, context_length=128, eval_batches=10, vocab_size=32000, seed=init_seed, steps=steps)
    (windows/'pack.json').write_text(json.dumps(cfg,indent=2))
    hashes={}
    for split, n, seed in [('train',steps,42), ('valid',10,43)]:
        torch.manual_seed(seed)
        dataset=np.memmap(data/f'owt_{split}.bin', mode='r', dtype=np.uint16)
        out=windows/(split+'.bin')
        with out.open('xb') as fh:
            for i in range(n):
                x,y=get_batch(dataset,size,cfg['context_length'],'cpu')
                fh.write(torch.cat([x,y[:,-1:]],dim=1).numpy().astype('<u2').tobytes())
        hashes[split]=hashlib.sha256(out.read_bytes()).hexdigest()
    (windows/'sha256.json').write_text(json.dumps(hashes,indent=2))
    for tag in ('base','tied'):
        args=argparse.Namespace(**cfg, variant=tag, train_data=windows/'train.bin', val_data=windows/'valid.bin',
                device='cpu', d_model=128, d_ff=384, num_heads=4, num_layers=2, rope_theta=10000.,
                packed=True, out_dir=dest/tag, grad_clip=1., beta1=.9, beta2=.95, eps=1e-8,weight_decay=.1,
                min_lr=.0001, max_lr=.003, warmup_steps=20,cosine_steps=steps, eval_size=size, micro_batch_size=size,
                log_every=5,eval_every=20,save_every=steps,stop_at=None,time_limit=None,resume=None)
        log=dest/(tag+'.log')
        with log.open('x') as f, redirect_stdout(f):
            train.train(args, model_class=PilotLM)
        print(tag, log.read_text().splitlines()[-2],flush=True)

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=root/'data/encoded')
    p.add_argument('--dest',type=Path,default=root/'pilot-owt')
    p.add_argument('--init-seed',type=int,default=42,help='只改变模型初值，保持抽样窗口不变')
    opt=p.parse_args()
    run(opt.data,opt.dest,opt.init_seed)
