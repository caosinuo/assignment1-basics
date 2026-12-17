"""复读 9 个最终存档，核对原验证损失，再用额外的 256 段 TinyStories 做配对复查。"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from cs336_basics.loss import cross_entropy
from cs336_basics.transformer import TransformerLM
from tinystories_tying import digest


def new_windows(dataset):
    # 复原训练期间的 40 个验证窗口，排除所有重叠位置（含最后的目标）。
    rng = torch.Generator().manual_seed(43)
    n = len(dataset) - 128
    previous = [i for _ in range(10) for i in torch.randint(n, (4,), generator=rng).tolist()]
    rng.manual_seed(2026)
    starts = []
    for i in torch.randint(n, (1024,), generator=rng).tolist():
        if all(abs(i-j) >= 129 for j in previous + starts):
            starts.append(i)
        if len(starts) == 256:
            break
    assert len(starts) == 256
    def windows(indices):
        return np.stack([dataset[i:i+129] for i in indices])
    return starts, windows(previous), windows(starts)


@torch.inference_mode()
def evaluate(model, windows):
    losses = []
    for batch in torch.from_numpy(windows.astype(np.int64)).split(4):
        loss = cross_entropy(model(batch[:, :-1]), batch[:, 1:])
        losses.append(loss)
    return (sum(losses) / len(losses)).item()


def check(data:Path, runs:Path):
    torch.set_num_threads(3)
    valid = data/'tinystories_valid.bin'
    meta = json.loads((runs/'sampling.json').read_text())
    assert digest(valid) == meta['source_sha256'][valid.name]
    starts, regular, extra = new_windows(np.memmap(valid, dtype='<u2', mode='r'))
    rows = list(csv.DictReader((runs/'runs.csv').read_text().splitlines()))
    assert len(rows) == 9
    for r in rows:
        folder = runs / ('seed-' + r['seed'])
        for split in ['train','valid']:
            assert digest(folder/'windows'/f'{split}.bin') == meta['windows_sha256'][split]
        assert (folder/'windows/valid.bin').read_bytes() == regular.tobytes()
        run = folder / r['group']
        config = json.loads((run/'config.json').read_text())
        path = run / 'step_001000.pt'
        assert digest(path) == r['checkpoint_sha256']
        saved = torch.load(path, map_location='cpu', weights_only=True)
        assert saved['iteration'] == 1000
        model = TransformerLM(**{k:config[k] for k in ['vocab_size','context_length','d_model',
                              'num_heads','num_layers','d_ff','rope_theta','variant']})
        model.load_state_dict(saved['model'])
        model.eval()
        assert sum(p.numel() for p in model.parameters()) == int(r['parameters'])
        assert torch.equal(model.token_embeddings.weight,model.lm_head.weight) == (r['group']=='tied')
        r['reloaded_loss'] = evaluate(model,regular)
        assert abs(r['reloaded_loss'] - float(r['val_loss'])) < 1e-6
        r['extra_loss'] = evaluate(model,extra)
        print(r['seed'], r['group'], r['reloaded_loss'], r['extra_loss'],flush=True)
    with (runs/'recheck.csv').open('x',newline='') as f:
        names = ['seed','group','reloaded_loss','extra_loss']
        writer = csv.DictWriter(f,fieldnames=names,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    with (runs/'extra-starts.json').open('x') as f:
        json.dump(starts,f)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('data/encoded'))
    parser.add_argument('--runs',type=Path,default=Path('tinystories-tying'))
    args = parser.parse_args()
    check(args.data,args.runs)
