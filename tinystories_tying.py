"""在相同的 TinyStories 窗口上比较标准初始化、匹配初值的独立权重和共享权重。"""
import argparse
from contextlib import redirect_stdout
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from cs336_basics.data import get_batch
from cs336_basics.train import train
from cs336_basics.transformer import TransformerLM
from pilot7 import PilotLM


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def prepare_windows(data, folder, settings):
    folder.mkdir()
    hashes = {}
    for name, count, seed in [('train', settings['steps'], 42), ('valid', settings['eval_batches'], 43)]:
        source = data / f'tinystories_{name}.bin'
        tokens = np.memmap(source, dtype='<u2', mode='r')
        target = folder / (name + '.bin')
        torch.manual_seed(seed)
        with target.open('xb') as f:
            for _ in range(count):
                x, y = get_batch(tokens, settings['batch_size'], settings['context_length'], 'cpu')
                f.write(torch.cat([x, y[:, -1:]], dim=1).numpy().astype('<u2').tobytes())
        hashes[name] = digest(target)
    (folder / 'pack.json').write_text(json.dumps(settings, indent=2))
    return hashes


def run(data:Path, dest:Path):
    torch.set_num_threads(3)
    expected = {name:h for h,name in (line.split() for line in
                Path(__file__).with_name('corpora.sha256').read_text().splitlines()) if name.startswith('tinystories')}
    for name, h in expected.items():
        if digest(data / name) != h:
            raise ValueError(f'{name} 与原实验校验值不符')
    dest.mkdir(parents=True, exist_ok=False)
    tags = ['original', 'matched', 'tied']
    results = []
    for i, seed in enumerate([42, 43, 44]):
        folder = dest / f'seed-{seed}'
        folder.mkdir()
        settings = dict(batch_size=4, context_length=128, eval_batches=10, vocab_size=10000, seed=seed, steps=1000)
        windows = folder / 'windows'
        hashes = prepare_windows(data, windows, settings)
        if i == 0:
            reference = hashes
        assert hashes == reference
        starts = {}
        # 轮换顺序，让每个模型各有一次排在第一、第二和第三位。
        for order, tag in enumerate(tags[i:] + tags[:i], 1):
            output = folder / tag
            variant = 'tied' if tag == 'tied' else 'base'
            args = argparse.Namespace(**settings, train_data=windows/'train.bin', val_data=windows/'valid.bin',
                device='cpu', d_model=128, d_ff=384, num_heads=4, num_layers=2, rope_theta=10000.,
                variant=variant, packed=True, out_dir=output, grad_clip=1., beta1=.9, beta2=.95,
                eps=1e-8, weight_decay=.1, min_lr=.0001, max_lr=.003, warmup_steps=50,
                cosine_steps=1000, eval_size=4, micro_batch_size=4, log_every=10, eval_every=50,
                save_every=1000, stop_at=None, time_limit=None, resume=None)
            def create_model(**kw):
                model = (TransformerLM if tag == 'original' else PilotLM)(**kw)
                assert (model.lm_head.weight is model.token_embeddings.weight) == (tag == 'tied')
                body = hashlib.sha256()
                state = hashlib.sha256()
                for key, tensor in model.state_dict().items():
                    raw = tensor.detach().numpy().tobytes()
                    state.update(raw)
                    if key not in ('lm_head.weight', 'token_embeddings.weight'):
                        body.update(raw)
                starts[tag] = dict(initial_sha256=state.hexdigest(), body_sha256=body.hexdigest(),
                                   parameters=sum(p.numel() for p in model.parameters()))
                assert len({item['body_sha256'] for item in starts.values()}) == 1
                if 'matched' in starts and 'tied' in starts:
                    assert starts['matched']['initial_sha256'] == starts['tied']['initial_sha256']
                return model
            print('start', seed, tag, flush=True)
            start = time.perf_counter()
            with (folder / f'{tag}.log').open('x') as log, redirect_stdout(log):
                train(args, model_class=create_model)
            seconds = time.perf_counter()-start
            metrics = [json.loads(line) for line in (output/'metrics.jsonl').read_text().splitlines()]
            end = metrics[-1]
            checkpoint = output/f"step_{end['step']:06d}.pt"
            assert end['step'] == settings['steps'] and len([r for r in metrics if 'val_loss' in r]) == 20
            result = dict(seed=seed, group=tag, order=order, **starts[tag], validation_step=end['step'],
                          tokens=end['tokens'], val_loss=end['val_loss'], wall_s=end['wall_s'], total_s=seconds,
                          checkpoint_sha256=digest(checkpoint))
            with (dest/'runs.csv').open('a',newline='') as f:
                writer = csv.DictWriter(f,fieldnames=list(result))
                if not results:
                    writer.writeheader()
                writer.writerow(result)
            results.append(result)
            print('done', seed, tag, round(seconds,2), end['val_loss'], flush=True)
    meta = dict(torch=str(torch.__version__), device='cpu', num_threads=torch.get_num_threads(),
                source_sha256=expected, windows_sha256=reference, train_window_seed=42, valid_window_seed=43)
    (dest/'sampling.json').write_text(json.dumps(meta,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/encoded'))
    parser.add_argument('--dest', type=Path, default=Path('tinystories-tying'))
    args = parser.parse_args()
    run(args.data, args.dest)
