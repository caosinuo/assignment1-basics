"""只需预先编码过的同一条提示词，服务器不需要额外安装 regex。"""
import ast
import json
import sys
from pathlib import Path
import torch
from .generate import generate_ids
from .transformer import TransformerLM


def sample(checkpoint:Path, target:Path):
    root=Path(__file__).resolve().parents[1]
    cfg=json.loads(checkpoint.with_name('config.json').read_text())
    prompt=json.loads((root/'owt_prompt.json').read_text())
    vocab, _ = ast.literal_eval((root/'owt-bpe.txt').read_text(encoding='utf-8'))
    assert vocab[256]==b'<|endoftext|>' and len(vocab)==cfg['vocab_size']==32000
    assert b''.join(vocab[i] for i in prompt['ids']).decode()==prompt['prompt']
    model=TransformerLM(**{k:cfg[k] for k in ('vocab_size','context_length','d_model','num_layers',
                                              'num_heads','d_ff','rope_theta','variant')})
    model.load_state_dict(torch.load(checkpoint,weights_only=True,map_location='cpu')['model'])
    model.eval()
    torch.manual_seed(42)
    ids=generate_ids(model,prompt['ids'],256,256,0.8,0.9)
    text=prompt['prompt']+b''.join(vocab[i] for i in ids).decode(errors='replace')
    info=dict(prompt=prompt['prompt'],seed=42,temperature=0.8,top_p=0.9,generated=len(ids),ids=ids)
    target.with_suffix('.json').write_text(json.dumps(info))
    with target.open('x',encoding='utf-8') as f:
        f.write(text)


if __name__=='__main__':
    sample(Path(sys.argv[1]),Path(sys.argv[2]))
