import torch
from torch import nn


class Embedding(nn.Module):                                                                         #将token ID查表找到对应的向量
    def __init__(self, vocab_size:int, d_model:int, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(vocab_size, d_model, device=device, dtype=dtype))
        nn.init.trunc_normal_(self.weight, mean=0.0, std=1.0, a=-3.0, b=3.0)

    def forward(self, token_ids:torch.Tensor) -> torch.Tensor:
        return self.weight[token_ids]