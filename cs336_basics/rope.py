import torch
from torch import nn


class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        if d_k % 2 != 0:
            raise ValueError("RoPE 要求 d_k 为偶数")
        positions = torch.arange(max_seq_len, dtype=torch.float32, device=device)           #生成 token 的位置编号
        pair_dims = torch.arange(0, d_k, 2, dtype=torch.float32, device=device)             #生成每对特征的起始维度编号
        frequencies = 1.0 / (theta ** (pair_dims / d_k))                                    #计算每组特征的旋转频率
        angles = torch.outer(positions, frequencies)                                        #计算每个位置、每组特征对应的旋转角度
        self.register_buffer("cos", angles.cos(), persistent=False)                         #提前计算并保存 cos 和 sin 表
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        while token_positions.ndim < x.ndim - 1:                                        #补充维度，使位置编号能够适配多头注意力
            token_positions = token_positions.unsqueeze(-2)
        cos = self.cos[token_positions]                                                 #根据 token 的位置查表
        sin = self.sin[token_positions]
        even = x[..., 0::2]                                                             #偶数下标和奇数下标的特征分别取出
        odd = x[..., 1::2]
        rotated_even = even * cos - odd * sin                                           #将偶数下标和奇数下标的特征分别取出
        rotated_odd = even * sin + odd * cos
        pairs = torch.stack((rotated_even, rotated_odd), dim=-1)                        #将旋转后的特征按照原来的顺序重新组合
        return pairs.flatten(-2).to(x.dtype)