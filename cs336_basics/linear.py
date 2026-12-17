import torch
from torch import nn

class Linear(nn.Module):
    def __init__(self, in_feature:int, out_feature:int, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_feature, in_feature, device=device, dtype=dtype))            #给权重矩阵分配了空间
        std = (2 / (in_feature + out_feature)) ** 0.5                                                           #算标准差
        nn.init.trunc_normal_(self.weight, mean=0.0, std=std, a=-3*std, b=3*std)                                #以0为中心的正态分布里随机取数，ab为范围
    def forward(self, x:torch.Tensor) -> torch.Tensor:
        return x @ self.weight.T