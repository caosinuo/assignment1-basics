import torch
from torch import nn
from einops import rearrange
from .linear import Linear
from .rope import RotaryPositionalEmbedding


def softmax(x:torch.Tensor, dim:int) -> torch.Tensor:
    max_value = torch.amax(x, dim=dim, keepdim=True)          #找到指定维度上的最大值
    shifted = x - max_value                                   #每个元素减去对应的最大值，防止后面计算指数时溢出
    exp_values = torch.exp(shifted)                           #对每个元素求e的指数
    total = exp_values.sum(dim=dim, keepdim=True)             #对指定维度上的指数值求和
    output = exp_values / total                               #每个指数值除以对应的总和，得到概率分布
    return output

def scaled_dot_product_attention(Q:torch.Tensor, K:torch.Tensor, V:torch.Tensor, mask:torch.Tensor | None = None) -> torch.Tensor:
    d_k = Q.shape[-1]                                           #获取每个Query向量的维度
    scores = Q @ K.transpose(-2, -1)                            #将K的最后两个维度转置后和Q做矩阵乘法，得到每个Query和Key的匹配分数
    scores = scores / (d_k ** 0.5)                              #除以维度的平方根，避免点积结果过大

    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))        #将mask中为False的位置替换成负无穷，经过softmax后对应的权重为0
        empty_rows = ~mask.any(dim=-1, keepdim=True)             #找到所有位置都被屏蔽的行
        scores = scores.masked_fill(empty_rows, 0.0)             #避免整行负无穷经过softmax后产生NaN

    weights = softmax(scores, dim=-1)                           #对每个Query对应的所有Key的分数做softmax，得到注意力权重
    if mask is not None:
        weights = weights.masked_fill(empty_rows, 0.0)           #整行都被屏蔽时，该行所有权重为0

    output = weights @ V                                        #根据注意力权重对所有Value向量进行加权求和
    return output

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model:int, num_heads:int, rope:RotaryPositionalEmbedding | None = None,
                 device=None, dtype=None):
        super().__init__()
        if num_heads <= 0 or d_model % num_heads != 0:
            raise ValueError("num_heads必须为正数，且d_model能被num_heads整除")
        self.num_heads = num_heads
        self.rope = rope
        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)        #生成Q的线性层
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)        #生成K的线性层
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)        #生成V的线性层
        self.output_proj = Linear(d_model, d_model, device=device, dtype=dtype)   #对所有头拼接后的结果做线性变换

    def forward(self, x:torch.Tensor, token_positions:torch.Tensor | None = None) -> torch.Tensor:
        seq_len = x.shape[-2]                                                    #获取每条序列的token数量
        Q = self.q_proj(x)                                                       #同一个输入分别经过三个线性层得到Q、K、V
        K = self.k_proj(x)
        V = self.v_proj(x)

        Q = rearrange(Q, "... seq (h d) -> ... h seq d", h=self.num_heads)        #将d_model拆成头的数量和每个头的维度
        K = rearrange(K, "... seq (h d) -> ... h seq d", h=self.num_heads)
        V = rearrange(V, "... seq (h d) -> ... h seq d", h=self.num_heads)

        if self.rope is not None:
            if token_positions is None:
                token_positions = torch.arange(seq_len, device=x.device)         #没有传入位置编号时，按照token的顺序生成
            Q = self.rope(Q, token_positions)                                    #对每个头的Q和K进行旋转位置编码
            K = self.rope(K, token_positions)

        mask = torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device).tril()   #生成下三角矩阵，防止当前token获取未来的信息
        heads = scaled_dot_product_attention(Q, K, V, mask)                      #并行计算所有头的注意力结果
        combined = rearrange(heads, "... h seq d -> ... seq (h d)")              #将所有头的输出重新拼接成d_model维
        output = self.output_proj(combined)                                      #对拼接后的特征做线性变换
        return output