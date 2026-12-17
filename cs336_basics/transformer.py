import torch
from torch import nn
from .attention import MultiHeadSelfAttention
from .feedforward import SwiGLU, SiLUFFN
from .rmsnorm import RMSNorm
from .rope import RotaryPositionalEmbedding
from .embedding import Embedding
from .linear import Linear


class TransformerBlock(nn.Module):
    def __init__(self, d_model:int, num_heads:int, d_ff:int, rope:RotaryPositionalEmbedding,
                 device=None, dtype=None, variant="base"):
        super().__init__()
        self.post_norm = variant == "post_norm"
        self.ln1 = nn.Sequential() if variant == "no_norm" else RMSNorm(d_model, device=device, dtype=dtype)
        self.attn = MultiHeadSelfAttention(d_model, num_heads, rope=rope, device=device, dtype=dtype)   #多头自注意力层
        self.ln2 = nn.Sequential() if variant == "no_norm" else RMSNorm(d_model, device=device, dtype=dtype)
        ffn = SiLUFFN if variant == "silu" else SwiGLU
        self.ffn = ffn(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x:torch.Tensor, token_positions:torch.Tensor | None = None) -> torch.Tensor:
        if self.post_norm:
            y = self.ln1(x + self.attn(x, token_positions))
            return self.ln2(y + self.ffn(y))
        normalized_x = self.ln1(x)                                           #对输入的特征向量做归一化
        attention_output = self.attn(normalized_x, token_positions)          #通过多头注意力提取上下文信息
        y = x + attention_output                                             #第一次残差连接，将attention的结果加回原始输入

        normalized_y = self.ln2(y)                                           #对第一次残差连接后的结果做归一化
        ffn_output = self.ffn(normalized_y)                                  #通过前馈网络对每个token的特征进行非线性变换
        output = y + ffn_output                                              #第二次残差连接
        return output

class TransformerLM(nn.Module):
    def __init__(self, vocab_size:int, context_length:int, d_model:int, num_layers:int,
                 num_heads:int, d_ff:int, rope_theta:float, device=None, dtype=None, variant="base"):
        super().__init__()
        if variant not in ("base", "no_norm", "post_norm", "nope", "silu", "tied"):
            raise ValueError("未知的实验配置")
        if num_heads <= 0 or d_model % num_heads != 0:
            raise ValueError("num_heads必须为正数，且d_model能被num_heads整除")
        self.context_length = context_length
        self.token_embeddings = Embedding(vocab_size, d_model, device=device, dtype=dtype)    #创建词嵌入层，将token ID转换成特征向量
        d_k = d_model // num_heads                                                            #计算每个注意力头的维度
        rope = None if variant == "nope" else RotaryPositionalEmbedding(rope_theta, d_k, context_length, device=device)

        self.layers = nn.ModuleList()                                                         #用于存放所有TransformerBlock
        for _ in range(num_layers):
            block = TransformerBlock(d_model, num_heads, d_ff, rope, device=device, dtype=dtype, variant=variant)
            self.layers.append(block)                                                         #每次创建一个新的Block加入layers

        self.ln_final = nn.Sequential() if variant in ("no_norm", "post_norm") else RMSNorm(d_model, device=device, dtype=dtype)
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)                  #将特征向量映射到词表大小，得到每个token的预测分数
        if variant == "tied":
            self.lm_head.weight = self.token_embeddings.weight
            nn.init.trunc_normal_(self.lm_head.weight, std=0.02, a=-0.06, b=0.06)

    def forward(self, token_ids:torch.Tensor) -> torch.Tensor:
        seq_len = token_ids.shape[-1]                                         #获取输入的实际序列长度
        if seq_len > self.context_length:
            raise ValueError("输入序列长度超过了context_length")
        token_positions = torch.arange(seq_len, device=token_ids.device)       #根据实际序列长度生成位置编号
        x = self.token_embeddings(token_ids)                                  #将输入的token ID转换成特征向量
        for block in self.layers:
            x = block(x, token_positions)                                     #依次经过每一个Block，上一层的输出作为下一层的输入
        x = self.ln_final(x)                                                  #最后一次归一化
        logits = self.lm_head(x)                                              #得到每个位置对下一个token的预测分数
        return logits
