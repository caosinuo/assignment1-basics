import torch

def cross_entropy(inputs:torch.Tensor, targets:torch.Tensor) -> torch.Tensor:
    max_value = torch.amax(inputs, dim=-1, keepdim=True)             #找到每个位置预测的所有logits中的最大值
    shifted = inputs - max_value                                     #减去最大值，防止后面计算指数时溢出
    exp_sum = torch.exp(shifted).sum(dim=-1)                          #对每个位置的所有logits求指数并相加
    log_sum = torch.log(exp_sum)                                     #对指数和取自然对数

    target_ids = targets.long().unsqueeze(-1)                         #增加一个维度，准备根据正确token的ID查找对应的logit
    target_logits = shifted.gather(dim=-1, index=target_ids).squeeze(-1)  #取出每个位置正确答案对应的logit
    losses = log_sum - target_logits                                 #计算每个位置的交叉熵损失
    return losses.mean()                                             #返回所有位置的平均损失