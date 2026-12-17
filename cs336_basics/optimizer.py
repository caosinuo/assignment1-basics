import math
from collections.abc import Iterable
import torch


class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr:float=1e-3, betas:tuple[float, float]=(0.9, 0.999),
                 eps:float=1e-8, weight_decay:float=0.01):
        defaults = {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay}
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad
                state = self.state[p]
                if not state:                                      #首次更新时初始化这个参数的状态
                    state["t"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)

                state["t"] += 1                                    #第一次更新时t为1
                t = state["t"]
                m = state["m"]
                v = state["v"]

                adjusted_lr = lr * math.sqrt(1 - beta2**t) / (1 - beta1**t)
                p.mul_(1 - lr * weight_decay)                      #用当前学习率做权重衰减
                m.mul_(beta1).add_(grad, alpha=1 - beta1)          #更新梯度的一阶矩
                v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)  #更新梯度的二阶矩

                denominator = v.sqrt().add_(eps)                   #保留v供下一轮使用
                p.addcdiv_(m, denominator, value=-adjusted_lr)      #原地更新参数

        return loss


def get_lr_cosine_schedule(it:int, max_learning_rate:float, min_learning_rate:float,
                           warmup_iters:int, cosine_cycle_iters:int) -> float:
    if it < warmup_iters:                                           #预热阶段，学习率从0线性增加
        return max_learning_rate * it / warmup_iters
    if it >= cosine_cycle_iters:                                    #退火结束后保持最小学习率
        return min_learning_rate

    progress = (it - warmup_iters) / (cosine_cycle_iters - warmup_iters)
    ratio = (1 + math.cos(math.pi * progress)) / 2                  #按余弦曲线从1下降到0
    return min_learning_rate + (max_learning_rate - min_learning_rate) * ratio


@torch.no_grad()
def gradient_clipping(parameters:Iterable[torch.nn.Parameter], max_l2_norm:float) -> None:
    grads = [p.grad for p in parameters if p.grad is not None]      #只保留有梯度的参数，方便再次遍历
    if not grads:
        return

    norms = [torch.linalg.vector_norm(grad) for grad in grads]       #分别计算每个梯度张量的L2范数
    total_norm = torch.linalg.vector_norm(torch.stack(norms))        #计算所有梯度合在一起的L2范数
    scale = max_l2_norm / (total_norm + 1e-6)
    scale = torch.where(total_norm < max_l2_norm, 1.0, scale)        #未达到阈值时保持原值

    for grad in grads:
        grad.mul_(scale)                                            #所有梯度按相同比例原地缩放
