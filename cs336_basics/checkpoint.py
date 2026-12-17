from os import PathLike
from typing import IO

import torch


def save_checkpoint(model:torch.nn.Module, optimizer:torch.optim.Optimizer,
                    iteration:int, out:str | PathLike | IO[bytes]) -> None:
    checkpoint = {
        "model": model.state_dict(),                                #模型权重和持久化的buffer
        "optimizer": optimizer.state_dict(),                        #优化器的参数组和每个参数的更新状态
        "iteration": iteration,                                     #已经完成的训练步数
        "cpu_rng_state": torch.get_rng_state(),                     #记录get_batch抽取下一批数据时用的随机状态
    }
    torch.save(checkpoint, out)


def load_checkpoint(src:str | PathLike | IO[bytes], model:torch.nn.Module,
                    optimizer:torch.optim.Optimizer) -> int:
    checkpoint = torch.load(src, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    torch.set_rng_state(checkpoint["cpu_rng_state"])                 #在模型初始化后恢复采样时的随机状态
    return checkpoint["iteration"]
