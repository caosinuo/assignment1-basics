import numpy as np
import torch


def get_batch(dataset:np.ndarray, batch_size:int, context_length:int, device:str) -> tuple[torch.Tensor, torch.Tensor]:
    num_starts = len(dataset) - context_length                       #每条输入序列后还要留一个token作为最后的预测目标
    if num_starts <= 0:
        raise ValueError("语料长度必须大于context_length")

    starts = torch.randint(num_starts, (batch_size,), device="cpu").tolist()
    sequences = [dataset[i:i + context_length + 1] for i in starts]   #只读取当前batch用到的片段
    batch = np.stack(sequences).astype(np.int64, copy=False)         #将本批次的token ID转为long类型
    tokens = torch.from_numpy(batch).to(device)

    inputs = tokens[:, :-1]                                         #前context_length个token作为输入
    targets = tokens[:, 1:]                                         #往后错开一个位置作为预测目标
    return inputs, targets
