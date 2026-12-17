import sys
import torch
from .train import TransformerLM, AdamW, cross_entropy, gradient_clipping


def main():
    batch=int(sys.argv[1])
    torch.set_float32_matmul_precision("high")
    model=TransformerLM(10000,256,512,4,16,1344,10000).cuda()
    opt=AdamW(model.parameters())
    try:
        for _ in range(3):
            ids=torch.randint(10000,(batch,257),device="cuda")
            opt.zero_grad(set_to_none=True)
            loss=cross_entropy(model(ids[:,:-1]),ids[:,1:])
            loss.backward()
            gradient_clipping(model.parameters(),1.0)
            opt.step()
            torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError:
        print(batch,"OOM")
        return 43
    print(batch,"OK",round(torch.cuda.max_memory_allocated()/2**20,1),"MiB")
    return 0


if __name__=="__main__":
    sys.exit(main())
