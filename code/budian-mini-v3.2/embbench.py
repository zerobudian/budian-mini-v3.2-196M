from tune import bench
import torch,triton,triton.language as tl
from data import stream
@triton.jit
def scatter(I,D,W):
 j=tl.program_id(0)
 i=tl.load(I+j)
 a=tl.arange(0,1024)
 mask=a<768
 d=tl.load(D+j*768+a,mask,0)
 tl.atomic_add(W+i*768+a,d.to(tl.float32),mask=mask,sem='relaxed')
class Tied(torch.autograd.Function):
 @staticmethod
 def forward(ctx,ids,w):
    ctx.save_for_backward(ids)
    return torch.nn.functional.embedding(ids,w).bfloat16(),w.bfloat16()
 @staticmethod
 def backward(ctx,d,dw):
    ids,=ctx.saved_tensors
    out=dw.float().contiguous()
    scatter[(ids.numel(),)](ids,d.contiguous(),out)
    return None,out
if __name__=='__main__':
 torch.cuda.set_per_process_memory_fraction(.13)
 n,get=stream(('text','code'))
 for offset in [204800,3000000000]:
    ids=get(offset,16384,8)[0]
    w=torch.randn(40960,768,device='cuda',requires_grad=True)
    g=torch.randn(8,2048,768,device='cuda',dtype=torch.bfloat16)
    gw=torch.randn_like(w,dtype=torch.bfloat16)
    def old():return torch.nn.functional.embedding(ids,w).bfloat16(),w.bfloat16()
    for f in [old,lambda:Tied.apply(ids,w),old]:
        def run():
            return torch.autograd.grad(f(),w,(g,gw))[0]
        val=run()
        if f==old:ref=val
        print(f.__name__,bench(run),((val-ref).norm()/ref.norm()).item())
