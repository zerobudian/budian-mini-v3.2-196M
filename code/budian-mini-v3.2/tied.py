import torch,triton,triton.language as tl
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
