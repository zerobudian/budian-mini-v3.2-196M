import torch
torch.cuda.set_per_process_memory_fraction(.10)
def cast(x):
 scale=x.abs().amax().float().clamp_min(1e-12)/448.
 return (x/scale).to(torch.float8_e4m3fn),scale
def mm(a,b):
 x,s=cast(a)
 y,t=cast(b)
 return torch._scaled_mm(x,y.T,scale_a=s,scale_b=t,out_dtype=torch.bfloat16)
def bf(a,b):return a@b.T
from fastblock import Block,fast
torch.manual_seed(196)
class Mixed(torch.autograd.Function):
 @staticmethod
 def forward(ctx,x,w):
    ctx.save_for_backward(x,w)
    return mm(x.flatten(0,1),w).view(*x.shape[:2],-1)
 @staticmethod
 def backward(ctx,g):
    x,w=ctx.saved_tensors
    dy=g.flatten(0,1)
    return mm(dy,w.T.contiguous()).view_as(x),dy.T@x.flatten(0,1)
def mixed(x):return Mixed.apply(x,m.up.weight.bfloat16())
m=Block(4).cuda()
x=torch.randn(8,2048,768,device='cuda',dtype=torch.bfloat16,requires_grad=True)
a=torch.randn(2048,1,32,device='cuda')
c,s=a.cos().bfloat16(),a.sin().bfloat16()
g=torch.randn_like(x)
def run():
 m.zero_grad(set_to_none=True)
 x.grad=None
 with torch.autocast('cuda',torch.bfloat16):y=fast(m,x,c,s)
 y.backward(g)
 return y.detach()
orig=m.up.forward
for f in [orig,mixed,mixed,orig]:
 m.up.forward=f
 for _ in range(4):y=run()
 if f==orig:ref=m.up.weight.grad
 else:print('gradient rel',((m.up.weight.grad-ref).norm()/ref.norm()).item())
 ev=[torch.cuda.Event(enable_timing=True) for _ in range(41)]
 ev[0].record()
 for e in ev[1:]:run();e.record()
 torch.cuda.synchronize()
 print(f.__name__,sorted(l.elapsed_time(r) for l,r in zip(ev,ev[1:]))[20])
