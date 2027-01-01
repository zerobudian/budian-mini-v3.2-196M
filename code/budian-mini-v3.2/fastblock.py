import torch,triton,triton.language as tl
from model import Block,Flash,Gate,F
@triton.jit
def rope(X,C,S,Y,T:tl.constexpr,BW:tl.constexpr):
 i=tl.program_id(0)
 a=tl.arange(0,1024)
 j=i*1152
 mask=a<960
 u=tl.load(X+j+a,mask,0)
 v=tl.load(X+j+(a^32),mask,0)
 idx=(i%T)*32+a%32
 c=tl.load(C+idx)
 s=tl.load(S+idx)
 z=tl.where(a%64<32,-v,v)*s
 if BW:z=-z
 tl.store(Y+j+a,u*c+z,mask)
 b=tl.arange(0,256)
 tl.store(Y+j+960+b,tl.load(X+j+960+b,b<192,0),b<192)
class Rotary(torch.autograd.Function):
 @staticmethod
 def forward(ctx,x,c,s):
    ctx.save_for_backward(c,s)
    y=torch.empty_like(x)
    rope[(x.numel()//1152,)](x,c,s,y,c.size(0),False)
    return y
 @staticmethod
 def backward(ctx,d):
    c,s=ctx.saved_tensors
    y=torch.empty_like(d,memory_format=torch.contiguous_format)
    rope[(d.numel()//1152,)](d.contiguous(),c,s,y,c.size(0),True)
    return y,None,None

@triton.jit
def rms(X,W,Y,G,DW,BW:tl.constexpr):
 i=tl.program_id(0)
 a=tl.arange(0,1024)
 m=a<768
 j=i*768+a
 x=tl.load(X+j,m,0).to(tl.float32)
 w=tl.load(W+a,m,0)
 r=tl.rsqrt(tl.sum(x*x,0)/768+1e-6)
 u=x*r
 if BW:
    g=tl.load(G+j,m,0).to(tl.float32)
    z=g*w
    tl.store(Y+j,(z-u*(tl.sum(z*u,0)/768))*r,m)
    tl.store(DW+j,u*g,m)
 else:tl.store(Y+j,u*w,m)
class RMS(torch.autograd.Function):
 @staticmethod
 def forward(ctx,x,w):
    ctx.save_for_backward(x,w)
    out=torch.empty_like(x)
    rms[(x.numel()//768,)](x,w,out,None,None,False)
    return out
 @staticmethod
 def backward(ctx,d):
    x,w=ctx.saved_tensors
    dx=torch.empty_like(x)
    dw=torch.empty((x.numel()//768,768),device=x.device)
    rms[(dw.size(0),)](x,w,dx,d.contiguous(),dw,True)
    return dx,dw.sum(0)
def fast(self,x,c,s):
 b,t,_=x.shape
 z=Rotary.apply(self.qkv(RMS.apply(x,self.n.weight)),c,s)
 q,k,v=z.view(b,t,18,64).split([12,3,3],2)
 y=Flash.apply(q,k,v,self.w)
 x=x+self.drop(self.o(F.silu(y.flatten(2))))
 return x+self.drop(self.down(Gate.apply(self.up(RMS.apply(x,self.m.weight)))))
if __name__=='__main__':
 torch.manual_seed(196)
 torch.cuda.set_per_process_memory_fraction(.085)
 m=Block(1).cuda()
 x=torch.randn(8,2048,768,device='cuda',dtype=torch.bfloat16,requires_grad=True)
 a=torch.randn(2048,1,32,device='cuda')
 c,s=a.cos().bfloat16(),a.sin().bfloat16()
 g=torch.randn_like(x)
 def run(f):
    m.zero_grad(set_to_none=True)
    x.grad=None
    with torch.autocast('cuda',torch.bfloat16):y=f(m,x,c,s)
    y.backward(g)
    return y.detach()
 def values(f):
    return [run(f),x.grad]+[p.grad for p in m.parameters()]
 ref=values(Block.forward)
 for u,v in zip(ref,values(fast)):
    diff=((u.float()-v.float()).norm()/u.float().norm()).item()
    print('relative',diff)
    assert diff<.03
 del ref
 for f in [Block.forward,fast,fast,Block.forward]:
    for _ in range(3):run(f)
    ev=[torch.cuda.Event(enable_timing=True) for _ in range(31)]
    ev[0].record()
    for e in ev[1:]:run(f);e.record()
    torch.cuda.synchronize()
    print(f.__name__,sorted(l.elapsed_time(r) for l,r in zip(ev,ev[1:]))[15],torch.cuda.max_memory_allocated()/1e9)
