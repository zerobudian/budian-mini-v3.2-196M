from tunedlt import *
from fastblock import Flash,Rotary,F,Gate,RMS,triton,tl
from longprofile import half
@triton.jit
def combine(A,B,W,Y,Z):
 i=tl.program_id(0)
 a=tl.arange(0,1024)
 m=a<768
 idx=i*768+a
 v=tl.load(A+idx,m,0)+tl.load(B+idx,m,0)
 tl.store(Y+idx,v,m)
 x=v.to(tl.float32)
 r=tl.rsqrt(tl.sum(x*x,0)/768+1e-6)
 w=tl.load(W+a,m,0)
 tl.store(Z+idx,x*r*w,m)
@triton.jit
def grad(A,W,D,G,DX,DW):
 i=tl.program_id(0)
 a=tl.arange(0,1024)
 m=a<768
 w=tl.load(W+a,m,0)
 dw=tl.full([1024],0,tl.float32)
 for j in tl.static_range(4):
    idx=(i*4+j)*768+a
    x=tl.load(A+idx,m,0).to(tl.float32)
    g=tl.load(G+idx,m,0).to(tl.float32)
    d=tl.load(D+idx,m,0)
    r=tl.rsqrt(tl.sum(x*x,0)/768+1e-6)
    u=x*r
    dw+=u*g
    z=g*w
    v=(z-u*(tl.sum(z*u,0)/768))*r
    tl.store(DX+idx,v.to(tl.bfloat16)+d,m)
 tl.store(DW+i*768+a,dw,m)
class AddNorm(torch.autograd.Function):
 @staticmethod
 def forward(ctx,x,y,w):
    a=torch.empty_like(x)
    b=torch.empty_like(x)
    combine[(x.numel()//768,)](x,y,w,a,b)
    ctx.save_for_backward(a,w)
    return a,b
 @staticmethod
 def backward(ctx,d,g):
    x,w=ctx.saved_tensors
    diff=torch.empty_like(x)
    dw=torch.empty((x.numel()//3072,768),device=x.device,dtype=torch.float32)
    grad[(dw.size(0),)](x,w,d.contiguous(),g.contiguous(),diff,dw)
    return diff,diff,dw.sum(0)
def joint(self,x,c,s):
 b,t,_=x.shape
 z=Rotary.apply(self.qkv(RMS.apply(x,self.n.weight)),c,s)
 q,k,v=z.view(b,t,18,64).split([12,3,3],2)
 y=Flash.apply(q,k,v,self.w)
 a=self.drop(self.o(F.silu(y.flatten(2))))
 x,u=AddNorm.apply(x,a,self.m.weight)
 return x+self.drop(self.down(Gate.apply(self.up(u))))
def select(layer,x,c,s,**kw):
 if x.size(1)==32768 and x.size(0)==1 and not layer.drop.p:
    if layer.w==-1 or layer.idx<14:return layer(x,c,s)
    return half(layer,x,c,s)
 from torch.utils.checkpoint import checkpoint
 return checkpoint(layer,x,c,s,**kw)
def setup(fuse):
 import model
 activate()
 def create(self,i):
    init(self,i)
    self.idx=i
 Block.__init__=create
 if fuse:Block.forward=joint
 model.checkpoint=select
if __name__=='__main__':
 from tune import bench
 torch.cuda.set_per_process_memory_fraction(.15)
 setup(False)
 x=torch.randn(8,2048,768,device='cuda',dtype=torch.bfloat16,requires_grad=True)
 g=torch.randn_like(x)
 a=torch.randn(2048,1,32,device='cuda')
 c,s=a.cos().bfloat16(),a.sin().bfloat16()
 m=Block(2).cuda()
 old=Block.forward
 def run(f):
    m.zero_grad(set_to_none=True)
    x.grad=None
    with torch.autocast('cuda',torch.bfloat16):y=f(m,x,c,s)
    y.backward(g)
    return [y.detach(),x.grad]+[p.grad for p in m.parameters()]
 ref=run(old)
 for u,v in zip(ref,run(joint)):
    print('diff',((u.float()-v.float()).norm()/u.float().norm()).item())
 for f in [old,joint,joint,old]:
    print(f.__name__,bench(lambda:run(f)))
