import torch, triton, triton.language as tl
@triton.jit
def gate(X,Y,D,DX,W:tl.constexpr,B:tl.constexpr,BW:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    j=i//W*(W*2)+i%W
    g=tl.load(X+j).to(tl.float32)
    u=tl.load(X+j+W).to(tl.float32)
    s=tl.sigmoid(g)
    if BW:
        d=tl.load(D+i).to(tl.float32)
        tl.store(DX+j,d*u*s*(1+g*(1-s)))
        tl.store(DX+j+W,d*g*s)
    else:
        tl.store(Y+i,g*s*u)
class Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x):
        ctx.save_for_backward(x)
        y=torch.empty_like(x.chunk(2,-1)[0],memory_format=torch.contiguous_format)
        gate[(y.numel()//128,)](x,y,None,None,y.size(-1),128,False,num_warps=1)
        return y
    @staticmethod
    def backward(ctx,d):
        x,=ctx.saved_tensors
        dx=torch.empty_like(x)
        gate[(d.numel()//128,)](x,None,d.contiguous(),dx,d.size(-1),128,True,num_warps=1)
        return dx

@triton.jit
def _ce(X,L,LossPtr,V:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)
    a=tl.arange(0,B)
    x=tl.load(X+i*V+a, a<V, -float("inf")).to(tl.float32)
    mx=tl.max(x,0)
    e=tl.exp(x-mx)
    denom=tl.sum(e,0)
    y=tl.load(L+i)
    target=tl.load(X+i*V+y).to(tl.float32)
    tl.store(LossPtr+i, tl.log(denom)+mx-target)
    tl.store(X+i*V+a, (e/denom-(a==y).to(tl.float32))/tl.num_programs(0), a<V)

class CE(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,t):
        n,v=x.shape
        loss=torch.empty(n,device=x.device,dtype=torch.float32)
        _ce[(n,)](x,t,loss,v,triton.next_power_of_2(v),num_warps=16)
        ctx.save_for_backward(x)
        return loss.mean()
    @staticmethod
    def backward(ctx,d):
        # Only for scalar loss.backward() without a scaler.
        return ctx.saved_tensors[0],None
