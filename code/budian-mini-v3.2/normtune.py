from tune import bench,torch,triton,tl
from fastblock import rms
@triton.jit
def normgrad(X,W,G,Y,DW,R:tl.constexpr):
 i=tl.program_id(0)
 a=tl.arange(0,1024)
 w=tl.load(W+a,a<768,0)
 dw=tl.full([1024],0,tl.float32)
 for row in tl.static_range(R):
    p=(i*R+row)*768+a
    x=tl.load(X+p,a<768,0).to(tl.float32)
    g=tl.load(G+p,a<768,0).to(tl.float32)
    r=tl.rsqrt(tl.sum(x*x,0)/768+1e-6)
    u=x*r
    z=g*w
    tl.store(Y+p,(z-u*(tl.sum(z*u,0)/768))*r,a<768)
    dw+=u*g
 tl.store(DW+i*768+a,dw,a<768)
if __name__=='__main__':
 n=16384
 x=torch.randn(n,768,device='cuda',dtype=torch.bfloat16)
 g=torch.randn_like(x)
 w=torch.rand(768,device='cuda')
 y=torch.empty_like(x)
 dw=torch.empty_like(x,dtype=torch.float32)
 def base():
    rms[(n,)](x,w,y,g,dw,True)
    return dw.sum(0)
 ref=base()
 dx=y.clone()
 print('base',bench(base))
 for r in (2,4,8):
    for nw in (1,2,4):
        def f():
            normgrad[(n//r,)](x,w,g,y,dw,r,num_warps=nw)
            return dw[:n//r].sum(0)
        print(r,nw,bench(f),(f()-ref).abs().max().item(),(dx-y).abs().max().item())
 print('base',bench(base))
