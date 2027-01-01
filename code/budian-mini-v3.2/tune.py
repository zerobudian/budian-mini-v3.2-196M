import torch,triton,triton.language as tl
from kernels import _ce,gate
@triton.jit
def splitce(X,L,Out):
 i=tl.program_id(0)
 a=tl.arange(0,8192)
 y=tl.load(L+i)
 target=tl.load(X+i*40960+y).to(tl.float32)
 ptr=X+i*40960+a
 z0=tl.load(ptr).to(tl.float32)
 z1=tl.load(ptr+8192).to(tl.float32)
 z2=tl.load(ptr+16384).to(tl.float32)
 z3=tl.load(ptr+24576).to(tl.float32)
 z4=tl.load(ptr+32768).to(tl.float32)
 m=tl.max(tl.maximum(z4,tl.maximum(tl.maximum(z0,z1),tl.maximum(z2,z3))),0)
 e0=tl.exp(z0-m)
 e1=tl.exp(z1-m)
 e2=tl.exp(z2-m)
 e3=tl.exp(z3-m)
 e4=tl.exp(z4-m)
 den=tl.sum((e0+e1)+(e2+e3)+e4,0)
 tl.store(Out+i,tl.log(den)+m-target)
 for j in tl.static_range(5):
    v=(e0,e1,e2,e3,e4)
    tl.store(ptr+j*8192,(v[j]/den-(y==a+j*8192).to(tl.float32))/tl.num_programs(0))
def bench(fn):
 for _ in range(3):fn()
 ev=[torch.cuda.Event(enable_timing=True) for _ in range(28)]
 ev[0].record()
 for e in ev[1:]:fn();e.record()
 torch.cuda.synchronize()
 return round(sorted(a.elapsed_time(b) for a,b in zip(ev,ev[1:]))[13],4)
if __name__=='__main__':
 torch.cuda.set_per_process_memory_fraction(.16)
 n=4096
 x=torch.randn(n,40960,device='cuda',dtype=torch.bfloat16)
 y=torch.randint(40960,(n,),device='cuda')
 l=torch.empty(n,device='cuda')
 z=x.clone()
 def base():_ce[(n,)](z,y,l,40960,65536,num_warps=16)
 base()
 ref=z.clone()
 r=l.clone()
 print('base',bench(base))
 for nw in [16,8,32]:
    def f():splitce[(n,)](z,y,l,num_warps=nw)
    z.copy_(x);f()
    print('ce',nw,bench(f) if False else (l-r).abs().max().item(),(z-ref).abs().max().item(),bench(f))
 print('base',bench(base))
 del z,x,ref
 x=torch.randn(16384,4096,device='cuda',dtype=torch.bfloat16)
 d=torch.randn(16384,2048,device='cuda',dtype=torch.bfloat16)
 dx=torch.empty_like(x)
 for bw in (True,False):
    for b,w in [(128,1),(256,1),(512,2),(1024,4),(2048,4),(128,1)]:
        print('gate',bw,b,w,bench(lambda:gate[(d.numel()//b,)](x,d,d,dx,2048,b,bw,num_warps=w)))
