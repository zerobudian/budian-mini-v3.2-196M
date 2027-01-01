from tunedlt import *
from torch.utils.checkpoint import checkpoint
from fastblock import Rotary,Flash,RMS,Gate,F
def ffn(self,x):
 return self.drop(self.down(Gate.apply(self.up(RMS.apply(x,self.m.weight)))))
def half(self,x,c,s):
 b,t,_=x.shape
 z=Rotary.apply(self.qkv(RMS.apply(x,self.n.weight)),c,s)
 q,k,v=z.view(b,t,18,64).split([12,3,3],2)
 y=Flash.apply(q,k,v,self.w)
 x=x+self.drop(self.o(F.silu(y.flatten(2))))
 return x+checkpoint(ffn,self,x,use_reentrant=False,preserve_rng_state=False)
def full(self,x,c,s):
 return checkpoint(self,x,c,s,use_reentrant=False,preserve_rng_state=False)
if __name__=='__main__':
 torch.cuda.set_per_process_memory_fraction(.19)
 activate()
 for i in (4,1):
    m=Block(i).cuda()
    x=torch.randn(1,32768,768,device='cuda',dtype=torch.bfloat16,requires_grad=True)
    g=torch.randn_like(x)
    a=torch.randn(32768,1,32,device='cuda')
    c,s=a.cos().bfloat16(),a.sin().bfloat16()
    def step(fn):
        x.grad=None
        m.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        before=torch.cuda.memory_allocated()
        with torch.autocast('cuda',torch.bfloat16):y=fn(m,x,c,s)
        saved=torch.cuda.memory_allocated()-before
        y.backward(g)
        return saved//1048576,(torch.cuda.max_memory_allocated()-before)//1048576
    for fn in [full,half,Block.forward]:
        step(fn)
        ev=[torch.cuda.Event(enable_timing=True) for _ in range(8)]
        ev[0].record()
        for e in ev[1:]:stats=step(fn);e.record()
        ev[-1].synchronize()
        print(i,fn.__name__,stats,sorted(a.elapsed_time(b) for a,b in zip(ev,ev[1:]))[3])
