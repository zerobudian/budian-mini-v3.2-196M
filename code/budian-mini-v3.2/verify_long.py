import time,torch,model
from join import setup,select
from torch.utils.checkpoint import checkpoint
setup(False)
from train_async import restore,m,opt,stream
state=restore()
assert state['stage']=='pt'
n,get=stream(('code','text'))
data=get(16384,32768,1)
def measure(fn):
 model.checkpoint=fn
 opt.zero_grad(set_to_none=True)
 torch.cuda.synchronize()
 torch.cuda.reset_peak_memory_stats()
 start=time.monotonic()
 with torch.autocast('cuda',torch.bfloat16):
    loss=m(*data,loops=2,recompute=True)
 loss.backward()
 torch.cuda.synchronize()
 elapsed=time.monotonic()-start
 print(fn.__name__,loss.item(),elapsed,torch.cuda.max_memory_allocated()/2**30,flush=True)
 assert torch.cuda.max_memory_allocated()<28*2**30
 return elapsed,loss.item()
measure(checkpoint)
t0,l0=measure(checkpoint)
ref=[p.grad.cpu() for p in m.parameters() if p.grad is not None]
measure(select)
t1,l1=measure(select)
grads=[p.grad for p in m.parameters() if p.grad is not None]
assert len(grads)==len(ref)
ds=[]
ns=[]
for x,y in zip(ref,grads):
 ds.append((x.cuda()-y).square().sum())
 ns.append(y.square().sum())
diff=(torch.stack(ds).sum()/torch.stack(ns).sum()).sqrt().item()
print('grad diff',diff,flush=True)
assert abs(l0-l1)<.0001 and diff<.005 and t1<t0*.97
print('PASS')
