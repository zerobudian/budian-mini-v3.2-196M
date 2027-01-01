import time,torch,numpy as np,random
from data import stream
from tune import bench
torch.set_num_threads(3)
torch.cuda.set_per_process_memory_fraction(.17)
n,get=stream(('text','code'))
ts=[]
for i in range(2000):
 t=time.perf_counter()
 get(random.randrange((n-1)//16384)*16384,16384,8)
 ts.append(1000*(time.perf_counter()-t))
print('loader ms',np.mean(ts),np.percentile(ts,[50,95,99,100]))
p=[]
for i in range(21):
 for v in [768,1152*768,768*768,768,4096*768,2048*768]:
    p.append(torch.nn.Parameter(torch.randn(v,device='cuda')))
p.append(torch.nn.Parameter(torch.randn(40960*768,device='cuda')))
opt=torch.optim.AdamW(p,lr=.0003,betas=(.9,.95),weight_decay=.1,fused=True)
for x in p:x.grad=torch.randn_like(x)
opt.step()
def clip():torch.nn.utils.clip_grad_norm_(p,1.,error_if_nonfinite=True)
def norm():
 ns=torch._foreach_norm([x.grad for x in p],2.)
 return torch.linalg.vector_norm(torch.stack(ns))
def step():opt.step()
def scale():torch._foreach_mul_([x.grad for x in p],scalar)
scalar=torch.tensor(.999,device='cuda')
for f in (norm,scale,clip,step):
 print(f.__name__,bench(f))
