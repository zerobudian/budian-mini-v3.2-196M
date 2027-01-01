from optfused import custom
import torch
from tune import bench
def normalized(opt,p):
 g=[par.grad for par in p if par.grad is not None]
 total=torch.linalg.vector_norm(torch.stack(torch._foreach_norm(g,2.)))
 opt.grad_scale=torch.clamp_min(total+1e-6,1.)
 opt.found_inf=(~torch.isfinite(total)).float()
 try:opt.step()
 finally:
    del opt.grad_scale,opt.found_inf
 if not torch.isfinite(total.item() if False else total).item():raise FloatingPointError()
 return total
if __name__=='__main__':
 torch.cuda.set_per_process_memory_fraction(.18)
 def new(p):return torch.optim.AdamW(p,lr=.00035,betas=(.9,.95),weight_decay=.1,fused=True)
 a=[torch.nn.Parameter(torch.randn(n,device='cuda')) for n in [768,4096*768,768*768,1152*768]]
 b=[torch.nn.Parameter(x.detach().clone()) for x in a]
 oa,ob=new(a),new(b)
 for i in range(50):
    for j,(x,y) in enumerate(zip(a,b)):
        x.grad=None if j==i%5 else torch.randn_like(x)*(.0001 if i%2 else .005)
        y.grad=None if x.grad is None else x.grad.clone()
    norm=torch.nn.utils.clip_grad_norm_(a,1.,error_if_nonfinite=True)
    oa.step()
    assert custom(ob,b)==norm
 for x,y in zip(a,b):
    print('relative error',((x-y).norm()/x.norm()).item())
    assert (x-y).norm()/x.norm()<1e-6
 del oa,ob,a,b
 p=[torch.nn.Parameter(torch.randn(n,device='cuda')) for n in [768,1152*768,768*768,768,4096*768,2048*768]*21+[40960*768]]
 opt=new(p)
 for q in p:q.grad=torch.randn_like(q)
 def standard():
    torch.nn.utils.clip_grad_norm_(p,1.,error_if_nonfinite=True)
    opt.step()
 def fused():normalized(opt,p)
 for fn in [standard,fused,lambda:custom(opt,p,1024,4),lambda:custom(opt,p),lambda:custom(opt,p,4096,8),fused,standard]:
    print(fn.__name__,bench(fn))
