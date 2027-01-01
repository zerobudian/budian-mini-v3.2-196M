import torch
from optfused import custom
torch.cuda.set_per_process_memory_fraction(.13)
torch.set_num_threads(3)
state=torch.load('last.pt',map_location='cpu',weights_only=True)
weights=state['model']
base=state['opt']
for ix in [0,1,8,90,132]:
 if ix not in base['state']:continue
 old=base['state'][ix]
 x=torch.nn.Parameter(torch.randn_like(old['exp_avg'],device='cuda'))
 y=torch.nn.Parameter(x.detach().clone())
 opts=[]
 for p in (x,y):
    o=torch.optim.AdamW([p],lr=.00035,betas=(.9,.95),weight_decay=.1,fused=True)
    o.state[p]={k:v.cuda() for k,v in old.items()}
    opts.append(o)
 for j in range(20):
    x.grad=torch.randn_like(x)*(.003 if j%2 else .00002)
    y.grad=x.grad.clone()
    torch.nn.utils.clip_grad_norm_([x],1.,error_if_nonfinite=True)
    opts[0].step()
    custom(opts[1],[y])
 diff=((x-y).norm()/x.norm()).item()
 print(ix,diff)
 assert diff<1e-7
 orig=y.detach().clone()
 step=opts[1].state[y]['step'].item()
 y.grad.fill_(float('nan'))
 try:custom(opts[1],[y])
 except FloatingPointError:pass
 else:raise AssertionError
 assert torch.equal(orig,y) and step==opts[1].state[y]['step'].item()
print('PASS')
