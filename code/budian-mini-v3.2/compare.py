from sprint import *
from tune import bench
torch.cuda.set_per_process_memory_fraction(.11)
torch.manual_seed(196)
x=torch.randn(8,2048,768,device='cuda',dtype=torch.bfloat16,requires_grad=True)
g=torch.randn_like(x)
a=torch.randn(2048,1,32,device='cuda')
c,s=a.cos().bfloat16(),a.sin().bfloat16()
m=Block(1).cuda()
def step():
 x.grad=None
 m.zero_grad(set_to_none=True)
 with torch.autocast('cuda',torch.bfloat16):y=fast(m,x,c,s)
 y.backward(g)
 return y.detach()
def state():return [step(),x.grad]+[p.grad for p in m.parameters()]
ref=state()
print('old',bench(step))
activate()
for a,b in zip(ref,state()):
 diff=((a.float()-b.float()).norm()/a.float().norm()).item()
 print(diff)
 assert diff<.001
print('new',bench(step))
for n in (13,2048):
 logits=torch.randn(n,40960,device='cuda',dtype=torch.bfloat16,requires_grad=True)
 targets=torch.randint(40960,(n,),device='cuda')
 val=CE.apply(logits.clone(),targets)
 val.backward()
 assert torch.isfinite(logits.grad).all()
 assert (val-torch.nn.functional.cross_entropy(logits.float(),targets)).abs()<1e-4
print('PASS')
