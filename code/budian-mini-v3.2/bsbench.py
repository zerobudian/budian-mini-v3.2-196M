from join import setup,torch
from model import Block
from tune import bench
setup(False)
torch.cuda.set_per_process_memory_fraction(.18)
torch.set_num_threads(2)
m=Block(1).cuda()
for b in (8,6,7,9,10,11,12,8):
 x=torch.randn(b,2048,768,device='cuda',dtype=torch.bfloat16,requires_grad=True)
 z=torch.randn(2048,1,32,device='cuda')
 c,s=z.cos().bfloat16(),z.sin().bfloat16()
 dy=torch.randn_like(x)
 def step():
    m.zero_grad(set_to_none=True)
    x.grad=None
    with torch.autocast('cuda',torch.bfloat16):o=m(x,c,s)
    o.backward(dy)
 t=bench(step)
 print(b,t,round(t/b,4))
