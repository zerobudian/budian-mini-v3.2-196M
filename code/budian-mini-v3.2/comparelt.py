from tunedlt import *
from tune import bench
torch.cuda.set_per_process_memory_fraction(.19)
torch.manual_seed(196)
activate()
for b,t,i in [(8,2048,1),(8,2048,4),(2,8192,1)]:
 x=torch.randn(b,t,768,device='cuda',dtype=torch.bfloat16,requires_grad=True)
 g=torch.randn_like(x)
 a=torch.randn(t,1,32,device='cuda')
 c,s=a.cos().bfloat16(),a.sin().bfloat16()
 m=Block(i).cuda()
 Block.__init__=init
 alt=Block(i).cuda()
 Block.__init__=orig
 alt.load_state_dict(m.state_dict())
 def step(net):
    x.grad=None
    net.zero_grad(set_to_none=True)
    with torch.autocast('cuda',torch.bfloat16):y=net(x,c,s)
    y.backward(g)
    return [y.detach(),x.grad]+[p.grad for p in net.parameters()]
 ref=step(m)
 res=step(alt)
 print('diff',[(q-r).abs().max().item() for q,r in zip(ref,res)])
 for net in [m,alt,alt,m]:
    print(t,i,'old' if net is m else 'new',bench(lambda:step(net)))
