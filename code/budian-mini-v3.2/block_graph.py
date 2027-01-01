from join import setup,torch
from model import Block
from tune import bench
setup(False)
torch.cuda.set_per_process_memory_fraction(.15)
torch.set_num_threads(2)
for t,b,i in [(2048,8,1),(2048,8,4),(8192,2,4)]:
 m=Block(i).cuda()
 x=torch.randn(b,t,768,device='cuda',dtype=torch.bfloat16,requires_grad=True)
 c=torch.randn(t,1,32,device='cuda')
 c,s=c.cos().bfloat16(),c.sin().bfloat16()
 dy=torch.randn_like(x)
 def run():
    m.zero_grad(set_to_none=True)
    x.grad=None
    with torch.autocast('cuda',torch.bfloat16,cache_enabled=False):out=m(x,c,s)
    out.backward(dy)
 st=torch.cuda.Stream()
 st.wait_stream(torch.cuda.current_stream())
 with torch.cuda.stream(st):
    for _ in range(4):run()
    base=x.grad.clone()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=st):run()
    dx=x.grad
    graph.replay()
    print('relative error',((dx-base).float().norm()/base.float().norm()).item())
    for f in [run,graph.replay,graph.replay,run]:
        print(t,i,f.__name__,bench(f))
 del m,x,graph,dx,base,c,s,dy
 torch.cuda.empty_cache()
