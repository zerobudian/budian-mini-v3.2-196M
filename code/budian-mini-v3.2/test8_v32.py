import torch
torch.cuda.set_per_process_memory_fraction(.10)
def cast(x):
 scale=x.abs().amax().float().clamp_min(1e-12)/448.
 return (x/scale).to(torch.float8_e4m3fn),scale
def mm(a,b):
 x,s=cast(a)
 y,t=cast(b)
 return torch._scaled_mm(x,y.T,scale_a=s,scale_b=t,out_dtype=torch.bfloat16)
def bf(a,b):return a@b.T
for d in [4096,1152]:
 x=torch.randn(16384,768,device='cuda',dtype=torch.bfloat16)
 w=torch.randn(d,768,device='cuda',dtype=torch.bfloat16)
 for f in [bf,mm]:
    y=f(x,w)
    print(d,f.__name__,torch.isfinite(y).all().item())
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):f(x,w)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):y=f(x,w)
        for name,call in [('eager',lambda:f(x,w)),('graph',graph.replay)]:
            e=[torch.cuda.Event(enable_timing=True) for _ in range(81)]
            e[0].record()
            for ev in e[1:]:call();ev.record()
            stream.synchronize()
            print(name,sorted(a.elapsed_time(b) for a,b in zip(e,e[1:]))[40])
