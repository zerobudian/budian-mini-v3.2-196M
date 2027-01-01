import torch
from tune import bench
from model import Flash
from torch.nn.attention import sdpa_kernel,SDPBackend
torch.cuda.set_per_process_memory_fraction(.12)
def rand(*size):return torch.randn(*size,device='cuda',dtype=torch.bfloat16)
for d,h in [(768,4096),(2048,768),(768,1152),(768,768)]:
 x,g,w=rand(16384,d),rand(16384,h),rand(h,d)
 print('gemm',d,h,bench(lambda:x@w.T),bench(lambda:g@w),bench(lambda:(g.T@x).float()))
 try:print('fp32 output',bench(lambda:torch.mm(g.T,x,out_dtype=torch.float32)))
 except Exception as e:print(str(e)[:150])
del x,g,w
for b,t in [(8,2048),(2,8192)]:
 q,k,v=rand(b,t,18,64).split([12,3,3],2)
 g=rand(*q.shape)
 for a in [q,k,v]:a.requires_grad_(True)
 for w in [1023,-1,'cudnn']:
    def fn():
        if w=='cudnn':
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                return torch.nn.functional.scaled_dot_product_attention(*[a.transpose(1,2) for a in [q,k,v]],enable_gqa=True,is_causal=True).transpose(1,2)
        return Flash.apply(q,k,v,w)
    try:
        y=fn()
        print('attn',t,w,bench(fn),bench(lambda:torch.autograd.grad(y,(q,k,v),g,retain_graph=True)))
    except Exception as e:print(str(e)[:200])
