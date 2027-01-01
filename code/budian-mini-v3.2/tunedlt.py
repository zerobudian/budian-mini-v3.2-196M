import torch,ctypes as ct,runpy
from lttest import lib,P
from sprint import activate,Block
cache={}
buf=None
choices={(768,4096):(-1,1),(2048,768):(1,1),(768,1152):(1,1),(768,768):(3,3)}
def gemm(x,w,t,idx):
 global buf
 if idx<0 or not (x.is_contiguous() and w.is_contiguous()) or x.data_ptr()%256 or w.data_ptr()%256:
    return x@(w.T if t else w)
 n=w.size(0 if t else 1)
 k=x.size(1)
 assert x.dtype==w.dtype==torch.bfloat16 and x.size(0)==16384 and k==w.size(1 if t else 0)
 key=(n,k,t)
 if key not in cache:
    p=P()
    num=lib.init(ct.byref(p),16384,n,k,0,t)
    if num<=idx:raise RuntimeError((key,num,idx))
    cache[key]=p
 if buf is None:buf=torch.empty(32<<20,device=x.device,dtype=torch.uint8)
 z=torch.empty(16384,n,device=x.device,dtype=x.dtype)
 rc=lib.run(cache[key],idx,x.data_ptr(),w.data_ptr(),z.data_ptr(),buf.data_ptr(),torch.cuda.current_stream().cuda_stream)
 if rc:raise RuntimeError((key,rc))
 return z
class Lt(torch.autograd.Function):
 @staticmethod
 def forward(ctx,x,w):
    i,j=choices[(x.size(-1),w.size(0))]
    ctx.j=j
    ctx.save_for_backward(x,w)
    return gemm(x.flatten(0,1),w,1,i).view(x.size(0),x.size(1),-1)
 @staticmethod
 def backward(ctx,d):
    x,w=ctx.saved_tensors
    g=d.flatten(0,1)
    return gemm(g,w,0,ctx.j).view_as(x),g.T@x.flatten(0,1)
def project(self,x):
 if x.ndim==3 and x.size(0)*x.size(1)==16384 and torch.is_autocast_enabled('cuda'):
    return Lt.apply(x.bfloat16(),self.weight.bfloat16())
 return torch.nn.functional.linear(x,self.weight)
orig=Block.__init__
def init(self,i):
 orig(self,i)
 for m in (self.up,self.down,self.qkv,self.o):m.forward=project.__get__(m)
if __name__=='__main__':
 activate()
 Block.__init__=init
 runpy.run_path('train_async.py',run_name='__main__')
