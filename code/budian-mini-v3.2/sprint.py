from fastblock import Block,fast,RMS,torch,Gate
from kernels import CE,gate
from tune import splitce
from normtune import normgrad
import runpy
prev=RMS.backward
def backward(ctx,d):
 x,w=ctx.saved_tensors
 n=x.numel()//768
 if n%4:return prev(ctx,d)
 dx=torch.empty_like(x)
 dw=torch.empty((n//4,768),device=x.device,dtype=torch.float32)
 normgrad[(n//4,)](x,w,d.contiguous(),dx,dw,4,num_warps=4)
 return dx,dw.sum(0)
def forward(ctx,x,t):
 n,v=x.shape
 assert v==40960 and t.is_contiguous()
 loss=torch.empty(n,device=x.device,dtype=torch.float32)
 splitce[(n,)](x,t,loss,num_warps=16)
 ctx.save_for_backward(x)
 return loss.mean()
def gated(ctx,x):
 ctx.save_for_backward(x)
 y=torch.empty_like(x.chunk(2,-1)[0],memory_format=torch.contiguous_format)
 gate[(y.numel()//1024,)](x,y,None,None,2048,1024,False,num_warps=4)
 return y
def activate():
 Block.forward=fast
 RMS.backward=staticmethod(backward)
 CE.forward=staticmethod(forward)
 Gate.forward=staticmethod(gated)
if __name__=='__main__':
 activate()
 runpy.run_path('train_async.py',run_name='__main__')
