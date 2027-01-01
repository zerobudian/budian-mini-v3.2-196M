import torch
import numpy as np
from contextvars import ContextVar
import fastblock
from model import Net,Flash
from data import pixels
active=ContextVar('vision_starts',default=None)
def packed(rows):
 sizes=[len(ids)-1 for ids,_,_ in rows]
 tail=(-sum(sizes))%128
 # Isolated dummy sequence aligns the linear layers without extending a real caption.
 boundaries=np.cumsum([0]+sizes+([tail] if tail else []),dtype=np.int32)
 positions=np.concatenate([np.arange(s) for s in sizes+([tail] if tail else [])])
 x=[];y=[];images=[]
 for ids,labels,paths in rows:
    assert ids.count(9)==len(paths)*256
    x.extend(ids[:-1]);y.extend(labels[1:])
    images.extend(pixels(p) for p in paths)
 x.extend([3]*tail);y.extend([-100]*tail)
 image=torch.as_tensor(np.stack(images),device='cuda').permute(0,3,1,2).float()/127.5-1
 return (torch.tensor([x],device='cuda'),torch.tensor([y],device='cuda'),image,
         (torch.as_tensor(boundaries,device='cuda'),torch.as_tensor(positions,device='cuda'),max(sizes)))
class Isolated(torch.autograd.Function):
 @staticmethod
 def forward(ctx,q,k,v,cu,t):
    q,k,v=[a.squeeze(0) for a in (q,k,v)]
    y,l,r,u,_=torch.ops.aten._flash_attention_forward(q,k,v,cu,cu,t,t,0.,True,False)
    ctx.t=t
    ctx.save_for_backward(q,k,v,cu,y,l,r,u)
    return y.unsqueeze(0)
 @staticmethod
 def backward(ctx,d):
    q,k,v,cu,y,l,r,u=ctx.saved_tensors
    grad=torch.ops.aten._flash_attention_backward(d.squeeze(0).contiguous(),q,k,v,y,l,cu,cu,ctx.t,ctx.t,0.,True,r,u)
    return *(a.unsqueeze(0) for a in grad),None,None
class Dispatch:
 @staticmethod
 def apply(q,k,v,w):
    meta=active.get()
    if meta is None:return Flash.apply(q,k,v,w)
    cu,_,t=meta
    assert t<=1024
    return Isolated.apply(q,k,v,cu,t)
base=Net.forward
def forward(self,ids,labels,img=None,packing=None,**kwargs):
 if packing is None:return base(self,ids,labels,img,**kwargs)
 assert not kwargs.get('recompute') and not getattr(self,'sft',False)
 cu,pos,t=packing
 token=active.set(packing)
 c,s=self.cos,self.sin
 try:
    self.cos=c.index_select(0,pos)
    self.sin=s.index_select(0,pos)
    return base(self,ids,labels,img,**kwargs)
 finally:
    self.cos,self.sin=c,s
    active.reset(token)
def install():
 fastblock.Flash=Dispatch
 Net.forward=forward
