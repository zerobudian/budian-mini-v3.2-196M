import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from kernels import Gate,CE

class Flash(torch.autograd.Function):
 @staticmethod
 def forward(ctx,q,k,v,w):
    t=q.size(1)
    ctx.args=(t,w)
    y,l,r,u,_=torch.ops.aten._flash_attention_forward(q,k,v,None,None,t,t,0.,True,False,window_size_left=w,window_size_right=0)
    ctx.save_for_backward(q,k,v,y,l,r,u)
    return y
 @staticmethod
 def backward(ctx,d):
    t,w=ctx.args
    q,k,v,y,l,r,u=ctx.saved_tensors
    return (*torch.ops.aten._flash_attention_backward(d.contiguous(),q,k,v,y,l,None,None,t,t,0.,True,r,u,window_size_left=w,window_size_right=0),None)

def lin(i,j):return nn.Linear(i,j,bias=False)
def norm():return nn.RMSNorm(768,eps=1e-6)
class Block(nn.Module):
 def __init__(self,i):
    super().__init__()
    self.w=-1 if i in (4,8,12,16,20,24,25) else 1023
    self.n,self.m=norm(),norm()
    self.qkv,self.o,self.up,self.down=lin(768,1152),lin(768,768),lin(768,4096),lin(2048,768)
    self.drop=nn.Dropout(0.)
 def forward(self,x,c,s):
    b,t,_=x.shape
    qk,v=self.qkv(self.n(x)).split([960,192],-1)
    a,h=qk.reshape(b,t,15,64).chunk(2,-1)
    q,k=torch.cat((a*c-h*s,a*s+h*c),-1).split([12,3],2)
    y=Flash.apply(q,k,v.reshape(b,t,3,64),self.w)
    x=x+self.drop(self.o(F.silu(y.flatten(2))))
    return x+self.drop(self.down(Gate.apply(self.up(self.m(x)))))

class Net(nn.Module):
 def __init__(self):
    super().__init__()
    self.emb=nn.Embedding(40960,768)
    self.blocks=nn.ModuleList(Block(i+1) for i in range(25))
    self.steps=nn.Embedding(12,768)
    self.route=nn.Sequential(nn.Linear(768,64),nn.SiLU(),nn.Linear(64,1))
    self.norm=norm()
    self.patch=nn.Conv2d(3,320,16,16)
    self.pos=nn.Parameter(torch.randn(256,320)*.02)
    self.vit=nn.Sequential(*[nn.TransformerEncoderLayer(320,5,1280,0.,'gelu',batch_first=True,norm_first=True) for _ in range(8)],lin(320,768),norm())
    for p in self.parameters():
        if p.ndim>=2:nn.init.normal_(p,std=.02)
    for m in self.blocks:
        for p in [m.o.weight,m.down.weight]:nn.init.normal_(p,std=.004)
    a=torch.arange(131072)[:,None]*500000.**(-torch.arange(32)[None,:]/32)
    self.register_buffer('cos',a.cos().bfloat16()[:,None],persistent=False)
    self.register_buffer('sin',a.sin().bfloat16()[:,None],persistent=False)
 def forward(self,ids,target,img=None,loops=2,skip=(),recompute=False):
    if self.training and getattr(self,'fused_embedding',False):
        from tied import Tied
        x,output_weight=Tied.apply(ids.contiguous(),self.emb.weight)
    else:
        x=self.emb(ids).bfloat16()
        output_weight=self.emb.weight
    t=x.size(1)
    if img is not None:
        z=self.patch(img).flatten(2).transpose(1,2)+self.pos
        x=x.masked_scatter((ids==9).unsqueeze(-1),self.vit(z).bfloat16())
    def run(x,indices):
        for i in indices:
            if i in skip:continue
            args=(self.blocks[i-1],x,self.cos[:t],self.sin[:t])
            x=checkpoint(*args,use_reentrant=False) if recompute else args[0](*args[1:])
        return x
    base=x=run(x,range(1,19))
    rem=1.
    total=pen=0.
    for i in range(loops):
        x=run(x+self.steps.weight[i].bfloat16()*.1+(base*.1 if i else 0.),range(19,23))
        p=self.route(F.rms_norm(x,(768,))).float().sigmoid() if i+1<loops else 1.
        total=total+x*(rem*p).bfloat16() if loops>1 else x
        rem=rem*(1-p)
        if i+1<loops:pen=pen+rem.mean()
    x=self.norm(run(total,(23,24,25))).flatten(0,1)
    y=target.flatten()
    if img is not None or getattr(self,'sft',False):
        mask=y!=-100
        x,y=x[mask],y[mask]
    logits=F.linear(x,output_weight)
    return CE.apply(logits,y)+.005*pen
if __name__=='__main__':
 import time
 m=Net().cuda()
 print(sum(p.numel() for p in m.parameters()))
 opt=torch.optim.AdamW(m.parameters(),fused=True,lr=1e-5)
 for b,n in [(1,2),(4,1),(4,2),(6,1)]:
    ids=torch.randint(64,40960,(b,2048),device='cuda')
    img=None
    if b==1:
        img=torch.randn(1,3,256,256,device='cuda')
        ids[:,1:257]=9
    torch.cuda.reset_peak_memory_stats()
    for j in range(12):
        if j==3:torch.cuda.synchronize();start=time.time()
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',torch.bfloat16):loss=m(ids,ids.roll(-1,1),img,n)
        loss.backward()
        if img is not None:assert m.patch.weight.grad.norm()>0 and m.route[0].weight.grad.norm()>0
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    print(b,n,loss.item(),9*b*2048/(time.time()-start),torch.cuda.max_memory_allocated()/1e9)
