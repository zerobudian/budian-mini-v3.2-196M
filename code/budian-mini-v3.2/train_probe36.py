from probe36 import *
class Probe(nn.Module):
 def __init__(self):
  super().__init__()
  self.inp=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,432))
  self.pos=nn.Parameter(torch.randn(1,8,432)*.03)
  self.blocks=nn.ModuleList([nn.TransformerEncoderLayer(432,8,1600,.08,"gelu",batch_first=True,norm_first=True) for _ in range(4)])
  self.head=nn.Sequential(nn.LayerNorm(432),nn.Linear(432,len(tasks)))
 def forward(self,x):
  z=self.inp(x)+self.pos
  for b in self.blocks:z=b(z,is_causal=True,src_mask=torch.ones(8,8,device=z.device,dtype=torch.bool).triu(1))
  return self.head(z.mean(1))
def train():
 x,p,y,step=torch.load(root/"cache.pt",weights_only=True)
 m=Probe()
 count=sum(t.numel() for t in m.parameters())
 print("parameters",count,"source",step,"mean weights",p.mean(0).tolist())
 assert 8500000<count<10000000
 opt=torch.optim.AdamW(m.parameters(),lr=.0002,foreach=True)
 n=480
 for ep in range(10):
  m.train()
  for i in torch.randperm(n).split(48):
   opt.zero_grad(set_to_none=True)
   with torch.autocast("cpu",torch.bfloat16):
    logits=m(x[i,torch.randint(3,(len(i),))])
    loss=F.cross_entropy(logits,y[i],label_smoothing=.04)
   loss.backward()
   nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
   opt.step()
  m.eval()
  with torch.no_grad():
   pred=m(x[n:].flatten(0,1)).argmax(-1).view(-1,3)
   acc=(pred==y[n:,None]).float().mean(0)
   ctrl=(pred[torch.randperm(len(pred))]==y[n:,None]).float().mean()
   print(ep+1,round(loss.item(),4),acc.tolist(),"shuffle",ctrl.item(),flush=True)
  if ep in (4,9):
   torch.save(dict(model=m.state_dict(),source=step,labels=[t[0] for t in tasks],epoch=ep+1),root/"temp")
   os.replace(root/"temp",root/"probe.pt")
if __name__=="__main__":train()

