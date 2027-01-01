from probe38 import *
class Probe(nn.Module):
 def __init__(self):
  super().__init__()
  self.inp=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,432))
  self.pos=nn.Parameter(torch.randn(1,16,432)*.03)
  self.blocks=nn.ModuleList([nn.TransformerEncoderLayer(432,8,1600,.08,"gelu",batch_first=True,norm_first=True) for _ in range(4)])
  self.head=nn.Sequential(nn.LayerNorm(432),nn.Linear(432,len(tasks)))
 def forward(self,x):
  z=self.inp(x)+self.pos
  for b in self.blocks:z=b(z,is_causal=True,src_mask=torch.ones(16,16,device=z.device,dtype=torch.bool).triu(1))
  return self.head(z.mean(1))

def train():
 x,p,y,step=torch.load(root/"cache.pt",weights_only=True)
 m=Probe()
 n=2160
 assert len(x)==2592 and (y[:n].bincount()==360).all() and (y[n:].bincount()==72).all()
 print("parameters",sum(t.numel() for t in m.parameters()),"source",step)
 opt=torch.optim.AdamW(m.parameters(),lr=.00018,foreach=True)
 for ep in range(12):
  opt.param_groups[0]['lr']=.00002+.00016*(1+math.cos(math.pi*ep/12))/2
  m.train()
  total=0
  for i in torch.randperm(n).split(48):
   opt.zero_grad(set_to_none=True)
   with torch.autocast("cpu",torch.bfloat16):
    logits=m(x[i,torch.randint(3,(len(i),))])
    loss=F.cross_entropy(logits,y[i],label_smoothing=.025)
   loss.backward()
   nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
   opt.step()
   total+=float(loss.detach())
  print(ep+1,total/27,flush=True)
 torch.save(dict(model=m.state_dict(),source=step,labels=[t[0] for t in tasks],epoch=ep+1),root/"probe.pt")
if __name__=="__main__":train()
