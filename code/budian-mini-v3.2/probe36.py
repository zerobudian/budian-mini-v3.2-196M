import random,torch,math,os
from torch import nn
from pathlib import Path
import torch.nn.functional as F
torch.set_num_threads(12)
torch.manual_seed(196)
root=Path("cpu_probe36")
root.mkdir(exist_ok=True)
from data import codec
from model import Net,Flash,Gate
from latent_probe import LatentProbe

def attend(q,k,v,w):
 assert q.size(1)<=1024
 a,b,c=[z.transpose(1,2) for z in (q,k,v)]
 return F.scaled_dot_product_attention(a,b.repeat_interleave(4,1),c.repeat_interleave(4,1),is_causal=True).transpose(1,2)
class Stop(Exception):pass
@torch.no_grad()
def collect(net,seq):
 # Right padding cannot affect the prompt under causal attention.
 ids=nn.utils.rnn.pad_sequence(seq,batch_first=True)
 pos=torch.tensor([len(z)-1 for z in seq])
 def stop(*args):raise Stop
 h=net.blocks[22].register_forward_pre_hook(stop)
 try:
  with LatentProbe(net,range(ids.size(1))) as rec,torch.autocast("cpu",torch.bfloat16):
   try:net(ids,ids,loops=3)
   except Stop:pass
  x,p=rec.read()
 finally:h.remove()
 i=torch.arange(len(seq))
 return torch.stack([x[:,i,(pos-j).clamp_min(0)] for j in range(7,-1,-1)],2).transpose(0,1).float(),p[:,i,pos,0].T

tasks=[
("加法求和",["有{}个，又买{}个，共几个？","{}加{}是多少？","把{}和{}相加。","原有{}件，收到{}件，总数呢？"]),
("减法求余",["有{}个，送掉{}个，还剩几个？","{}减{}是多少？","从{}里扣除{}。","库存{}件，卖出{}件，余下几件？"]),
("乘法求积",["{}组，每组{}人，共几人？","{}乘{}是多少？","求{}和{}的乘积。","每盒{}支，买{}盒，一共几支？"]),
("比较大小",["{}和{}哪个大？","比较{}与{}的大小。","{}比{}大吗？","从{}、{}中选出较大的数。"]),
("排序数字",["把{}和{}从小到大排。","按升序排列{}、{}。","将{}和{}排序。","按从低到高的顺序列出{}和{}。"]),
("判断奇偶",["{}与{}是奇数还是偶数？","判断{}和{}的奇偶性。","{}和{}都是偶数吗？","在{}、{}中找出奇数。"])]
def examples():
 r=random.Random(33)
 for i in range(96):
  a,b=r.randint(40,99),r.randint(1,39)
  for k,(label,templates) in enumerate(tasks):
   yield torch.tensor(codec.document(templates[i%3 if i<80 else 3].format(a,b))[:-1]),k
def cache():
 state=torch.load("last.pt",map_location="cpu",weights_only=True,mmap=True)
 print("source",state["i"],flush=True)
 net=Net().eval().requires_grad_(False)
 net.load_state_dict(state["model"])
 old=Flash.apply
 oldgate=Gate.apply
 Gate.apply=staticmethod(lambda z:F.silu(z.chunk(2,-1)[0])*z.chunk(2,-1)[1])
 Flash.apply=staticmethod(attend)
 xs=[];ps=[]
 try:
  seq,y=zip(*examples())
  for i in range(0,len(y),24):
   x,p=collect(net,seq[i:i+24])
   assert torch.isfinite(x).all() and torch.allclose(p.sum(-1),torch.ones(len(p)),atol=.0001)
   xs.append(x);ps.append(p)
   if i%120==0:print("sampled",i+len(x),flush=True)
 finally:Flash.apply=old;Gate.apply=oldgate
 torch.save((torch.cat(xs),torch.cat(ps),torch.tensor(y),state["i"]),root/"cache.pt")
if __name__=="__main__" and not (root/"cache.pt").exists():cache()

