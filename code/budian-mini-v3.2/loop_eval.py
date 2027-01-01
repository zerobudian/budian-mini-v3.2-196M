from latent_probe import LatentProbe
from model import Net
from data import stream
import torch
model=Net()
model.load_state_dict(torch.load('last.pt',weights_only=True,map_location='cpu',mmap=True)['model'])
model.cuda().eval()
n,get=stream('validation')
tot=[]
with torch.inference_mode(),torch.autocast('cuda',torch.bfloat16):
 for j in range(32):
    a=get((n-2049)*j//32,2048,1)
    losses=[]
    for k in (1,2,3):
        with LatentProbe(model,range(2048)) as rec:score=model(*a,loops=k)
        w=rec.read()[1]
        penalty=.005*sum(t*w[t].mean().item() for t in range(k))
        losses.append(score.item()-penalty)
    tot.append(losses)
s=torch.tensor(tot)
print(s.mean(0).tolist(),(s[:,1:]<s[:,:1]).sum(0).tolist(),(s[:,2]<s[:,1]).sum().item())
