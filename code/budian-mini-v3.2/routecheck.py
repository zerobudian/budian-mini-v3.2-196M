from latent_probe import *
from model import Net
from data import stream
net=Net()
net.load_state_dict(torch.load('last.pt',weights_only=True,map_location='cpu',mmap=True)['model'])
net.cuda().eval()
n,get=stream('validation')
weights=[]
with torch.inference_mode(),torch.autocast('cuda',torch.bfloat16):
 for j in range(16):
    x,y,_=get((n-2049)*j//16,2048,1)
    with LatentProbe(net,range(127,2048,128)) as rec:net(x,y,loops=3)
    weights.append(rec.read()[1].reshape(3,-1))
w=torch.cat(weights,1)
print(w.shape,w.mean(1),w[0].quantile(torch.tensor([0.,.25,.5,.75,1.])))
