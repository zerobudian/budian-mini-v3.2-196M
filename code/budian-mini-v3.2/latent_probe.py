"""Read-only latent recorder for an eval-mode Net, one forward per context."""
import torch
class LatentProbe:
 def __init__(self,net,positions=(-1,)):
    self.net=net
    self.positions=list(positions)
    self.handles=[]
 def __enter__(self):
    if self.net.training or torch.is_grad_enabled():
        raise RuntimeError("Call model.eval() under torch.inference_mode() first")
    self.states=[]
    self.logits=[]
    self.handles=[self.net.blocks[21].register_forward_hook(self.collect),
                  self.net.route.register_forward_hook(self.route)]
    return self
 def collect(self,module,inputs,out):
    self.states.append(out.detach()[:,self.positions,:].clone())
 def route(self,module,inputs,out):
    self.logits.append(out.detach()[:,self.positions,:].clone())
 def __exit__(self,*exc):
    for h in self.handles:h.remove()
    self.handles=[]
 def read(self):
    if not self.states or len(self.logits)!=len(self.states)-1:raise RuntimeError('Expected a single complete forward')
    states=torch.stack(self.states)
    p=torch.stack([z.float().sigmoid() for z in self.logits]+[torch.ones_like(states[-1,:,:,:1],dtype=torch.float)])
    rem=torch.cat([torch.ones_like(p[:1]),(1-p[:-1]).cumprod(dim=0)])
    return states.cpu(),(p*rem).cpu()
if __name__=='__main__':
 from model import Net
 from data import codec
 net=Net()
 net.load_state_dict(torch.load('last.pt',weights_only=True,map_location='cpu',mmap=True)['model'])
 net.cuda().eval()
 ids=torch.tensor([codec.document('小明有三支笔，又买了两支笔。现在一共有几支笔？')],device='cuda')
 with torch.inference_mode(),torch.autocast('cuda',torch.bfloat16):
    for n in [1,2,3]:
        x=ids[:,:-1].contiguous()
        y=ids[:,1:].contiguous()
        ref=net(x,y,loops=n)
        with LatentProbe(net) as rec:
            val=net(x,y,loops=n)
        states,w=rec.read()
        assert torch.equal(ref,val) and torch.allclose(w.sum(0),torch.ones_like(w[0]))
        assert not rec.handles and states.shape==(n,1,1,768)
        print(n,states.shape,w.flatten().tolist(),(ref-val).item())
