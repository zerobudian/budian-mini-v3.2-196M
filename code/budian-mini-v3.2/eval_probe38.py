from show_probe38 import *
ck=torch.load(root/"probe.pt",weights_only=True)
x,p,y,step=torch.load(root/"cache.pt",weights_only=True)
assert ck["source"]==step
m=Probe().eval()
m.load_state_dict(ck["model"])
with torch.no_grad():
 z=torch.cat([m(t) for t in x[2160:].flatten(0,1).split(48)]).view(-1,3,6).softmax(-1)
v,k=z.max(-1)
k[v<.6]=-1
ok=k==y[2160:,None]
for j in range(len(ok)):
 for i in range(3):
  text=render(z[j,i],i,p[2160+j,i])
  assert text.count("。")<=2 and ("无法确定" in text)==(k[j,i]<0).item()
print("source",step,"accuracy",ok.sum(0).tolist(),len(ok),ok.float().mean(0).tolist(),"abstain",(k<0).sum(0).tolist())
print("shuffled",(k[torch.randperm(len(ok))]==y[2160:,None]).float().mean(0).tolist())
for j,t in enumerate(tasks):print(t[0],ok[j*72:j*72+72].sum(0).tolist(),"/72")
print("passed",bool((ok.float().mean(0)>.85).all()))

