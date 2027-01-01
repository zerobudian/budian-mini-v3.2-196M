from train_probe36 import Probe
from probe36 import *
import sys
@torch.no_grad()
def report(text):
 ids=codec.document(text)[:-1]
 if len(ids)>1024:raise ValueError("最多 1024 tokens")
 ck=torch.load(root/"probe.pt",map_location="cpu",weights_only=True)
 m=Probe().eval()
 m.load_state_dict(ck["model"])
 s=torch.load(os.environ.get("BUDIAN_CK","last.pt"),map_location="cpu",mmap=True,weights_only=True)
 net=Net().eval()
 net.load_state_dict(s.get("model",s))
 orig,gate=Flash.apply,Gate.apply
 try:
  Flash.apply=staticmethod(attend)
  Gate.apply=staticmethod(lambda z:F.silu(z.chunk(2,-1)[0])*z.chunk(2,-1)[1])
  x,w=collect(net,[torch.tensor(ids)])
 finally:Flash.apply=orig;Gate.apply=gate
 pred=m(x[0]).softmax(-1)
 print("仅适用于六类数学题。题型标签不代表真实思维过程。探针来源",ck["source"],"当前主模型",s.get("i","未知"))
 for i,row in enumerate(pred):
  top=row.topk(2)
  label=ck["labels"][int(top.indices[0])] if top.values[0]>.6 else "不确定"
  print(f"第{i+1}轮 题型预测 {label}，路由权重 {float(w[0,i]):.2%}")
if __name__=="__main__":report(sys.argv[1])

