from train_probe39 import Probe
from probe39 import *
import sys
@torch.no_grad()
def report(text,loops=3):
 if not 1<=loops<=3:raise ValueError("仅支持一至三轮")
 ids=codec.document(text)[:-1]
 if len(ids)>1024:raise ValueError("最多 1024 tokens")
 ck=torch.load(root/"probe.pt",map_location="cpu",weights_only=True)
 m=Probe().eval()
 m.load_state_dict(ck["model"])
 s=torch.load(os.environ.get("BUDIAN_CK","sft-best.pt"),map_location="cpu",mmap=True,weights_only=True)
 net=Net().eval()
 net.load_state_dict(s.get("model",s))
 orig,gate=Flash.apply,Gate.apply
 try:
  Flash.apply=staticmethod(attend)
  Gate.apply=staticmethod(lambda z:F.silu(z.chunk(2,-1)[0])*z.chunk(2,-1)[1])
  x,w=collect(net,[torch.tensor(ids)],loops)
 finally:Flash.apply=orig;Gate.apply=gate
 pred=m(x[0]).softmax(-1)
 prev=None
 for row in pred:
  line=render(row)
  if line!=prev:print(line)
  prev=line
def render(row):
 labels=["把两个数量相加，求出总数","用减法求差或剩余量","用乘法求积","比较两个数的大小","把数字按要求排序","判断数字的奇偶性"]
 labels.extend(t[0] for t in domains)
 phrase="可能需要"+labels[int(row.argmax())] if row.max()>=.6 else "暂时无法确定任务"
 return phrase+"。"
if __name__=="__main__":report(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 3)
