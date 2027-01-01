from show_probe39 import *
samples=["昨天收了八封邮件，今天又来了五封，总计多少？","小明有12个苹果，送给妹妹5个，还剩多少？","每盒12支，买5盒，一共几支？","0.9和0.11谁更大？","把7、9、2按升序排列。","一百零一是奇数还是偶数？","把明天见翻成英语。","请用一句话总结这段话：风雨交加，航班取消，乘客改乘高铁。","这句话有点生硬，帮我润色一下：请速回复。","给女儿写一个关于月亮的睡前故事。","写一个Python函数来计算两个整数的最大公约数。","我的电脑连不上无线网了，该怎么排查？","帮我规划三天的杭州旅行。","给小学生讲讲黑洞是什么。","为什么下雨后天空会出现彩虹？","预算两千，有哪些值得买的手机？","嗨，今天过得怎么样？","从这句话中提取日期：会议改到五月十日召开。"]
with torch.no_grad():
 net=Net().eval()
 net.load_state_dict(torch.load("sft-best.pt",map_location="cpu",mmap=True,weights_only=True))
 Flash.apply=staticmethod(attend)
 Gate.apply=staticmethod(lambda z:F.silu(z.chunk(2,-1)[0])*z.chunk(2,-1)[1])
 x,_=collect(net,[torch.tensor(codec.document(t)[:-1]) for t in samples])
 m=Probe().eval()
 m.load_state_dict(torch.load(root/"probe.pt",weights_only=True)["model"])
 z=m(x.flatten(0,1)).view(len(samples),3,-1).softmax(-1)
 v,k=z.max(-1)
 k[v<.6]=-1
 for a,b in zip(samples,z):print(a,*dict.fromkeys(render(r) for r in b))
 print("correct",(k==torch.arange(len(samples))[:,None]).sum(0).tolist(),"/18")
