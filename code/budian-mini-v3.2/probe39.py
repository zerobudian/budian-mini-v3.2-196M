import random,torch,math,os
from torch import nn
from pathlib import Path
import torch.nn.functional as F
torch.set_num_threads(12)
torch.manual_seed(196)
root=Path("cpu_probe39")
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
def collect(net,seq,loops=3):
 # Right padding cannot affect the prompt under causal attention.
 ids=nn.utils.rnn.pad_sequence(seq,batch_first=True)
 pos=torch.tensor([len(z)-1 for z in seq])
 def stop(*args):raise Stop
 h=net.blocks[22].register_forward_pre_hook(stop)
 try:
  with LatentProbe(net,range(ids.size(1))) as rec,torch.autocast("cpu",torch.bfloat16):
   try:net(ids,ids,loops=loops)
   except Stop:pass
  x,p=rec.read()
 finally:h.remove()
 i=torch.arange(len(seq))
 return torch.stack([x[:,i,(2+(pos-2)*j/15).round().long()] for j in range(16)],2).transpose(0,1).float(),p[:,i,pos,0].T

tasks=[
("加法求和",["有{}个，又买{}个，共几个？","{}加{}是多少？","把{}和{}相加。","原有{}件，收到{}件，总数呢？"]),
("减法求余",["有{}个，送掉{}个，还剩几个？","{}减{}是多少？","从{}里扣除{}。","库存{}件，卖出{}件，余下几件？"]),
("乘法求积",["{}组，每组{}人，共几人？","{}乘{}是多少？","求{}和{}的乘积。","每盒{}支，买{}盒，一共几支？"]),
("比较大小",["{}和{}哪个大？","比较{}与{}的大小。","{}比{}大吗？","从{}、{}中选出较大的数。"]),
("排序数字",["把{}和{}从小到大排。","按升序排列{}、{}。","将{}和{}排序。","按从低到高的顺序列出{}和{}。"]),
("判断奇偶",["{}与{}是奇数还是偶数？","判断{}和{}的奇偶性。","{}和{}都是偶数吗？","在{}、{}中找出奇数。"])]
extra=[
"{}与{}的和|计算{}+{}|{}元再加{}元是多少|两班各有{}人和{}人，合计几人|{}个苹果和{}个梨，一共几个|{}支笔又添{}支，现在几支|求和，{}、{}|把{}增加{}|{}加上{}等于多少|先得{}分，又得{}分，总共多少分|合并{}和{}，算出总数|{}与{}相加后是多少|两次收入{}元和{}元，总收入多少|有{}本书，再买{}本，共多少本",
"{}与{}的差|计算{}-{}|{}元花掉{}元还剩多少|从{}减去{}|{}个苹果吃了{}个，还剩多少|原来{}人，走了{}人，现在还有几人|求差，{}、{}|把{}减少{}|{}减去{}等于多少|有{}分，扣了{}分，剩下多少分|{}比{}多多少|{}与{}相减后是多少|{}元用去{}元，余额多少|有{}本书，送出{}本，还剩多少本",
"{}与{}的积|计算{}×{}|每份{}元，{}份多少钱|{}的{}倍是多少|{}排座位，每排{}个，一共多少座位|{}袋，每袋{}颗，共有几颗|求积，{}、{}|每人{}支笔，{}人共几支|{}乘以{}等于多少|长{}宽{}，长方形面积是多少|{}个{}相加是多少|{}与{}相乘后是多少|单价{}元，买{}件，总价多少|每盒{}支，买{}盒，一共几支",
"{}与{}哪个小|{}和{}谁更大|哪个数字比较大，{}还是{}|{}大于{}吗|从{}和{}中选出较小值|比较数字{}、{}|求最大值，{}、{}|比较{}和{}|{}比{}小吗|找出{}和{}中较大的一个|{}与{}之间谁更小|判断{}是否小于{}|{}和{}的大小关系是什么|选较大数，{}、{}",
"{}与{}按大小排序|降序排列{}和{}|{}和{}从大到小怎么排|给{}、{}排个序|按升序写出{}和{}|从小到大列出{}、{}|排序，{}、{}|把{}与{}按降序排好|按从大到小的顺序排列{}与{}|{}、{}按从低到高排|将{}跟{}从大到小排列|{}和{}由小到大怎么写|{}与{}按大小顺序排列|将{}、{}从小排到大",
"{}与{}哪个是奇数|{}和{}中哪些为偶数|分别判断{}与{}的奇偶性|{}是单数吗，{}呢|{}和{}是双数吗|找出奇数，{}、{}|奇偶分类，{}、{}|{}与{}同奇偶吗|{}和{}能被二整除吗|指出{}与{}中所有偶数|{}与{}哪个是双数|判断{}和{}是单数还是双数|{}与{}都是奇数吗|请给{}、{}标注奇偶"
]
test=[
"把{}和{}加起来是多少|{}加{}的结果是什么|第一天卖{}件，第二天卖{}件，两天共卖多少件|算一算{}＋{}|{}和{}两个数之和是多少|原有{}元，又收到{}元，现在有多少元",
"{}减{}得到什么数|求{}和{}两个数的差|水箱有{}升水，用掉{}升，还剩几升|算一算{}－{}|从{}里面减掉{}是多少|有{}张票，卖掉{}张，剩下多少张",
"{}乘{}结果如何|求{}和{}两数之积|{}辆车每辆坐{}人，共能坐多少人|算一算{}×{}的值|把{}扩大到原来的{}倍是多少|每袋装{}斤，{}袋一共重几斤",
"{}和{}相比哪一个更大|请判断{}是否大于{}|{}与{}谁小一些|{}和{}之中哪个数更大|比较一下{}跟{}的大小|{}、{}中最小的数是哪个",
"请按降序列出{}、{}|从小到大写出{}与{}|对数字{}和{}进行排序|按由大到小排好{}和{}|{}和{}请按升序排一下|将{}与{}按从小到大的顺序写下来",
"{}和{}各自是奇数还是偶数|说说{}、{}的奇偶性|列出{}与{}中的偶数|判断{}与{}是否为奇数|请给{}和{}分出单数双数|{}和{}中奇数有哪些"
]
more=["两天分别卖了{}件和{}件，总共卖了多少件|有{}元，又收到{}元，现在多少钱|上午{}人，下午又来{}人，共有几人|{}和{}相加是多少|{}＋{}的结果|{}加{}等于几|{}与{}之和|将{}与{}加起来|{}升水再倒入{}升，一共几升|{}本和{}本合在一起是几本|原来有{}个球，又来了{}个，现在有几个|两笔钱分别为{}和{}，合计多少钱","{}减掉{}剩下多少|求{}与{}的差是多少|已有{}元，用掉{}元还剩多少钱|有{}个，卖了{}个，余下多少|计算{}－{}的结果|从{}中减掉{}|{}与{}之差|把{}减去{}|一共{}升，倒出{}升，剩余多少|原来有{}张，拿走{}张后还有几张|有{}辆车，开走{}辆，还剩几辆|{}人里有{}人离开，还在的有几人","每辆车坐{}人，{}辆车能坐几人|{}袋米，每袋{}斤，共几斤|把{}乘以{}算出答案|算{}乘{}的结果|{}与{}之积|{}×{}等于几|{}箱牛奶每箱{}瓶，一共几瓶|将{}扩大到原来的{}倍|每人{}元，{}个人一共多少钱|一份{}件，{}份合计多少件|{}排每排{}棵，共种了多少棵|{}天每天走{}公里，走了多远","{}和{}哪一个更大|{}、{}中哪个最小|比较一下{}和{}|{}和{}谁小|{}是否比{}大|选出{}和{}中较大数|{}与{}比谁小|{}和{}哪个数较小|{}小于{}吗|{}与{}比较大小|{}和{}两数哪个最大|{}和{}，哪个值较大","升序写出{}与{}|由大到小列出{}、{}|请对{}、{}排序|将{}与{}从小到大排列|降序列出{}跟{}|把{}和{}由大至小排|从小到大排列{}、{}|{}和{}按升序排列|从高到低排序{}、{}|按降序排好{}与{}|由小到大排列{}和{}|排列{}和{}，小的在前","{}和{}都是双数吗|请找出{}和{}中的奇数|区分{}、{}的奇偶|判断{}和{}是不是奇数|{}和{}哪个数是偶数|将{}、{}按奇偶分类|{}和{}中有哪些单数|判断{}和{}各自的奇偶性|如何判断{}和{}的奇偶|{}、{}哪些数为偶数|找出{}、{}中的双数|{}跟{}哪个是单数"]
blind=["请算出{}跟{}相加的值|{}加上{}得几|{}＋{}应该等于什么|{}个红球，{}个白球，两种球一共有几个|小明先攒了{}元又攒了{}元，他一共攒了多少钱|{}、{}这两个数的和是多少","请算出{}减去{}的值|{}减{}等于几呢|{}－{}应该等于什么|书架上有{}本书，借走{}本，还剩多少本|小华存有{}元，支出{}元后还有多少钱|求出{}减去{}后的差","请算出{}跟{}相乘的值|{}乘以{}会得到几|{}×{}应该等于什么|每辆巴士载{}人，{}辆巴士共载几人|{}盒饼干，每盒{}块，一共有多少块|求出{}和{}的乘积","判断{}是否超过{}|{}和{}两数相比，谁大|请挑出较小数，{}或{}|请比较{}和{}这两个数的大小|较大的数字是{}还是{}|{}与{}，哪个值更小","请把{}与{}从大往小排|按递增顺序排列{}和{}|{}和{}按从大到小排列一下|将{}、{}按升序写下来|请把{}跟{}这两个数排序|把{}和{}按降序列出来","区别{}和{}的奇偶性|{}、{}中哪些数是奇数|请回答{}和{}是单数还是双数|{}和{}分别是偶数吗|说出{}与{}各自的奇偶|在{}与{}之间找出偶数"]
domains=[line.split("|") for line in Path("domains39.txt").read_text().splitlines()]
tasks.extend((row[0],[]) for row in domains)
def general(k,split):
 row=domains[k-6]
 topics="人工智能 春天 火车 手机 网络安全 微积分 电池 光合作用 汉语 旅行 跑步 机器学习 海洋 读书 电影 数据库 计算机 天空 地球 音乐 篮球 北京 烹饪 经济学 数学 科学 家庭 学校 冬天 网络".split()
 if k==10:topics="快速排序 数组求和 字符串反转 文件读取 矩阵乘法 二分查找 图片缩放 数据去重 读取表格 日期转换 计算平均数 链表反转 文件复制 数字排序 数组切片 判断素数 合并列表 文本搜索 读取图片 解析JSON".split()
 if k in (6,7,8,17):topics=[f"{a}在{b}月去了{c}。" for a in ["小明","王芳","陈晨"] for b in range(1,6) for c in ["上海","杭州"]]
 if k in (11,14):topics="屏幕闪烁 内存不足 网络中断 文件找不到 无法加载 手机发热 系统卡顿 程序崩溃 电脑黑屏 请求超时 打印失败 蓝牙断连 下载失败 安装失败 无法登录 连接失败 页面空白 电脑死机".split()
 if k==16:topics="朋友 小布 同学 老师 小助手 小张 阿明 小李 小王 小美 小陈 小刘 小林 伙伴 小马 小周 小吴 小何".split()
 for a in (row[9:] if split else row[1:9]):
  for b in topics[-6:] if split else topics[:12]:
   for text in ([a+"，"+b,b+"，"+a] if k==16 else [a+"："+b,b+"，"+a+"？"]):
    yield torch.tensor(codec.document(text)[:-1]),k

def examples():
 r=random.Random(38)
 seen=set()
 for split in (0,1):
  for k,(_,orig) in enumerate(tasks):
   if k>=6:
    yield from general(k,split)
    continue
   templates=orig+extra[k].split("|")+more[k].split("|") if not split else blind[k].split("|")
   for t in templates:
    for _ in range(12):
     while True:
      a,b=r.randint(12,99),r.randint(1,98)
      if a==b:continue
      if k==1 and a<b:a,b=b,a
      text=t.format(a,b)
      if text not in seen:break
     seen.add(text)
     yield torch.tensor(codec.document(text)[:-1]),k
def cache():

 state=torch.load("sft-best.pt",map_location="cpu",weights_only=True,mmap=True)
 print("source","sft-best",flush=True)
 net=Net().eval().requires_grad_(False)
 net.load_state_dict(state)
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
 torch.save((torch.cat(xs),torch.cat(ps),torch.tensor(y),"sft-best"),root/"cache.pt")
if __name__=="__main__" and not (root/"cache.pt").exists():cache()

