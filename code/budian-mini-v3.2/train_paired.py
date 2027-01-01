from optfused import custom
from snapshot_pin import snapshot,check as check_snapshot
import math,time,os,shutil,sys,random,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import torch
from model import Net
from data import stream,batch,chat,vision
torch.set_num_threads(3)
torch.manual_seed(196)
m=Net().cuda()
assert sum(p.numel() for p in m.parameters())==196821953
opt=torch.optim.AdamW(m.parameters(),lr=.0003,betas=(.9,.95),weight_decay=.1,fused=True)
ck=Path('last.pt')
saved=time.monotonic()
def save(stage,i,best=float('inf')):
 global saved
 if shutil.disk_usage('.').free<2600000000:raise RuntimeError('low disk')
 snapshot(dict(stage=stage,i=i,best=best,model=m.state_dict(),opt=opt.state_dict(),rng=torch.cuda.get_rng_state()),ck)
 saved=time.monotonic()

def restore():
 r=torch.load(ck,map_location='cpu',weights_only=True)
 m.load_state_dict(r.pop('model'))
 opt.load_state_dict(r.pop('opt'))
 torch.cuda.set_rng_state(r.pop('rng'))
 return r
def step(data,loops,lr,skip=(),check=False):
 check_snapshot()
 for g in opt.param_groups:g['lr']=lr
 opt.zero_grad(set_to_none=True)
 with torch.autocast('cuda',torch.bfloat16):
    loss=m(*data,loops=loops,skip=skip,recompute=check)
 loss.backward()
 gn=custom(opt,list(m.parameters()))
 return loss.item(),gn.item()
@torch.no_grad()
def score(rows):
 m.eval()
 total=count=0
 for data in rows:
    n=(data[1]!=-100).sum().item()
    if not n:continue
    with torch.autocast('cuda',torch.bfloat16):total+=m(*data,loops=2).item()*n
    count+=n
 m.train()
 assert math.isfinite(total)
 return total/count
def schedule(i,n,lr):
 warm=max(1,int(n*.02))
 return lr*min(1,(i+1)/warm)*(.55+.45*math.cos(math.pi*i/n))
def smoke():
 global ck
 ck=Path('smoke.pt')
 size,get=stream(('code','text'))
 for b,loops in [(8,2),(10,2),(10,1),(10,3),(2,2)]:
    t=8192 if b==2 else 2048
    torch.cuda.reset_peak_memory_stats()
    for j in range(14):
        if j==4:start=time.time()
        loss,gn=step(get(j*b*t,b*t,b),loops,2e-5)
    print('real',b,t,loops,loss,gn,round(10*b*t/(time.time()-start)),torch.cuda.max_memory_allocated()/1e9)
 save('test',7)
 ref=m.emb.weight[0].detach().clone()
 with torch.no_grad():m.emb.weight[0].zero_()
 assert restore()['i']==7 and torch.equal(ref,m.emb.weight[0])
 ck.unlink()
 print('recovery OK')
 rows=chat()['train']
 m.sft=True
 for row in (next(r for r in rows if r[2]),max(rows,key=lambda r:len(r[0]))):
    for chunk in pieces(row):
        loss,gn=step(batch([chunk]),2,1e-5,check=True)
        if chunk[2]:assert m.patch.weight.grad.norm()>0
        print('sft test',len(chunk[0]),loss,gn)
 Path('tested').touch()
def pieces(row):
 ids,y,pics=row
 for stop in range(0,len(ids)-1,8192):
    start=max(0,stop-512)
    end=stop+8193
    a=ids[start:end]
    b=[-100]*(stop-start)+y[stop:end]
    if any(v!=-100 for v in b[1:]):
        yield a,b,pics if 9 in a else []
def pretrain(begin):
 n,get=stream(('code','text'))
 nv,val=stream('validation')
 print('tokens',n,'val',nv)
 assert n>5_000_000_000 and nv>8192
 rng=random.Random(32)
 images=[r for r in map(json.loads,open('manifests/image_index.jsonl')) if (r.get('ocr_text') or r.get('caption') or '').strip()]
 rng.shuffle(images)
 print('paired',len(images))
 assert len(images)>=69000
 # Each shuffled unit holds eight consecutive 2048-token sequences or two 8192-token sequences.
 unit=16384
 plan=list(range((n-1)//unit))
 # Keep contiguous pairs for occasional 32K batches in the final 5%.
 long_count=len(plan)//200
 chosen=set(rng.sample(range(len(plan)//2),long_count))
 singles=[j for j in plan if j//2 not in chosen]
 rng.shuffle(singles)
 plan=singles[:int(len(singles)*.95)]
 end=singles[len(plan):]+[-(2*j+1) for j in sorted(chosen)]
 rng.shuffle(end)
 plan+=end
 count=len(plan)
 pool=ThreadPoolExecutor(1)
 def load(j):
    from varvision import packed
    pairs=[vision(r) for r in images[j:j+8]]
    sizes=[len(x)-1 for x,_,_ in pairs]
    dense=((max(sizes)+127)//128)*128*len(pairs)
    aligned=((sum(sizes)+127)//128)*128
    if max(sizes)>512 and aligned<=.70*dense:
        return packed(pairs)
    return batch(pairs)
 def boundary(i):return (i*((len(images)+7)//8)//count)*8
 pos=boundary(begin)
 future=pool.submit(load,pos) if pos<len(images) else None
 start=time.time()
 for i in range(begin,count):
    lr=schedule(i,count,.00035)
    if boundary(i+1)>pos:
        data=future.result()
        pos+=8
        future=pool.submit(load,pos) if pos<len(images) else None
        vl,_=step(data,2,lr)
        if len(data)==4:print("packed vision",pos,data[0].numel(),vl)
        if i<100 or pos%512==0:print('vision',pos,vl)
        del data
    loops=3 if i%20==19 else 2 if i%4==3 else 1
    b=2 if i>=count*.85 and i%4==2 else 8
    skip=()
    if i<count*.90 and i%20!=19:
        skip=random.Random(i+196).sample([2,3,5,6,7,9,10,11,13,14,15,17],4)
    if plan[i]<0:
        loss,gn=step(get((-plan[i]-1)*unit,unit*2,1),2,lr,check=True)
    else:
        loss,gn=step(get(plan[i]*unit,unit,b),loops,lr,skip)
    if i%100==0 or i<5:print(time.ctime(),'PT',i+1,count,loss,gn,lr,int((i+1-begin)*unit/(time.time()-start)))
    if i%5000==4999 or i==count-1:
        print('validation',i,score(val(j*((nv-1)//16),8192,4) for j in range(min(16,(nv-1)//8192))))
    if time.monotonic()-saved>=300 or i==50:save('pt',i+1)
 pool.shutdown()
 check_snapshot(True)
 assert pos>=len(images)
 left=(n-1)%unit
 if left:step(get(n-1-left,left,1),1,.000035,check=True)
 torch.save(m.state_dict(),'pretrain.pt')
 opt.state.clear()
 save('sft',0)
def sft(begin,best):
 m.sft=True
 for block in m.blocks:block.drop.p=.05
 rows=chat()
 samples=[x for row in rows['train'] for x in pieces(row)]
 valid=[x for row in rows['val'] for x in pieces(row)]
 n=len(samples)
 for epoch in range(begin//n,2):
    order=list(samples)
    random.Random(epoch+32).shuffle(order)
    if not math.isfinite(best):
        best=score(batch([r]) for r in valid)
        print('initial sft val',best)
    for j,row in enumerate(order):
        i=epoch*n+j
        if i<begin:continue
        loss,gn=step(batch([row]),2,schedule(i,2*n,1e-5),check=len(row[0])>8705)
        if j%50==0:print('SFT',epoch+1,j,n,loss,gn)
        if time.monotonic()-saved>=300 and j+1<n:save('sft',i+1,best)
    v=score(batch([r]) for r in valid)
    print('sft val',epoch+1,v)
    if v>=best:break
    best=v
    torch.save(m.state_dict(),'candidate.pt')
    os.replace('candidate.pt','sft-best.pt')
    save('sft',(epoch+1)*n,best)
 save('done',0,best)
 print('done',best)
if __name__=='__main__':
 if '--smoke' in sys.argv:smoke()
 else:
    assert Path('verified').exists() and Path('tested').exists()
    state=restore() if ck.exists() else dict(stage='pt',i=0)
    if state['stage']=='pt':
        pretrain(state['i'])
        state=dict(stage='sft',i=0,best=float('inf'))
    if state['stage']=='sft':sft(state['i'],state['best'])
