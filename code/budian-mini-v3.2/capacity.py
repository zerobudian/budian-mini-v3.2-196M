import random,collections,time
from pathlib import Path
logs=Path('train.log').read_text().splitlines()
rows=[a.split() for a in logs if ' PT ' in a and len(a.split())==12]
n=int(next(x.split()[1] for x in logs if x.startswith('tokens ')))
N=n//16384
L=N//200
count=N-L
r=random.Random(32)
a=list(range(69821))
r.shuffle(a)
chosen=set(r.sample(range(N//2),L))
singles=[i for i in range(N) if i//2 not in chosen]
r.shuffle(singles)
j=int(len(singles)*.95)
end=singles[j:]+[-(2*i+1) for i in sorted(chosen)]
r.shuffle(end)
plan=singles[:j]+end
assert len(plan)==int(rows[-1][7])
done=int(rows[-1][6])
def shapes(begin):
 c=collections.Counter()
 for i in range(begin,count):
    long=plan[i]<0
    t=32768 if long else 8192 if i>=count*.85 and i%4==2 else 2048
    loops=2 if long else 3 if i%20==19 else 2 if i%4==3 else 1
    k=14 if not long and i<count*.9 and i%20!=19 else 18
    c[(t,k+4*loops+3,6+loops)]+=32768 if long else 16384
 return c
def cost(c):
 total=0
 for (t,l,g),tok in c.items():
    window=min(t,1024)
    pairs=window-window*(window-1)/(2*t)
    linear=6*(l*(2*768*(768+192)+3*768*2048)+768*40960)
    attention=12*768*(g*(t+1)/2+(l-g)*pairs)
    total+=tok*(linear+attention)
 return total
def clock(row):return time.mktime(time.strptime(' '.join(row[:5]),'%a %b %d %H:%M:%S %Y'))
allwork=shapes(0)
left=shapes(done)
elapsed=clock(rows[-1])-clock(rows[0])
for label,c,secs in [('full',allwork,36000),('remaining',left,36000-elapsed)]:
 print(label,sum(c.values()),'text tok/s needed',int(sum(c.values())/secs),'TF/s needed',round(cost(c)/secs/1e12,2),'hours at rated peak',round(cost(c)/209.5e12/3600,2))
print('current',done,rows[-1][-1],'tokens/s')
print('elapsed hours',round(elapsed/3600,3))
print('recent effective TF/s',round(cost(collections.Counter({(2048,21,7):15,(2048,25,8):4,(2048,33,9):1}))/20*float(rows[-1][-1])/1e12,2))
# Estimate non-32K time using measured useful FLOP/s on the current training interval.
base=collections.Counter({(2048,21,7):15,(2048,25,8):4,(2048,33,9):1})
speed=cost(base)/20*float(rows[-1][-1])
seconds=0
for t in (2048,8192,32768):
 c=collections.Counter({k:v for k,v in left.items() if k[0]==t})
 sec=cost(c)/speed if t!=32768 else (.534+.006)*sum(c.values())/32768
 print('window',t,'steps',sum(c.values())//(32768 if t==32768 else 16384),'hours',round(sec/3600,3))
 seconds+=sec
print('estimated PT hours left at current efficiency',round(seconds/3600,3))
