"""Summarize server wall time by 100-step intervals without counting resumed steps twice."""
import statistics,time,sys
from pathlib import Path
records=[]
epoch=0
for line in Path('train.log').read_text().splitlines():
 f=line.split()
 if len(f)==12 and f[5]=='PT':
    t=time.mktime(time.strptime(' '.join(f[:5]),'%a %b %d %H:%M:%S %Y'))
    k=int(f[6])
    if records and k<=records[-1][1]:epoch+=1
    records.append((epoch,k,t))
def summarize(lo,hi):
 pts=[(k,t) for _,k,t in records if lo<=k<=hi]
 if len(pts)<2:return
 steps=[(k-i,t-s) for (i,s),(k,t) in zip(pts,pts[1:]) if k>i and t>s]
 print(pts[0][0],pts[-1][0],round(sum(n for n,_ in steps)*16384/sum(t for _,t in steps)), 'tokens/s','median',statistics.median(t for _,t in steps),'s/100 steps')
summarize(17301,19301)
summarize(19501,20301)
summarize(20501,999999)
summarize(19501,999999)
print('last',records[-1][1], 'remaining updates',462459-records[-1][1])
