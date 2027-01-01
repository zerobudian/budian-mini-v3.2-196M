import time,random,torch,numpy as np
from data import stream
n,get=stream(('text','code'))
r=random.Random(245)
idx=[r.randrange(n//16384)*16384 for _ in range(3000)]
torch.set_num_threads(2)
for run in range(2):
    timings=[]
    for i in idx:
        t=time.perf_counter_ns()
        x=get(i,16384,8)
        timings.append((time.perf_counter_ns()-t)/1e6)
    print(run,np.mean(timings),np.percentile(timings,[50,95,99]))
