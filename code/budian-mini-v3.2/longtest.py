from train import *
n,get=stream(('text','code'))
for b in (1,):
 print(step(get(0,32768,b),2,1e-5,check=True),torch.cuda.max_memory_allocated()/1e9)
Path('long-ok').touch()
