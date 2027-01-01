import os,torch,time
from concurrent.futures import ThreadPoolExecutor
from torch.utils._pytree import tree_map
writer=ThreadPoolExecutor(1)
pending=None
def check(wait=False):
 global pending
 if pending and (wait or pending.done()):
    pending.result()
    pending=None
def write(state,path):
 tmp=path.with_suffix('.pending')
 torch.save(state,tmp)
 os.replace(tmp,path)
 print(time.ctime(),'checkpoint',state['stage'],state['i'],flush=True)
def snapshot(state,path):
 global pending
 check(True)
 start=time.monotonic()
 frozen=tree_map(lambda x:x.detach().to('cpu',copy=True) if isinstance(x,torch.Tensor) else x,state)
 pending=writer.submit(write,frozen,path)
 if state['stage']!='pt':check(True)
 else:print('snapshot pause',round(time.monotonic()-start,3))
if __name__=='__main__':
 from pathlib import Path
 torch.set_num_threads(3)
 path=Path('snapshot-test.pt')
 state=torch.load('last.pt',map_location='cuda',weights_only=True)
 key=next(iter(state['model']))
 ref=state['model'][key].clone()
 state['model'][key]=ref.clone()
 snapshot(state,path)
 state['model'][key].zero_()
 check(True)
 test=torch.load(path,map_location='cpu',weights_only=True)
 assert torch.equal(test['model'][key],ref.cpu())
 for k in test['opt']['state']:
    for j,v in test['opt']['state'][k].items():assert torch.equal(v,state['opt']['state'][k][j].cpu())
 path.unlink()
 print('PASS')
