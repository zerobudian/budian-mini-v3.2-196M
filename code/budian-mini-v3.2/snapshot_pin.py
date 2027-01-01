import os,torch,time
from concurrent.futures import ThreadPoolExecutor
from torch.utils._pytree import tree_map
writer=ThreadPoolExecutor(1)
pending=None
buffers=[]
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
 cursor=0
 def stage(x):
    nonlocal cursor
    if not isinstance(x,torch.Tensor):return x
    if not x.is_cuda:return x.detach().clone()
    if cursor==len(buffers):buffers.append(None)
    out=buffers[cursor]
    if out is None or out.shape!=x.shape or out.dtype!=x.dtype:
        out=torch.empty_like(x,device="cpu",pin_memory=True)
        buffers[cursor]=out
    cursor+=1
    out.copy_(x.detach(),non_blocking=True)
    return out
 frozen=tree_map(stage,state)
 torch.cuda.current_stream().synchronize()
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
 check(True)
 snapshot(state,path)
 state['model'][key].zero_()
 check(True)
 test=torch.load(path,map_location='cpu',weights_only=True)
 assert torch.equal(test['model'][key],ref.cpu())
 for k in test['opt']['state']:
    for j,v in test['opt']['state'][k].items():assert torch.equal(v,state['opt']['state'][k][j].cpu())
 path.unlink()
 print('PASS')
