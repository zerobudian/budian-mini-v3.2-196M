import torch,time,os,json
from pathlib import Path
torch.set_num_threads(2)
state=torch.load('last.pt',weights_only=True,map_location='cpu',mmap=True)
assert state['stage']=='pt'
weights=state['model']
assert sum(x.numel() for x in weights.values())==196821953
group=state['opt']['param_groups'][0]
assert len(weights)==len(group['params'])
assert state['rng'].numel()>0
for k,w in weights.items():
 assert torch.isfinite(w).all(),k
items=state['opt']['state']
assert len(items)==len(weights)
for (k,w),i in zip(weights.items(),group['params']):
 v=items[i]
 assert v['step'].item()>0,k
 for j in ['exp_avg','exp_avg_sq']:
    assert v[j].shape==w.shape and torch.isfinite(v[j]).all(),(k,j)
print('verified',state['stage'],state['i'],len(weights),len(items),len(state['rng']))
