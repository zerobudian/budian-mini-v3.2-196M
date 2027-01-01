"""Run from repository root with original FP32 checkpoints and web/mini.bdm."""
import torch, numpy as np, json,struct,os
torch.set_num_threads(3)
for base in ['pretrain','sft-best']:
    sd=torch.load('weights/'+base+'.pt',weights_only=True,map_location='cpu')
    assert sum(t.numel() for t in sd.values())==196821953
    dest='weights/'+base+'-bf16.pt'
    torch.save({k:v.bfloat16() for k,v in sd.items()},dest)
    check=torch.load(dest,map_location='cpu',weights_only=True)
    assert all(torch.equal(check[k],v.bfloat16()) for k,v in sd.items())
    del check
    print(dest,flush=True)
    if base=='pretrain': del sd
import hashlib,shutil
with open('web/mini.bdm','rb') as src:
    if hashlib.file_digest(src,'sha256').hexdigest()!='3f5dc577fac78a93c91ad09f042875ece0ea31c872c5deb3f8120cff7b736ab5':
        raise ValueError('Unexpected source model')
shutil.copyfile('web/mini.bdm','web/sft-int8.bdm')
