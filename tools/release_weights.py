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
with open('web/mini.bdm','rb') as src,open('web/sft-int4.bdm','wb') as out:
    magic,length=struct.unpack('<II',src.read(8))
    size,entries=json.loads(src.read(length))
    assert magic==0x424d3332
    out.seek(65536)
    for k,(offset,shape,q) in entries.items():
        entries[k]=[out.tell(),shape,4 if q else False]
        if k.startswith('P.'):
            src.seek(offset)
            out.write(src.read(int(np.prod(shape))*4))
            continue
        a=sd[k].numpy()
        assert list(a.shape)==shape and np.isfinite(a).all()
        if not q:
            out.write(a.tobytes())
            continue
        assert shape[1]%8==0
        scale=np.max(np.abs(a),axis=1)/7
        out.write(scale.astype('<f4').tobytes())
        for i in range(0,len(a),512):
            v=np.rint(a[i:i+512]/np.maximum(scale[i:i+512,None],1e-30)).astype(np.int8).reshape(-1)
            assert v.min()>=-7 and v.max()<=7
            out.write(((v[::2]&15)|(v[1::2]<<4)).tobytes())
    data=json.dumps([out.tell(),entries],separators=(',',':')).encode()
    assert len(data)<65528
    out.seek(0)
    out.write(struct.pack('<II',0x344d3332,len(data))+data)
