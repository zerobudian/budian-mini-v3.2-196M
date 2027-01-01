import sys,json,random
import numpy as np
from pathlib import Path
from PIL import Image,ImageOps
import torch
sys.path.insert(0,'mm-pretrain-345m/budian-mini-v2/tokenizer')
from codec import Codec
codec=Codec()
root=Path('budian-sft-data/sft50k')
def pixels(path):
 with Image.open(path) as im:
    im=ImageOps.pad(ImageOps.exif_transpose(im).convert('RGB'),(256,256),color=(127,127,127))
    return np.asarray(im)
def chat():
 rows={'train':[],'val':[]}
 for r in map(json.loads,(root/'sft.jsonl').open()):
    pics=[root/p for p in r.get('images',[])]
    ids,y=codec.chat(r['messages'],[256]*len(pics))
    assert ids.count(9)==256*len(pics)
    for p in pics:pixels(p)
    if any(i!=-100 for i in y):rows[r['split']].append((ids,y,pics))
 print('SFT',[(k,len(v),max(len(r[0]) for r in v)) for k,v in rows.items()])
 return rows
def vision(r):
 text=(r.get('ocr_text') or r['caption']).strip()
 assert text
 ids=[1,8]+[9]*256+[10]+codec.text(text)[:765]+[2]
 return ids,[-100]*259+ids[259:],[r['path']]
def batch(rows):
 n=((max(len(x) for x,_,_ in rows)-2)//128+1)*128
 ids=np.full((len(rows),n),3,np.int64)
 y=np.full_like(ids,-100)
 imgs=[]
 for i,(a,b,paths) in enumerate(rows):
    ids[i,:len(a)-1]=a[:-1]
    y[i,:len(b)-1]=b[1:]
    imgs.extend(pixels(p) for p in paths)
 assert (ids==9).sum()==256*len(imgs)
 return torch.from_numpy(ids).cuda(),torch.from_numpy(y).cuda(),torch.tensor(np.stack(imgs),device='cuda').permute(0,3,1,2).float()/127.5-1 if imgs else None
def stream(prefix):
 files=sorted(p for p in Path('packed').glob('*.bin') if p.name.startswith(prefix))
 arrays=[np.memmap(p,dtype='<u2',mode='r') for p in files if p.stat().st_size]
 ends=np.cumsum([len(a) for a in arrays])
 def get(offset,n,b):
    i=ends.searchsorted(offset,side='right')
    start=offset-(ends[i-1] if i else 0)
    chunks=[]
    left=n+1
    while left:
        part=arrays[i][start:start+left]
        chunks.append(part)
        left-=len(part)
        i+=1
        start=0
    z=torch.from_numpy(np.concatenate(chunks).astype(np.int64)).cuda()
    return z[:-1].view(b,-1),z[1:].view(b,-1),None
 return int(ends[-1]),get
if __name__=='__main__':
 chat()
