import os,sys,json,time,hashlib,multiprocessing as mp
from pathlib import Path
import numpy as np,zstandard
sys.path.insert(0,'mm-pretrain-345m/budian-mini-v2/tokenizer')
from codec import Codec
os.environ['TOKENIZERS_PARALLELISM']='false'
c=Codec()
out=Path('packed')
out.mkdir(exist_ok=True)
def process(item):
 k,p,n,h=item
 src=Path(p)
 if not src.exists() or src.stat().st_size!=n:return False
 if hashlib.file_digest(src.open('rb'),'sha256').hexdigest()!=h:raise ValueError(p)
 if k in ('text','code','validation'):
    dest=out/(k+h+'.bin')
    if not dest.exists():
        with zstandard.open(p,'rt') as f, dest.with_suffix('.tmp').open('wb') as g:
            for l in f:
                r=json.loads(l)
                if k!='validation': assert r['split']=='train'
                ids=c.text(r['text'])
                for i in range(0,len(ids),131069):
                    g.write(np.asarray([1,13]+ids[i:i+131069]+[2],dtype='<u2').tobytes())
        dest.with_suffix('.tmp').replace(dest)
 return True
if __name__=='__main__':
 items=list(map(json.loads, next(Path('mm-pretrain-345m/manifests').glob('freeze*.jsonl')).open()))
 with mp.Pool(19) as pool:
    pending=[]
    while items or pending:
        wait=[]
        for task in pending:
            if task.ready():assert all(task.get())
            else:wait.append(task)
        pending=wait
        ready=[r for r in items if Path(r[1]).exists() and Path(r[1]).stat().st_size==r[2]]
        for j in range(0,len(ready),128):
            pending.append(pool.map_async(process,ready[j:j+128],chunksize=1))
        done={r[1] for r in ready}
        items=[r for r in items if r[1] not in done]
        print(time.ctime(),len(items),'missing',len(pending),'queued',sum(f.stat().st_size for f in out.glob('*.bin'))//2,'tokens',flush=True)
        if items or pending:time.sleep(20)
 Path('verified').touch()
