import json,time,random,numpy as np
from data import vision,pixels
rows=[r for r in map(json.loads,open('manifests/image_index.jsonl')) if (r.get('ocr_text') or r.get('caption') or '').strip()]
random.Random(32).shuffle(rows)
t=time.monotonic()
lengths=[len(vision(r)[0])-1 for r in rows]
pad=lambda n:((n+127)//128)*128
base=packed=0
for i in range(0,len(rows),8):
 s=lengths[i:i+8]
 base+=pad(max(s))*len(s)
 packed+=pad(sum(s))
print('rows, useful, padded, packed, savings',len(rows),sum(lengths),base,packed,1-packed/base,time.monotonic()-t)
secs=[]
for i in range(0,192,8):
 t=time.monotonic()
 for r in rows[i:i+8]:pixels(r['path'])
 secs.append(time.monotonic()-t)
print('p50 p95 max',np.percentile(secs,[50,95,100]))
