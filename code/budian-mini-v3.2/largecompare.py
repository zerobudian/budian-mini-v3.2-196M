import torch,time,random,json
from join import setup
from varvision import install,packed,Net
from data import vision,batch
torch.cuda.set_per_process_memory_fraction(.34)
torch.set_num_threads(2)
setup(False)
install()
m=Net().cuda()
m.fused_embedding=True
m.load_state_dict(torch.load('last.pt',map_location='cpu',mmap=True,weights_only=True)['model'])
rows=[r for r in map(json.loads,open('manifests/image_index.jsonl')) if (r.get('ocr_text') or r.get('caption') or '').strip()]
random.Random(32).shuffle(rows)
for j in range(0,192,8):
 items=[vision(r) for r in rows[j:j+8]]
 if max(len(r[0]) for r in items)<=513:continue
 data=batch(items),packed(items)
 def step(d):
    m.zero_grad(set_to_none=True)
    with torch.autocast('cuda',torch.bfloat16):loss=m(*d,loops=2)
    loss.backward()
    return loss.item(),m.patch.weight.grad.clone()
 def timed(d):
    step(d)
    start=time.monotonic()
    for _ in range(3):loss,g=step(d)
    return loss,g,(time.monotonic()-start)/3
 a,g,t0=timed(data[0]);b,h,t1=timed(data[1])
 print(data[0][0].numel(),data[1][0].numel(),a,b,((g-h).norm()/g.norm()).item(),t0,t1)
