import torch,random,json
from join import setup
from varvision import install,packed,Net
from data import vision,batch
torch.cuda.set_per_process_memory_fraction(.28)
torch.set_num_threads(3)
setup(False)
install()
m=Net().cuda()
m.fused_embedding=True
m.load_state_dict(torch.load('last.pt',map_location='cpu',mmap=True,weights_only=True)['model'])
rows=[r for r in map(json.loads,open('manifests/image_index.jsonl')) if (r.get('ocr_text') or r.get('caption') or '').strip()]
random.Random(32).shuffle(rows)
for j in range(0,1024,8):
 items=[vision(r) for r in rows[j:j+8]]
 if max(len(r[0]) for r in items)>=1024:break
ids,y,img,meta=packed(items)
cu=meta[0]
stop=int(cu[1])
def capture(mod,inputs,out):hidden.append(out.detach().clone())
hidden=[]
hook=m.norm.register_forward_hook(capture)
with torch.autocast('cuda',torch.bfloat16):
 loss=m(ids,y,img,meta,loops=2)
 loss.backward()
assert torch.isfinite(m.patch.weight.grad).all()
changed=ids.clone()
changed[:,:stop]=torch.where(changed[:,:stop]<64,changed[:,:stop],101)
other=img.clone()
other[:1]*=-1
with torch.no_grad(),torch.autocast('cuda',torch.bfloat16):m(changed,y,other,meta,loops=2)
print(cu.tolist(),loss.item(),(hidden[0][:,stop:]-hidden[1][:,stop:]).abs().max().item())
assert torch.equal(hidden[0][:,stop:],hidden[1][:,stop:])
hook.remove()
print('PASS')
