from join import setup,torch
from model import Net
from data import stream
setup(False)
torch.cuda.set_per_process_memory_fraction(.23)
m=Net().cuda()
m.load_state_dict(torch.load('last.pt',weights_only=True,map_location='cpu',mmap=True)['model'])
n,get=stream(('code','text'))
for k in [1,2]:
 data=get(k*12345,2048,1)
 for fused in [False,True]:
    m.zero_grad(set_to_none=True)
    m.fused_embedding=fused
    with torch.autocast('cuda',torch.bfloat16):loss=m(*data,loops=k)
    loss.backward()
    grad=m.emb.weight.grad
    if not fused:base=loss.item();ref=grad
    else:
        diff=((ref-grad).norm()/ref.norm()).item()
        print(k,base,loss.item(),diff)
        assert loss.item()==base and diff<.003
print('PASS')
