from join import setup,torch
from model import Net
from optfused import custom
setup(False)
m=Net().cuda()
m.fused_embedding=m.sft=True
for b in m.blocks:b.drop.p=.05
opt=torch.optim.AdamW(m.parameters(),lr=1e-5,betas=(.9,.95),weight_decay=.1,fused=True)
x=torch.randint(64,40960,(1,8704),device='cuda')
x[:,3:259]=9
y=torch.randint(64,40960,x.shape,device='cuda')
img=torch.randn(1,3,256,256,device='cuda')
for i in range(2):
 opt.zero_grad(set_to_none=True)
 with torch.autocast('cuda',torch.bfloat16):loss=m(x,y,img,2)
 loss.backward()
 gn=custom(opt,list(m.parameters()))
 print(loss.item(),gn.item(),torch.cuda.max_memory_allocated()/2**30)
 assert torch.isfinite(loss) and torch.cuda.max_memory_allocated()<24*2**30
print('PASS')
