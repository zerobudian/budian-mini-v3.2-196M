from tunedlt import *
torch.cuda.set_per_process_memory_fraction(.12)
for d,h in choices:
 x=torch.randn(8,2048,d,device='cuda',dtype=torch.bfloat16,requires_grad=True)
 w=torch.randn(h,d,device='cuda',dtype=torch.bfloat16,requires_grad=True)
 g=torch.randn(8,2048,h,device='cuda',dtype=torch.bfloat16)
 def evaluate(y):return [y.detach(),*torch.autograd.grad(y,[x,w],g)]
 ref=evaluate(torch.nn.functional.linear(x,w))
 test=evaluate(Lt.apply(x,w))
 print(d,h,[torch.equal(u,v) for u,v in zip(ref,test)])
 assert all(torch.equal(u,v) for u,v in zip(ref,test))
 del x,w,g,ref,test
print('PASS')
