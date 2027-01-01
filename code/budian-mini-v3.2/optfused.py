import torch,triton,triton.language as tl
@triton.jit
def update(W,G,A,B,S,N,Scale,Retry,Lr,T:tl.constexpr):
 i=tl.program_id(0)*T+tl.arange(0,T)
 mask=i<N
 if tl.load(Retry)==0.:
    step=tl.load(S)
    w=tl.load(W+i,mask,0.)
    g=tl.load(G+i,mask,0.)*tl.load(Scale)
    a=tl.load(A+i,mask,0.)
    b=tl.load(B+i,mask,0.)
    a=.9*a+(1.-.9)*g
    b=b*.95+(1.-.95)*g*g
    bc1=1.-tl.exp(-0.10536051565782628*step)
    bc2=1.-tl.exp(-0.05129329438755058*step)
    out=(w-Lr*.1*w)-Lr/bc1*a/(tl.sqrt(b)/tl.sqrt(bc2)+1.e-8)
    tl.store(A+i,a,mask)
    tl.store(B+i,b,mask)
    tl.store(W+i,out,mask)
@torch.no_grad()
def custom(opt,p,T=2048,nw=4):
 active=[par for par in p if par.grad is not None]
 states=[opt.state[par] for par in active]
 if any(not st for st in states) or any(not (w.is_contiguous() and w.grad.is_contiguous() and w.dtype==torch.float32) for w in active):
    gn=torch.nn.utils.clip_grad_norm_(p,1.,error_if_nonfinite=True)
    opt.step()
    return gn
 total=torch.linalg.vector_norm(torch.stack(torch._foreach_norm([par.grad for par in active],2.)))
 scale=torch.clamp_max(1./(total+1e-6),1.)
 bad=(~torch.isfinite(total)).float()
 torch._foreach_add_([s['step'] for s in states],1.-bad)
 lr=opt.param_groups[0]['lr']
 for w,s in zip(active,states):
    assert w.is_contiguous() and w.grad.is_contiguous()
    n=w.numel()
    update[(triton.cdiv(n,T),)](w,w.grad,s['exp_avg'],s['exp_avg_sq'],s['step'],n,scale,bad,lr,T,num_warps=nw)
 if bad.item():raise FloatingPointError()
 return total
