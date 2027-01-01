import torch,ctypes as ct
lib=ct.CDLL('./lt.so')
P=ct.c_void_p
lib.init.argtypes=[ct.POINTER(P)]+[ct.c_int]*5
lib.run.argtypes=[P,ct.c_int]+[P]*5
lib.release.argtypes=[P]
def test(m,n,k,ta,tb):
 p=P()
 count=lib.init(ct.byref(p),m,n,k,ta,tb)
 if count<1:print('none',count);return
 a=torch.randn((k,m) if ta else (m,k),device='cuda',dtype=torch.bfloat16)
 b=torch.randn((n,k) if tb else (k,n),device='cuda',dtype=torch.bfloat16)
 x=a.T if ta else a
 y=b.T if tb else b
 ref=x@y
 z=torch.empty_like(ref)
 args=(x.data_ptr(),y.data_ptr(),z.data_ptr(),buf.data_ptr(),torch.cuda.current_stream().cuda_stream)
 def bench(i):
    def call():
        if i<0:torch.mm(x,y,out=z);return 0
        return lib.run(p,i,*args)
    if call():return float('inf')
    for e in events[:-1]:e.record();call()
    events[-1].record()
    events[-1].synchronize()
    return sorted(q.elapsed_time(r) for q,r in zip(events,events[1:]))[len(events)//2]
 scores=[(bench(i),i) for i in range(min(16,count))]
 best=min(scores)[1]
 old=bench(-1)
 new=bench(best)
 diff=(ref-z).norm().float()/ref.norm().float()
 print(m,n,k,ta,tb,count,best,round(old,4),round(new,4),round(100*(1-new/old),1),round(diff.item(),6))
 lib.release(p)
if __name__=='__main__':
 torch.cuda.set_per_process_memory_fraction(.12)
 buf=torch.empty(32<<20,device='cuda',dtype=torch.uint8)
 events=[torch.cuda.Event(enable_timing=True) for _ in range(12)]
 for d,h in [(768,4096),(2048,768),(768,1152),(768,768)]:
    test(16384,h,d,0,1)
    test(16384,d,h,0,0)
    test(h,d,16384,1,0)
