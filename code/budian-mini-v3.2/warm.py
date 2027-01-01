import os,time,pathlib
root=pathlib.Path('/sys/fs/cgroup')
files=sorted(pathlib.Path('packed').glob('*.bin'))
start=time.monotonic()
buf=bytearray(4<<20)
total=0
os.nice(15)
for i,p in enumerate(files):
 if int((root/'memory.max').read_text())-int((root/'memory.current').read_text())<20<<30:break
 with p.open('rb',buffering=0) as f:
    while n:=f.readinto(buf):
        total+=n
        delay=total/(420*2**20)-(time.monotonic()-start)
        if delay>0:time.sleep(delay)
 if i%200==0:print(i,total)
print('read',total,'expected',sum(p.stat().st_size for p in files),time.monotonic()-start)
