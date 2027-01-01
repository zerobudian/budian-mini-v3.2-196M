from train import *
import hashlib
rows=[]
for row in json.load(open('probe.json')):
 row['path']='probe/'+row['path']
 assert hashlib.sha256(Path(row['path']).read_bytes()).hexdigest()==row['sha256']
 rows.append(vision(row))
x,y,v=batch(rows)
print('paired',x.shape,v.shape,(y!=-100).sum().item())
for i in range(3):
 print(step((x,y,v),2,1e-5))
 assert m.patch.weight.grad.norm()>0 and m.route[0].weight.grad.norm()>0
size,get=stream(('code','text'))
for skip in [(),(2,6,10,14)]:
 for j in range(24):
    if j==4:start=time.time()
    loss,gn=step(get(j*16384,16384,8),1,1e-5,skip)
 print('layers',18-len(skip),327680/(time.time()-start))
Path('paired-ok').touch()
