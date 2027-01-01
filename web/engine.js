function budian([vocab,merges],accelerate){
const F=Float32Array,utf=new TextEncoder(),dec=new TextDecoder(),V=[],bytes=[],rev={},rank=new Map()
let r=256
for(let i=0;i<256;i++){
 let c=String.fromCharCode(i>=33&&i<=126||i>=161&&i<=172||i>=174?i:r++)
 bytes.push(c);rev[c]=i
}
for(let k in vocab)V[vocab[k]]=k
merges.forEach(([a,b],i)=>rank.set(a+' '+b,i))
function encode(s){
 const out=[]
 for(const part of s.match(/'(?:s|t|re|ve|m|ll|d)| ?\p{Script=Han}{1,16}|[^\r\n\p{L}\p{N}]?(?:(?!\p{Script=Han})[\p{L}\p{M}])+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/giu)||[]){
  let a=Array.from(utf.encode(part),i=>bytes[i])
  for(;;){
   let best=Infinity,j
   for(let i=1;i<a.length;i++){let n=rank.get(a[i-1]+' '+a[i]);if(n<best){best=n;j=i}}
   if(best===Infinity)break
   a.splice(j-1,2,a[j-1]+a[j])
  }
  for(const c of a)out.push(vocab[c])
 }
 return out
}
function decode(ids){return dec.decode(Uint8Array.from(ids.filter(i=>i>=64).map(i=>V[i]).join(''),c=>rev[c])).replace(/�$/,'')}
let W={},simd,multiply,backend
let weightBits=8
function load(buf){
 let v=new DataView(buf)
 const magic=v.getUint32(0,true)
 weightBits=magic===0x344d3332?4:8
 if(weightBits!==4&&magic!==0x424d3332&&magic!==0x32334d42)throw Error('需要 v3.2 的 sft-int4.bdm')
 const [size,dict]=JSON.parse(dec.decode(new Uint8Array(buf,8,v.getUint32(4,true))))
 if(size!==buf.byteLength)throw Error('模型文件不完整')
 try{
  simd=new WebAssembly.Instance(new WebAssembly.Module(Uint8Array.from(atob(weightBits===4?"AGFzbQEAAAABBwFgA39/fwADAgEABQQBAKgQBwwCA21lbQIAAm12AAAKzgEBywEDA3sCfwF7QYDAACEHA0BBACEG/QwAAAAAAAAAAAAAAAAAAAAAIQgDQCAA/V0DACEDIANBBP1rQQT9bCEEIANBBP1sIQUgBCAF/Q0AEAERAhIDEwQUBRUGFgcXIQMgCCAD/YcBIAb9AAQA/boB/a4BIQggCCAD/YgBIAb9AAQQ/boB/a4BIQggAEEIaiEAIAZBIGohBiAGIAFJDQALIAcgCP0bACAI/RsBaiAI/RsCIAj9GwNqajYCACAHQQRqIQcgAkEBayICDQALCw==":"AGFzbQEAAAABBwFgA39/fwADAgEABQQBAJAcBwwCA21lbQIAAm12AAAKhAEBgQECAn8Be0GAwAAhBANAQQAhA/0MAAAAAAAAAAAAAAAAAAAAACEFA0AgBSAA/QEDACAD/QAEAP26Af2uASEFIABBCGohACADQRBqIQMgAyABSQ0ACyAEIAX9GwAgBf0bAWogBf0bAiAF/RsDamo2AgAgBEEEaiEEIAJBAWsiAg0ACws="),c=>c.charCodeAt(0)))).exports
  new Uint8Array(simd.mem.buffer,196608,buf.byteLength).set(new Uint8Array(buf))
  buf=simd.mem.buffer
 }catch{simd=null}
 for(let [key,[off,shape,q]] of Object.entries(dict)){
  if(simd)off+=196608
  const len=shape.reduce((a,b)=>a*b,1)
  W[key]=q?new Int8Array(buf,off+shape[0]*4,weightBits===4?len/2:len):new F(buf,off,len)
  if(q)W[key].four=weightBits===4
  if(q)W[key].scale=new F(buf,off,shape[0])
 }
 if(W['emb.weight'].length!==(weightBits===4?384:768)*40960||W['P.head.1.bias'].length!==18)throw Error('模型规格不匹配')
}
function nibble(w,j){return (w[j>>1]<<((j&1)?24:28))>>28}
function mm(name,x,bias){
 let w=W[name],b=W[bias],s=w.scale,n=x.length,y=new F(w.length*(w.four?2:1)/n)
 if(s&&simd&&n%16===0&&n<=2048){
  let peak=1e-15
  for(let k=0;k<n;k++)peak=Math.max(peak,Math.abs(x[k]))
  const factor=peak/8000,input=new Int16Array(simd.mem.buffer,0,n),out=new Int32Array(simd.mem.buffer,8192,y.length)
  for(let k=0;k<n;k++)input[k]=Math.round(x[k]/factor)
  simd.mv(w.byteOffset,2*n,y.length)
  for(let k=0;k<y.length;k++)y[k]=out[k]*factor*s[k]+(b?b[k]:0)
  return y
 }
 for(let i=0,j=0;i<y.length;i++){
  let a=0
  for(let k=0;k<n;k++,j++)a+=x[k]*(w.four?nibble(w,j):w[j])
  y[i]=a*(s?s[i]:1)+(b?b[i]:0)
 }
 return y
}
const linear=(p,x)=>mm(p+'.weight',x,p+'.bias')
function norm(x,p,layer=false){
 let w=W[p+'.weight'],b=W[p+'.bias'],a=0,v=0
 if(layer){for(let t of x)a+=t;a/=x.length}
 for(let t of x)v+=(t-a)**2
 let f=1/Math.sqrt(v/x.length+(layer?1e-5:w?1e-6:1.1920929e-7))
 return x.map((t,i)=>(t-a)*f*(w?w[i]:1)+(b?b[i]:0))
}
function add(x,y){for(let i=0;i<x.length;i++)x[i]+=y[i];return x}
const silu=t=>t/(1+Math.exp(-t))
// Expand BF16 by lookup without allocating a decoded history.
const bfValues=new F(65536),bfBits=new Uint32Array(bfValues.buffer)
for(let i=0;i<65536;i++)bfBits[i]=i<<16
function packKV(qkv,m){
 const bits=new Uint32Array(qkv.buffer,qkv.byteOffset+4*m,qkv.length-m)
 const packed=new Uint16Array(bits.length)
 for(let i=0;i<bits.length;i++){
  const u=bits[i]
  // Round to nearest, ties to even. Preserve NaNs.
  packed[i]=(u&0x7fffffff)>0x7f800000?0x7fc0:(u+0x7fff+((u>>>16)&1))>>>16
 }
 return packed
}
// Independent symmetric scale for each K and V head at each position.
function packInt8(qkv,m,D){
 const size=qkv.length-m,groups=size/D
 const buf=new ArrayBuffer(size+4*groups)
 const data=new Int8Array(buf,0,size),scales=new F(buf,size,groups)
 for(let g=0;g<groups;g++){
  const start=g*D
  let peak=0
  for(let i=0;i<D;i++)peak=Math.max(peak,Math.abs(qkv[m+start+i]))
  scales[g]=peak/127
  const factor=peak?127/peak:0
  for(let i=0;i<D;i++)data[start+i]=Math.round(qkv[m+start+i]*factor)
 }
 return {data,scales}
}
let kvMode='int8'
function attention(cache,qkv,H,G,D,win,rotate,full=false,format='fp32'){
 const bf16=format==='bf16',int8=format==='int8' 
 let pos=cache.length-(full?1:0),m=H*D,n=G*D
 if(rotate)for(let h=0;h<m+n;h+=64)for(let i=0;i<32;i++){
  let a=pos*500000**(-i/32),c=Math.cos(a),s=Math.sin(a),j=h+i,u=qkv[j],v=qkv[j+32]
  qkv[j]=u*c-v*s;qkv[j+32]=u*s+v*c
 }
 if(!full)cache.push(int8?packInt8(qkv,m,D):bf16?packKV(qkv,m):qkv.slice(m))
 let y=new F(m),start=Math.max(0,pos-win+1),score=new F(pos+1-start)
 for(let h=0;h<H;h++){
  let a=h*D,b=Math.floor(h*G/H)*D,hi=-Infinity,sum=0
  for(let j=start;j<=pos;j++){
   let z=0,k=cache[j]
   if(int8){
    for(let i=0;i<D;i++)z+=qkv[a+i]*k.data[b+i]
    z*=k.scales[b/D]
   }else if(bf16){for(let i=0;i<D;i++)z+=qkv[a+i]*bfValues[k[b+i]]}
   else for(let i=0;i<D;i++)z+=qkv[a+i]*k[b+i]
   score[j-start]=z/Math.sqrt(D);hi=Math.max(hi,score[j-start])
  }
  for(let j=0;j<score.length;j++)sum+=score[j]=Math.exp(score[j]-hi)
  for(let j=start;j<=pos;j++){
   let z=score[j-start]/sum,k=cache[j]
   if(int8){
    z*=k.scales[G+b/D]
    for(let i=0;i<D;i++)y[a+i]+=z*k.data[n+b+i]
   }else if(bf16){for(let i=0;i<D;i++)y[a+i]+=z*bfValues[k[n+b+i]]}
   else for(let i=0;i<D;i++)y[a+i]+=z*k[n+b+i]
  }
 }
 return y
}
async function block(x,i,cache){
 let p='blocks.'+i+'.',q=linear(p+'qkv',norm(x,p+'n'))
 let y=attention(cache,q,12,3,64,[3,7,11,15,19,23,24].includes(i)?Infinity:1024,true,false,kvMode)
 add(x,linear(p+'o',y.map(silu)))
 let u=await multiply(p+'up',norm(x,p+'m'))
 return add(x,await multiply(p+'down',u.slice(0,2048).map((t,j)=>silu(t)*u[j+2048])))
}
async function vision(src){
 postMessage({status:'正在解码图片…'})
 let image=await createImageBitmap(await (await fetch(src)).blob())
 let c=new OffscreenCanvas(256,256),g=c.getContext('2d',{willReadFrequently:true})
 g.fillStyle='rgb(127,127,127)';g.fillRect(0,0,256,256)
 let f=256/Math.max(image.width,image.height),w=Math.max(1,Math.round(f*image.width)),h=Math.max(1,Math.round(f*image.height))
 g.imageSmoothingQuality='high'
 g.drawImage(image,Math.round((256-w)/2),Math.round((256-h)/2),w,h);image.close()
 let pix=g.getImageData(0,0,256,256).data
 let rows=Array.from({length:256},(_,i)=>{
  let x=new F(768),start=(i>>4)*4096+(i%16)*16
  for(let a=0;a<3;a++)for(let b=0;b<256;b++)x[a*256+b]=pix[4*(start+(b>>4)*256+b%16)+a]/127.5-1
  return add(linear('patch',x),W.pos.subarray(i*320,i*320+320))
 })
 for(let l=0;l<8;l++){
  postMessage({status:'图片编码 '+(l+1)+' / 8'})
  let p='vit.'+l+'.',a=p+'self_attn.',q=rows.map(x=>mm(a+'in_proj_weight',norm(x,p+'norm1',true),a+'in_proj_bias'))
  let cache=q.map(z=>z.slice(320))
  for(let i=0;i<256;i++){
   let x=rows[i]
   add(x,linear(a+'out_proj',attention(cache,q[i],5,1,64,256,false,true)))
   let u=linear(p+'linear1',norm(x,p+'norm2',true))
   add(x,linear(p+'linear2',u.map(t=>.5*t*(1+Math.tanh(.79788456*(t+.044715*t**3))))))
  }
 }
 return rows.map(x=>norm(linear('vit.8',x),'vit.9'))
}
function runner(loops){
 let kv=Array.from({length:40},()=>[])
 const step=async (id,record)=>{
  let e=W['emb.weight'],x=id instanceof F?id.slice():e.four?F.from({length:768},(_,i)=>nibble(e,id*768+i)*e.scale[id]):F.from(e.subarray(id*768,id*768+768),t=>t*e.scale[id])
  for(let i=0;i<18;i++)await block(x,i,kv[i])
  let base=x.slice(),total=new F(768),rem=1
  for(let j=0;j<loops;j++){
   for(let k=0;k<768;k++)x[k]+=.1*(W['steps.weight'][j*768+k]+(j?base[k]:0))
   for(let i=18;i<22;i++)await block(x,i,kv[i+4*j])
   if(record)record.push(x.slice())
   let p=j===loops-1?1:1/(1+Math.exp(-linear('route.2',linear('route.0',norm(x,'')).map(silu))[0]))
   for(let i=0;i<768;i++)total[i]+=x[i]*rem*p
   rem*=1-p
  }
  for(let i=22;i<25;i++)await block(total,i,kv[30+i-22])
  return norm(total,'norm')
 }
 step.trim=n=>{for(const layer of kv)if(layer.length>n)layer.length=n}
 return step
}
const labels='求和|用减法求差|用乘法求积|比较大小|排序数字|判断奇偶性|翻译文本|概括内容|润色表达|创作文本|编写代码|排查故障|制定计划|解释概念|分析原因|推荐选项|日常交流|提取指定信息'.split('|')
function classify(rows){
 let kv=[[],[],[],[]],mean=new F(432)
 for(let i=0;i<16;i++){
  let x=linear('P.inp.1',norm(rows[i],'P.inp.0',true))
  add(x,W['P.pos'].subarray(i*432,(i+1)*432))
  for(let l=0;l<4;l++){
   let p='P.blocks.'+l+'.',a=p+'self_attn.',q=mm(a+'in_proj_weight',norm(x,p+'norm1',true),a+'in_proj_bias')
   add(x,linear(a+'out_proj',attention(kv[l],q,8,8,54,16,false)))
   let u=linear(p+'linear1',norm(x,p+'norm2',true))
   add(x,linear(p+'linear2',u.map(t=>.5*t*(1+Math.tanh(.79788456*(t+.044715*t**3))))))
  }
  add(mean,x)
 }
 let y=linear('P.head.1',norm(mean.map(t=>t/16),'P.head.0',true)),hi=Math.max(...y)
 return y.reduce((s,t)=>s+Math.exp(t-hi),0)>1/.6?'暂时无法确定任务。':'可能需要'+labels[y.indexOf(hi)]+'。'
}
function sample(a,ids,o,thinking=false){
 for(let i of new Set(ids.slice(-96)))a[i]*=a[i]<0?o.penalty:1/o.penalty
 let best=[]
 for(let i=0;i<a.length;i++){
  if(i<64 && (thinking ? i!==22 : i!==7&&i!==2))continue
  if(best.length===o.k&&a[i]<=a[best.at(-1)])continue
  let j=best.length
  while(j&&a[best[j-1]]<a[i])j--
  best.splice(j,0,i);if(best.length>o.k)best.pop()
 }
 if(!o.temp)return best[0]
 let prob=best.map(i=>Math.exp((a[i]-a[best[0]])/o.temp)),target=o.p*prob.reduce((x,y)=>x+y,0),sum=0
 for(let p of prob){sum+=p;if(sum>=target)break}
 let z=Math.random()*sum
 for(let j=0;j<prob.length;j++)if((z-=prob[j])<=0)return best[j]
 return best[0]
}
const expected='c3e368b351d8075393d377f07cf11de4dc61b482d422ca14ae652a777fcfc1c7'
async function getWeights(){
 const base='https://raw.githubusercontent.com/zerobudian/budian-mini-v3.2-196M/116c7eadf58f584dde315ed5c6b8668d44290ce7/part-'
 const all=new Uint8Array(136570380),chunk=8388608
 let store,index=0,done=0
 try{store=await caches.open('budian-'+expected)}catch{}
 async function next(){
  while(index*chunk<all.length){
   const i=index++,url=base+String(i).padStart(2,'0'),size=Math.min(chunk,all.length-i*chunk)
   let data
   try{data=await (await store?.match(url))?.arrayBuffer()}catch{}
   if(data?.byteLength!==size){
    for(let j=0;j<3;j++){
     try{
      const res=await fetch(url,{credentials:'omit',signal:AbortSignal.timeout(120000)})
      if(!res.ok)throw Error()
      data=await res.arrayBuffer()
      if(data.byteLength!==size)throw Error()
      break
     }catch{if(j===2)throw Error('GitHub 下载失败，请刷新重试或在设置导入 sft-int4.bdm')}
    }
    try{await store?.put(url,new Response(data))}catch{}
   }
   all.set(new Uint8Array(data),i*chunk)
   done+=size
   postMessage({progress:'加载 INT4 · '+Math.floor(done*100/all.length)+'%'})
  }
 }
 await Promise.all([next(),next(),next()])
 postMessage({progress:'正在校验模型…'})
 const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',all)),v=>v.toString(16).padStart(2,'0')).join('')
 if(hash!==expected){
  if(store)await caches.delete('budian-'+expected)
  throw Error('权重校验失败，请刷新重试')
 }
 return all.buffer
}

let saved=null
onmessage=async({data:d})=>{
 try{
  if(d.file){
   saved=null
   let f=d.file
   if(f.url){let res=await fetch(f.url);if(!res.ok)throw Error('请在设置中选择 sft-int4.bdm');f=res}
   load(f.github?await getWeights():await f.arrayBuffer())
   multiply=await accelerate(d.mode||'auto',W,linear,(label,why)=>{
    backend=label==='CPU'&&simd?'CPU · WASM SIMD':label
    postMessage({backend,why})
   })
   postMessage({bits:weightBits});return
  }
  let o=d.opt,msg=d.messages,last=msg.at(-1),loops=Math.min(o.loops,{'低':1,'自动':2,'高':3}[last.level]||2)
  kvMode=o.kv==='bf16'?'bf16':'int8'
  if(saved?.loops!==loops||saved?.kvMode!==kvMode)saved=null
  if(saved&&saved.chatId!==d.chatId){
   saved.step.trim(saved.systemEnd)
   saved.ids.length=saved.systemEnd
   saved.pictures.clear()
  }
  let systemEnd=0
  const pictures=new Map()
  let mode=s=>({'低':17,'高':18}[s]||16),ids=[1],lev='自动'
  for(let a of msg){
   if(a.system){ids.push(4,...encode(a.text),7);if(a===msg[0])systemEnd=ids.length;continue}
   if(a.mine){lev=a.level;ids.push(5)
    for(let src of a.images||[]){
     const patches=pictures.get(src)||saved?.pictures.get(src)||await vision(src)
     pictures.set(src,patches)
     ids.push(8,...patches,10)
    }
    ids.push(...encode((a.images?.length?'\n':'')+(a.text||'请描述这张图片。')),7)}
   else ids.push(6,mode(lev),...(a.reasonIds?.length?[11,...a.reasonIds,22]:[]),12,...(a.ids||encode(a.text)),7)
  }
  ids.push(6,mode(lev))
  if(ids.length+2>o.context)throw Error('对话超过设置的窗口，请新建对话或调大窗口')
  async function prefill(seq,fn,stage,record){
   let x
   for(let i=0;i<seq.length;i++){
    if(i%4===0)postMessage({status:stage+' '+(i+1)+' / '+seq.length})
    x=await fn(seq[i],record?.[i])
   }
   return x
  }
  if(o.probe&&last.text&&!last.images?.length){
   let seq=[1,13,...encode(last.text)]
   if(seq.length>1024)throw Error('探针最多读取 1024 个词元，请缩短问题或关闭探针')
   let states=seq.map(()=>[])
   await prefill(seq,runner(loops),'探针分析',states)
   let lines=new Set()
   for(let l=0;l<loops;l++)lines.add(classify(Array.from({length:16},(_,i)=>states[Math.round(2+(seq.length-3)*i/15)][l])))
   postMessage({probe:[...lines].join(' ')})
  }
  // Retain only the common causal prefix. Replay at least one token for logits.
  let hit=0
  while(saved&&hit<ids.length-1&&hit<saved.ids.length&&ids[hit]===saved.ids[hit])hit++
  const step=saved?.step||runner(loops)
  step.trim(hit)
  saved={kvMode,chatId:d.chatId,systemEnd,loops,step,pictures,ids:ids.slice(0,hit)}
  async function fn(id){
   const value=await step(id)
   saved.ids.push(id)
   return value
  }
  let x=await prefill(ids.slice(hit),fn,hit?'已复用 '+hit+' · 新增':'处理输入'),out=[]
  const reasonIds=[],budget=({'低':32,'自动':96,'高':192})[lev]||96
  const started=performance.now()
  const scores=await multiply('emb',x)
  if(ids.length+5<=o.context&&(lev!=='自动'||scores[11]>scores[12])){
   x=await fn(11)
   for(let i=0;i<budget&&saved.ids.length+3<o.context;i++){
    const token=sample(await multiply('emb',x),reasonIds,o,true)
    if(token===22)break
    reasonIds.push(token)
    postMessage({reason:decode(reasonIds),status:'思考中…'})
    x=await fn(token)
   }
   x=await fn(22)
  }
  x=await fn(12)
  while(saved.ids.length<o.context){
   let token=sample(await multiply('emb',x),out,o)
   if(token===2||token===7)break
   out.push(token);postMessage({text:decode(out)})
   x=await fn(token)
  }
  postMessage({text:decode(out),ids:out,contextFull:saved.ids.length>=o.context,reasonIds,backend,speed:((out.length+reasonIds.length)*1000/Math.max(1,performance.now()-started)).toFixed(1),done:true})
 }catch(e){saved=null;postMessage({error:e.message})}
}
}
