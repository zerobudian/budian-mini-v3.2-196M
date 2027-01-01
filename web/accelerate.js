// Called inside the inference worker. Leave attention and KV on the CPU.
async function accelerate(mode,W,cpu,report){
 const head='emb',weights=n=>{
  const q=W[n+'.weight'],s=q.scale
  return {q,s,rows:s.length,four:q.four,cols:q.length*(q.four?2:1)/s.length}
 }
 const x=Float32Array.from({length:768},(_,i)=>Math.sin(i)*.1)
 const timed=async fn=>{
  const t=performance.now()
  for(let i=0;i<3;i++)await fn()
  return (performance.now()-t)/3
 }
 async function gpu(){
  const adapter=await navigator.gpu?.requestAdapter()
  if(!adapter||/swiftshader|llvmpipe/i.test(adapter.info?.description||'')||adapter.info?.isFallbackAdapter||adapter.isFallbackAdapter)throw Error('没有可用的硬件 WebGPU 适配器')
  const d=await adapter.requestDevice(),U=GPUBufferUsage,bytes=40960*4
  const buffer=(size,usage)=>d.createBuffer({size,usage})
  const input=buffer(bytes,U.STORAGE|U.COPY_DST),out=buffer(bytes,U.STORAGE|U.COPY_SRC)
  const read=buffer(bytes,U.MAP_READ|U.COPY_DST)
  const bits=weights(head).four?4:8
  const module=d.createShaderModule({code:`
   @group(0) @binding(0) var<storage,read> q:array<u32>;
   @group(0) @binding(1) var<storage,read> scales:array<f32>;
   @group(0) @binding(2) var<storage,read> x:array<f32>;
   @group(0) @binding(3) var<storage,read_write> y:array<f32>;
   var<workgroup> partial:array<f32,64>;
   @compute @workgroup_size(64)
   fn main(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
    let row=group.x;
    let cols=arrayLength(&x);
    var sum=0.0;
    for(var i=lane;i<cols;i+=64u){
     let j=row*cols+i;
     let b=q[j/${32/bits}u]>>((j%${32/bits}u)*${bits}u);
     let v=${bits===4?'bitcast<i32>(b<<28u)>>28u':'bitcast<i32>(b<<24u)>>24u'};
     sum+=f32(v)*x[i]*scales[row];
    }
    partial[lane]=sum;
    workgroupBarrier();
    for(var step=32u;step>0u;step/=2u){
     if(lane<step){partial[lane]+=partial[lane+step];}
     workgroupBarrier();
    }
    if(lane==0u){y[row]=partial[0];}
   }`})
  d.addEventListener('uncapturederror',()=>{failed=true});let failed=false;d.lost.then(()=>{failed=true})
  const pipeline=await d.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'main'}})
  const groups=new Map()
  function upload(a){
   const b=buffer(a.byteLength,U.STORAGE|U.COPY_DST)
   d.queue.writeBuffer(b,0,a);return b
  }
  return {label:'WebGPU + CPU',close:()=>d.destroy(),async run(name,a){
   if(failed)throw Error('GPU 设备不可用')
   const w=weights(name)
   if(w.rows*w.cols<1000000)return cpu(name,a)
   if(!groups.has(name)){
    const entries=[upload(w.q),upload(w.s),input,out].map((buffer,binding)=>({binding,resource:{buffer}}))
    entries[2].resource.size=w.cols*4
    groups.set(name,d.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries}))
   }
   d.queue.writeBuffer(input,0,a)
   const cmd=d.createCommandEncoder(),pass=cmd.beginComputePass()
   pass.setPipeline(pipeline);pass.setBindGroup(0,groups.get(name));pass.dispatchWorkgroups(w.rows);pass.end()
   const size=w.rows*4
   cmd.copyBufferToBuffer(out,0,read,0,size);d.queue.submit([cmd.finish()])
   await read.mapAsync(GPUMapMode.READ,0,size)
   try{if(failed)throw Error("GPU 运行失败");return new Float32Array(read.getMappedRange(0,size)).slice()}finally{read.unmap()}
  }}
 }
 async function npu(){
  if(weights(head).four)throw Error('此 WebNN 路径不支持压缩 INT4')
  if(!navigator.ml||!self.MLGraphBuilder)throw Error('此浏览器没有开放 WebNN')
  let requested=false
  const ctx=await navigator.ml.createContext({get deviceType(){requested=true;return 'npu'}})
  if(!requested){ctx.destroy?.();throw Error('WebNN 不支持指定 NPU')}
  // Only expand the shared output matrix, to bound additional memory.
  const {rows,cols,q,s,four}=weights(head),values=new Float32Array(rows*cols)
  for(let i=0;i<values.length;i++)values[i]=(four?((q[i>>1]>>((i&1)*4))&15)-8:q[i])*s[Math.floor(i/cols)]
  const b=new MLGraphBuilder(ctx),desc=n=>({dataType:'float32',shape:[1,n]})
  const a=b.input('x',desc(cols)),w=b.constant({dataType:'float32',shape:[rows,cols]},values)
  const graph=await b.build({y:b.gemm(a,w,{bTranspose:true})})
  const input=await ctx.createTensor({...desc(cols),writable:true})
  const out=await ctx.createTensor({...desc(rows),readable:true})
  return {label:'WebNN 输出层（请求 NPU）+ CPU',close:()=>ctx.destroy?.(),async run(name,v){
   if(name!==head)return cpu(name,v)
   ctx.writeTensor(input,v);ctx.dispatch(graph,{x:input},{y:out})
   return new Float32Array(await ctx.readTensor(out))
  }}
 }
 const fallback=why=>{report('CPU',why);return cpu}
 if(mode==='cpu')return fallback('')
 let best,ms=Infinity,why=[]
 function exact(name,v){
  const {q,s,rows,cols}=weights(name)
  return Float32Array.from({length:rows},(_,i)=>{
   let a=0
   for(let j=0;j<cols;j++)a+=v[j]*(q.four?(q[(i*cols+j)>>1]<<((j&1)?24:28))>>28:q[i*cols+j])
   return a*s[i]
  })
 }
 const ref=exact(head,x)
 if(mode==='auto')ms=await timed(()=>cpu(head,x))
 for(const [key,init] of Object.entries({gpu,npu})){
  if(mode!=='auto'&&key!==mode)continue
  let dev
  try{
   let expired=false,timer
   try{dev=await Promise.race([init().then(v=>{if(expired)v.close();return v}),new Promise((_,reject)=>{timer=setTimeout(()=>{expired=true;reject(Error('初始化超时'))},12000)})])}finally{clearTimeout(timer)}
   const check=async(name,v,expected)=>{
    const y=await dev.run(name,v)
    if(y.length!==expected.length||y.some((n,i)=>!Number.isFinite(n)||Math.abs(n-expected[i])>.002*(1+Math.abs(expected[i]))))throw Error('数值校验失败')
   }
   await check(head,x,ref)
   if(key==='gpu'){
    const up='blocks.0.up',down='blocks.0.down',v=new Float32Array(weights(down).cols).fill(.01)
    await check(up,x,exact(up,x));await check(down,v,exact(down,v))
    if(mode==='auto'){
     const gpuTime=await timed(async()=>{await dev.run(up,x);await dev.run(down,v)})
     const cpuTime=await timed(()=>{cpu(up,x);cpu(down,v)})
     if(gpuTime>=cpuTime){
      const run=dev.run.bind(dev)
      dev.run=(name,a)=>name===head?run(name,a):cpu(name,a)
      dev.label='WebGPU 输出层 + CPU'
     }
    }
   }
   const t=await timed(()=>dev.run(head,x))
   if(t<ms){best?.close();best=dev;ms=t}
   else{dev.close();why.push('已有后端测速更快')}
  }catch(e){dev?.close();why.push(key.toUpperCase()+' · '+e.message)}
 }
 if(!best)return fallback(why.join('；'))
 report(best.label,'')
 return async(name,v)=>{
  if(best)try{return await best.run(name,v)}catch(e){
   best.close();best=null;fallback('加速中断，已切回 CPU · '+e.message)
  }
  return cpu(name,v)
 }
}
