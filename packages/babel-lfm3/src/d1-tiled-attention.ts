/// <reference types="@webgpu/types" />
// Pin-specific D1: Q [S,16,128], K/V [S,4,128], post-RoPE FP16. Each workgroup reads
// one query/head x 64 keys. The second kernel combines unnormalized partials by log-sum-exp.
// No score matrix, no replicated KV, no dense set mask. Dispatches retire between query tiles.
const BLOCK=64, HEADS=16, WIDTH=128, STRIDE=130;
const common=`enable f16;
struct Params { length:u32, start:u32, blocks:u32, sliding:u32 };
@group(0) @binding(0) var<uniform> p:Params;
`;
const partial=common+`
@group(0) @binding(1) var<storage, read> q:array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> k:array<vec4<f16>>;
@group(0) @binding(3) var<storage, read> v:array<f16>;
@group(0) @binding(4) var<storage, read> groups:array<i32>;
@group(0) @binding(5) var<storage, read_write> partials:array<f32>;
var<workgroup> query:array<vec4<f32>,32>;
var<workgroup> scores:array<f32,64>;
var<workgroup> peak:f32;
@compute @workgroup_size(128) fn main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){
 let qi=p.start+g.y;let head=g.z;let kv=head/4u;
 let first=select(0u,qi-min(qi,255u),p.sliding!=0u)+g.x*64u;
 let end=select(p.length,qi+1u,p.sliding!=0u);
 if(lane<32u){query[lane]=vec4<f32>(q[(g.y*16u+head)*32u+lane]);}
 workgroupBarrier();
 if(lane<64u){let j=first+lane;var score=-1e30;
   if(j<end && (p.sliding!=0u || groups[qi]==-1 || groups[j]==-1 || groups[j]==groups[qi])){
     var acc=vec4<f32>(0.0);let base=(j*4u+kv)*32u;
     for(var d=0u;d<32u;d++){acc=fma(query[d],vec4<f32>(k[base+d]),acc);}score=dot(acc,vec4<f32>(0.08838834764831845));
   } scores[lane]=score;
 }
 workgroupBarrier();if(lane==0u){var m=-1e30;for(var j=0u;j<64u;j++){m=max(m,scores[j]);}peak=m;}
 workgroupBarrier();if(lane<64u){let s=scores[lane];scores[lane]=select(exp(s-peak),0.0,s<=-1e30);}
 workgroupBarrier();
 let off=((g.y*16u+head)*p.blocks+g.x)*130u;
 var val=0.0;for(var j=0u;j<64u && first+j<end;j++){val=fma(scores[j],f32(v[((first+j)*4u+kv)*128u+lane]),val);}
 partials[off+lane]=val;
 if(lane==0u){var z=0.0;for(var j=0u;j<64u;j++){z+=scores[j];}partials[off+128u]=peak;partials[off+129u]=z;}
}`;
const merge=common+`
@group(0) @binding(1) var<storage,read> partials:array<f32>;
@group(0) @binding(2) var<storage,read_write> result:array<f16>;
var<workgroup> peak:f32;
@compute @workgroup_size(128) fn main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) d:u32){
 let row=g.x*16u+g.y;let base=row*p.blocks*130u;
 if(d==0u){var m=-1e30;for(var b=0u;b<p.blocks;b++){m=max(m,partials[base+b*130u+128u]);}peak=m;}
 workgroupBarrier();var value=0.0;var z=0.0;
 for(var b=0u;b<p.blocks;b++){let i=base+b*130u;let w=exp(partials[i+128u]-peak);value=fma(w,partials[i+d],value);z=fma(w,partials[i+129u],z);}
 result[row*128u+d]=f16(value/z);
}`;
export async function createD1Attention(device:GPUDevice){
  if(!device.features.has('shader-f16'))throw Error('D1 tiled attention needs shader-f16.');
  const [first,last]=await Promise.all([partial,merge].map(code=>device.createComputePipelineAsync({layout:'auto',compute:{module:device.createShaderModule({code}),entryPoint:'main'}})));
  return async function attend(q:Uint16Array<ArrayBuffer>,k:Uint16Array<ArrayBuffer>,v:Uint16Array<ArrayBuffer>,groups:Int32Array<ArrayBuffer>,sliding:boolean,progress:(done:number,total:number)=>void,signal?:AbortSignal){
    const n=groups.length,blocks=Math.ceil((sliding?Math.min(n,256):n)/BLOCK);
    if(!n||n>128000||q.length!==n*2048||k.length!==n*512||v.length!==k.length)throw Error('Invalid packed D1 Q/K/V geometry.');
    const perQuery=HEADS*blocks*STRIDE*4,rows=Math.min(n,64,Math.floor((32*1024*1024)/perQuery));
    const owned:GPUBuffer[]=[];
    const alloc=(size:number,usage:number)=>{if(size>device.limits.maxBufferSize||(usage&GPUBufferUsage.STORAGE)&&size>device.limits.maxStorageBufferBindingSize)throw Error('D1 exceeds adapter buffer limit.');const b=device.createBuffer({size,usage});owned.push(b);return b;};
    const read=GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST;
    try{
      const params=alloc(16,GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST),qb=alloc(rows*4096,read),kb=alloc(k.byteLength,read),vb=alloc(v.byteLength,read),gb=alloc(groups.byteLength,read);
      const tmp=alloc(rows*perQuery,GPUBufferUsage.STORAGE),out=alloc(rows*4096,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC),host=alloc(rows*4096,GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST);
      const bind=(pipeline:GPUComputePipeline,buffers:GPUBuffer[])=>device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:buffers.map((buffer,binding)=>({binding,resource:{buffer}}))});
      const f=bind(first,[params,qb,kb,vb,gb,tmp]),l=bind(last,[params,tmp,out]);device.queue.writeBuffer(kb,0,k);device.queue.writeBuffer(vb,0,v);device.queue.writeBuffer(gb,0,groups);
      const result=new Uint16Array(q.length);
      for(let start=0;start<n;start+=rows){signal?.throwIfAborted();const count=Math.min(n-start,rows);
        device.queue.writeBuffer(params,0,Uint32Array.of(n,start,blocks,Number(sliding)));device.queue.writeBuffer(qb,0,q.subarray(start*2048,(start+count)*2048));
        const enc=device.createCommandEncoder();const pass=enc.beginComputePass();pass.setPipeline(first);pass.setBindGroup(0,f);pass.dispatchWorkgroups(blocks,count,HEADS);pass.setPipeline(last);pass.setBindGroup(0,l);pass.dispatchWorkgroups(count,HEADS);pass.end();
        const bytes=count*HEADS*WIDTH*2;enc.copyBufferToBuffer(out,0,host,0,bytes);device.queue.submit([enc.finish()]);await host.mapAsync(GPUMapMode.READ,0,bytes);
        try{result.set(new Uint16Array(host.getMappedRange(0,bytes)),start*2048);}finally{host.unmap();}progress(start+count,n);
      }
      return result;
    }finally{for(const b of owned)b.destroy();}
  };
}
