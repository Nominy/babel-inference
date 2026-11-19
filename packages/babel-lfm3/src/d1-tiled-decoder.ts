import * as ort from './ort-webgpu.mjs';
import type {PackedChoices} from './d1-choices';
import {createD1Attention} from './d1-tiled-attention';
interface Stage {name:string;inputs:string[];outputs:string[];ranges:[string,number,number][]}
export interface D1TileSource {
  plan:{version:number;stages:Stage[]}; graph(name:string):Promise<Uint8Array<ArrayBuffer>>;
  weights(offset:number,bytes:number):Promise<Uint8Array<ArrayBuffer>>;
}
export interface D1LayerCheckpoint {layer:number; hidden:Uint16Array<ArrayBuffer>}
export interface D1TileControls {signal?:AbortSignal;progress:(phase:string,done:number,total:number)=>void;
  resume?:D1LayerCheckpoint;save?:(checkpoint:D1LayerCheckpoint)=>Promise<void>;
  operatorSlots?:(layer:number,values:Uint16Array<ArrayBuffer>)=>Promise<void>}
const H=2048,CHUNK=256;
/** Exact token context; only independent projections/MLPs are chunked. Convs carry their
 * seven samples, RoPE uses absolute positions, attention sees the whole set or causal window.
 * Host-staged layer boundaries keep only one weight shard on the GPU, even for long rows. */
export async function runTiledD1(source:D1TileSource,row:PackedChoices,wasmPaths:string,ctrl:D1TileControls,audio?:Float32Array<ArrayBuffer>){
  const n=row.ids.length,groups=Int32Array.from(row.groups);
  if(!n||n>128000||n!==groups.length||!row.slots.length||row.slots.some(s=>s<0||s>=n)||source.plan.version!==1||source.plan.stages.length!==37)throw Error('Invalid D1 tiled plan or row.');
  if((audio?.length??0)!==row.ids.filter(x=>x===125031).length*H)throw Error('D1 audio placeholders and features disagree.');
  const wasm=new URL(wasmPaths,location.href);if(wasm.host!==location.host||wasm.protocol!==location.protocol)throw Error('D1 requires local ORT assets.');
  ort.env.wasm.wasmPaths=wasm.href;ort.env.wasm.numThreads=1;
  const stages=new Map(source.plan.stages.map(s=>[s.name,s]));
  async function withStage<T>(name:string,fn:(s:ort.InferenceSession,stage:Stage)=>Promise<T>){
    ctrl.signal?.throwIfAborted();const stage=stages.get(name);if(!stage)throw Error('Missing stage '+name);
    const graph=await source.graph(name),externalData=[];let bytes=0;const total=stage.ranges.reduce((sum,r)=>sum+r[2],0);ctrl.progress('load '+name,0,total);
    for(const [path,off,size] of stage.ranges){ctrl.signal?.throwIfAborted();const data=await source.weights(off,size);if(data.byteLength!==size)throw Error('Short D1 weight range');externalData.push({path,data});ctrl.progress('load '+name,bytes+=size,total);}
    const s=await ort.InferenceSession.create(graph,{externalData,executionProviders:[{name:'webgpu'}],graphOptimizationLevel:'all'});
    externalData.length=0;try{return await fn(s,stage);}finally{await s.release();}
  }
  const hp=(v:Uint16Array<ArrayBuffer>,dims:number[])=>new ort.Tensor('float16',v,dims);
  const words=(t:ort.Tensor)=>{if(t.type!=='float16')throw Error('Expected FP16 activation');const a=t.data as Uint16Array<ArrayBuffer>;return new Uint16Array(a.buffer,a.byteOffset,a.length);};
  const seq=(start:number,m:number)=>new ort.Tensor('int64',BigInt64Array.from({length:m},(_,i)=>BigInt(start+i)),[1,m]);
  async function chunks(phase:string,fn:(start:number,count:number)=>Promise<void>){for(let i=0;i<n;i+=CHUNK){ctrl.signal?.throwIfAborted();const m=Math.min(n-i,CHUNK);await fn(i,m);ctrl.progress(phase,i+m,n);}}
  if(ctrl.resume&&(!Number.isInteger(ctrl.resume.layer)||ctrl.resume.layer<0||ctrl.resume.layer>24||ctrl.resume.hidden.length!==n*H))throw Error('Invalid D1 layer checkpoint');
  const hidden=ctrl.resume?.hidden??new Uint16Array(n*H);
  if(!ctrl.resume)await withStage('embed',async(s,stage)=>{let audioAt=0;await chunks('embed',async(i,m)=>{
    const ids=row.ids.slice(i,i+m),rows=ids.filter(x=>x===125031).length;
    const empty=new ort.Tensor('float32',new Float32Array(),[0,H]);const a=rows?new ort.Tensor('float32',audio!.subarray(audioAt*H,(audioAt+rows)*H),[rows,H]):empty;audioAt+=rows;
    const feeds={input_ids:new ort.Tensor('int64',BigInt64Array.from(ids,BigInt),[1,m]),image_features:empty,video_features:empty,audio_features:a};const out=await s.run(feeds);const t=out[stage.outputs[0]];hidden.set(words(t),i*H);t.dispose();
  });await ctrl.save?.({layer:0,hidden});});
  const operator=ctrl.operatorSlots?new Uint16Array(row.slots.length*H):null;
  const traceTile=(layer:number,start:number,count:number)=>operator && row.slots.some(p=>p>=start&&p<start+count)
    ? `/model/layers.${layer}/Add_1/output_0` : undefined;
  function captureOperator(t:ort.Tensor,start:number,count:number){
    try{const data=words(t);row.slots.forEach((p,j)=>{if(p>=start&&p<start+count)operator!.set(data.subarray((p-start)*H,(p-start+1)*H),j*H);});}
    finally{t.dispose();}
  }
  for(let layer=ctrl.resume?.layer??0;layer<24;layer++){
    if(stages.has(`conv-${layer}`))await withStage(`conv-${layer}`,async(s,stage)=>{
      let cache=new Uint16Array(H*7);await chunks(stage.name,async(i,m)=>{const tap=traceTile(layer,i,m);
        const feeds={[stage.inputs[0]]:hp(hidden.subarray(i*H,(i+m)*H),[1,m,H]),[stage.inputs[1]]:hp(cache,[1,H,7])};
        const out=await s.run(feeds,tap?stage.outputs:stage.outputs.slice(0,2));
        if(tap)captureOperator(out[tap],i,m);
        const y=out[stage.outputs[0]],c=out[stage.outputs[1]];hidden.set(words(y),i*H);cache.set(words(c));y.dispose();c.dispose();});});
    else{
      const q=new Uint16Array(n*H),k=new Uint16Array(n*512),v=new Uint16Array(n*512),gate=new Uint16Array(n*16);
      const sliding=stages.has(`sliding-${layer}`),kind=sliding?'sliding':'set';
      const ctx=await withStage(`qkv-${layer}`,async(s,stage)=>{await chunks(stage.name,async(i,m)=>{
        const out=await s.run({[stage.inputs[0]]:hp(hidden.subarray(i*H,(i+m)*H),[1,m,H]),position_ids:seq(i,m)});
        const arrays=[q,k,v,gate],widths=[H,512,512,16];stage.outputs.forEach((o,j)=>{arrays[j].set(words(out[o]),i*widths[j]);out[o].dispose();});});
        // Native ORT owns this device only until the last session releases it.
        const attend=await createD1Attention(await ort.env.webgpu.device as GPUDevice);
        return attend(q,k,v,groups,sliding,(done,total)=>ctrl.progress(`attention-${layer}`,done,total),ctrl.signal);
      });
      await withStage(`${kind}-${layer}`,async(s,stage)=>{await chunks(stage.name,async(i,m)=>{
        const tap=traceTile(layer,i,m),feeds={[stage.inputs[0]]:hp(hidden.subarray(i*H,(i+m)*H),[1,m,H]),[stage.inputs[1]]:hp(ctx.subarray(i*H,(i+m)*H),[1,m,H]),[stage.inputs[2]]:hp(gate.subarray(i*16,(i+m)*16),[1,m,16])};
        const out=await s.run(feeds,tap?stage.outputs:[stage.outputs[0]]);
        if(tap)captureOperator(out[tap],i,m);
        const y=out[stage.outputs[0]];hidden.set(words(y),i*H);y.dispose();});});
    }
    if(operator)await ctrl.operatorSlots!(layer,operator);
    await ctrl.save?.({layer:layer+1,hidden});
  }
  return withStage('head',async(s,stage)=>{const slots=new Uint16Array(row.slots.length*H);row.slots.forEach((p,i)=>slots.set(hidden.subarray(p*H,(p+1)*H),i*H));
    const out=await s.run({[stage.inputs[0]]:hp(slots,[1,row.slots.length,H]),slot_positions:new ort.Tensor('int64',BigInt64Array.from(row.slots,(_,i)=>BigInt(i)),[row.slots.length])});
    const logits=out.logits;if(logits.type!=='float32')throw Error('Unexpected D1 head output type');const values=logits.data as Float32Array;logits.dispose();return values;});
}
