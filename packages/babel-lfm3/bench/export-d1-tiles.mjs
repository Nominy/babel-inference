// Extract fixed-weight subgraphs of the pinned decoder. No weight data copied to disk.
// Each subgraph names its tensor ranges in the original verified external-data file.
import fs from 'node:fs';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {ortLfm3WebGpuEntryPath} from '../src/assets.mjs';
const require=createRequire(import.meta.url);
const {onnx}=require(path.resolve(path.dirname(ortLfm3WebGpuEntryPath),'../lib/onnxjs/ort-schema/protobuf/onnx.js'));
const [dir,out,traceFlag]=process.argv.slice(2);if(!out||traceFlag && traceFlag!=='--trace-slots')throw Error('Usage: node export-d1-tiles.mjs VERIFIED_MODEL_DIR OUTPUT_DIR [--trace-slots]');
const bytes=fs.readFileSync(path.join(dir,'onnx/decoder_q4f16.onnx'));
if(createHash('sha256').update(bytes).digest('hex')!=='59bed92a6ec5df6462aa02ad8ac5be342afecfa8525539852a9a5deb48d7f221')throw Error('Unsupported D1 graph');
const model=onnx.ModelProto.decode(bytes),g=model.graph,byOutput=new Map(g.node.flatMap(n=>n.output.map(o=>[o,n]))),weights=new Map(g.initializer.map(t=>[t.name,t]));
fs.mkdirSync(out,{recursive:true});const plan={version:1,stages:[]};
const fp16=10,fp32=1,int64=7;
function value(name,type,dims){return {name,type:{tensorType:{elemType:type,shape:{dim:dims.map(d=>typeof d==='number'?{dimValue:d}:{dimParam:d})}}}};}
const hidden=(name,width=2048)=>value(name,fp16,[1,'n',width]);
function stage(name,inputs,outputs){
  const stop=new Set(inputs.map(i=>i.name)),nodes=new Set(),used=new Set();
  function gather(t){if(!t||stop.has(t))return;if(weights.has(t)){used.add(t);return;}const n=byOutput.get(t);if(!n)throw Error(`Unbound ${name}: ${t}`);if(nodes.has(n))return;nodes.add(n);n.input.forEach(gather);}
  outputs.forEach(o=>gather(o.name));const ranges=[];
  const initializer=[...used].map(k=>{const t=weights.get(k);if(!t.externalData.length)return t;
    const data=Object.fromEntries(t.externalData.map(x=>[x.key,x.value]));if(data.location!=='decoder_q4f16.onnx_data')throw Error(`Bad source ${data.location}`);
    const weight='w'+ranges.length,offset=Number(data.offset??0),length=Number(data.length);if(!Number.isSafeInteger(offset)||!Number.isSafeInteger(length)||offset<0||length<1||offset+length>1567474688)throw Error('Bad tensor byte range');
    ranges.push([weight,offset,length]);return {...t,externalData:[{key:'location',value:weight},{key:'offset',value:'0'},{key:'length',value:String(length)}]};});
  const graph={name,input:inputs,output:outputs,node:g.node.filter(n=>nodes.has(n)),initializer};
  if(graph.node.some(n=>['GroupQueryAttention','MultiHeadAttention'].includes(n.opType)||n.name.startsWith('/model/set_mask')))throw Error('Dense attention leaked into tile graph');
  fs.writeFileSync(path.join(out,name+'.onnx'),onnx.ModelProto.encode({...model,graph}).finish());plan.stages.push({name,ranges,inputs:inputs.map(i=>i.name),outputs:outputs.map(o=>o.name)});
}
let x='/model/audio_features_scatter/Reshape_back/output_0';
stage('embed',[value('input_ids',int64,[1,'n']),...['image','video','audio'].map(k=>value(k+'_features',fp32,[k+'_rows',2048]))],[hidden(x)]);
for(let l=0;l<24;l++){
  const p=`/model/layers.${l}/`,y=p+'Add_2/output_0',att=p+'attn/GroupQueryAttention/output_0';
  // Diagnostics only. Add_1 is the residual after token mixing and before this block's MLP.
  const tap=traceFlag?[hidden(p+'Add_1/output_0')]:[];
  if(!byOutput.has(att)){stage(`conv-${l}`,[hidden(x),value(`past_conv.${l}`,fp16,[1,2048,7])],[hidden(y),value(`present_conv.${l}`,fp16,[1,2048,7]),...tap]);}
  else{
    const gate=p+'attn/gate_proj/Sigmoid/output_0';
    stage(`qkv-${l}`,[hidden(x),value('position_ids',int64,[1,'n'])],[hidden(p+'attn/q_rotary/RotaryEmbedding/output_0'),hidden(p+'attn/k_rotary/RotaryEmbedding/output_0',512),hidden(p+'attn/v_proj/MatMul/output_0',512),hidden(gate,16)]);
    const kind=byOutput.get(att).opType==='GroupQueryAttention'?'sliding':'set';
    stage(`${kind}-${l}`,[hidden(x),hidden(att),hidden(gate,16)],[hidden(y),...tap]);
  }
  x=y;
}
// Select slots on the host before the tokenwise final RMS norm and head.
stage('head',[hidden(x),value('slot_positions',int64,['slots'])],[value('logits',fp32,['slots',128000])]);
fs.writeFileSync(path.join(out,'plan.json'),JSON.stringify(plan));console.log(`Exported ${plan.stages.length} weight-range graphs; unchanged pinned weights.`);
