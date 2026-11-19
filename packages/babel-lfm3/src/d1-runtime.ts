import { Tokenizer } from '@huggingface/tokenizers';
import { d1LogMel } from './d1-log-mel';
import * as ort from './ort-webgpu.mjs';
import { D1Packer, readD1Choices, type PackedChoices, type D1Answer } from './d1-choices';

/** Files come from the pinned, verified asset store. No hub lookup or remote model fallback. */
export type D1AssetReader = (name:string)=>Promise<ArrayBuffer>;
export type D1AudioFeatures = ort.Tensor;
export interface D1Engine {
  packer: D1Packer;
  audio(samples: Float32Array): Promise<D1AudioFeatures>;
  answer(row: PackedChoices, audio?: D1AudioFeatures): Promise<Record<string,D1Answer>>;
  close(): Promise<void>;
}
export async function openD1(read:D1AssetReader, wasmPaths:string, progress:(phase:string)=>void = ()=>{}):Promise<D1Engine> {
  const wasm=new URL(wasmPaths,location.href);
  if(wasm.protocol!==location.protocol||wasm.host!==location.host)throw Error('D1 requires a same-origin runtime.');
  ort.env.wasm.wasmPaths=wasm.href; ort.env.wasm.numThreads=1;
  const json=async(name:string)=>JSON.parse(new TextDecoder().decode(await read(name)));
  const session=async(name:string)=>{
    progress('reading '+name);
    const graph=new Uint8Array(await read('onnx/'+name)), data=new Uint8Array(await read('onnx/'+name+'_data'));
    progress('creating '+name);
    return ort.InferenceSession.create(graph,{externalData:[{path:name+'_data',data}], executionProviders:[{name:'webgpu'}],graphOptimizationLevel:'all'});
  };
  const packer=new D1Packer(new Tokenizer(await json('tokenizer.json'),await json('tokenizer_config.json')));
  const calibration=await json('calibration.json');
  if(Object.keys(calibration.temperatures).length || !Number.isFinite(calibration.default) || calibration.default<=0)throw Error('Unexpected D1 choice calibration.');
  const decoder=await session('decoder_q4f16.onnx');
  let encoder:ort.InferenceSession|undefined;
  const empty=new ort.Tensor('float32',new Float32Array(),[0,2048]);
  return {
    packer,
    async audio(samples:Float32Array){
      if(!encoder)encoder=await session('audio_encoder.onnx');
      progress('audio features');const {data,frames}=d1LogMel(samples);
      const mel=new ort.Tensor('float32',data,[1,128,frames]);
      try{const out=(await encoder.run({input_features:mel},['audio_features'])).audio_features;
        if(out.type!=='float32'||out.dims.length!==2||out.dims[0]!==Math.ceil(frames/8)||out.dims[1]!==2048){out.dispose();throw Error('Unexpected D1 audio feature shape.');}return out;
      }finally{mel.dispose();}
    },
    async answer(row:PackedChoices, audio?:ort.Tensor){
      const n=row.ids.length;
      if(n<1||n>=8192)throw Error(`D1 packed row has ${n} tokens; WebGPU requires fewer than 8192.`);
      const seq=(values:number[])=>new ort.Tensor('int64',BigInt64Array.from(values,BigInt),[1,n]);
      const feeds={input_ids:seq(row.ids),question_ids:seq(row.groups),slot_positions:new ort.Tensor('int64',BigInt64Array.from(row.slots,BigInt),[row.slots.length]),
        attention_mask:new ort.Tensor('int64',new BigInt64Array(n).fill(1n),[1,n]),position_ids:new ort.Tensor('int64',BigInt64Array.from({length:n},(_,i)=>BigInt(i)),[1,n])};
      progress(`running ${n} tokens / ${row.slots.length} choices`);
      try{const {logits}=await decoder.run({...feeds,image_features:empty,video_features:empty,audio_features:audio??empty},['logits']);
        try{if(logits.type!=='float32')throw Error('Unexpected D1 logits type.');return readD1Choices(row,logits.data as Float32Array,calibration.default);}finally{logits.dispose();}
      }finally{for(const t of Object.values(feeds))t.dispose();}
    },
    async close(){try{await encoder?.release();}finally{empty.dispose();await decoder.release();}}
  };
}
