import {d1LogMel} from './d1-log-mel';
import * as ort from './ort-webgpu.mjs';
import type {D1AssetReader} from './d1-runtime';
/** Standalone for the sharded decoder: release the audio weights before loading text weights. */
export async function encodeD1Clip(read:D1AssetReader,samples:Float32Array,wasmPath:string){
  const wasm=new URL(wasmPath,location.href);if(wasm.protocol!==location.protocol||wasm.host!==location.host)throw Error('D1 requires local ORT assets');
  ort.env.wasm.wasmPaths=wasm.href;ort.env.wasm.numThreads=1;
  const name='audio_encoder.onnx',graph=new Uint8Array(await read('onnx/'+name)),data=new Uint8Array(await read('onnx/'+name+'_data'));
  const session=await ort.InferenceSession.create(graph,{externalData:[{path:name+'_data',data}],executionProviders:[{name:'webgpu'}]});
  try{const mel=d1LogMel(samples);const tensor=new ort.Tensor('float32',mel.data,[1,128,mel.frames]);
    try{const {audio_features:t}=await session.run({input_features:tensor},['audio_features']);try{
      if(t.type!=='float32'||t.dims.length!==2||t.dims[1]!==2048||t.dims[0]!==Math.ceil(mel.frames/8))throw Error('Unexpected D1 audio feature shape');return t.data as Float32Array<ArrayBuffer>;
    }finally{t.dispose();}}finally{tensor.dispose();}
  }finally{await session.release();}
}
