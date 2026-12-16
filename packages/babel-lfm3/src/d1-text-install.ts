import inventory from './d1-assets.json';

export type InstallTarget = 'text'|'audio';

function installProfile(target:InstallTarget,required:readonly string[]){
  const assets=inventory.files.filter(([name])=>required.includes(String(name))).map(([name,size,digest])=>({name:String(name),size:Number(size),digest:String(digest)}));
  return {assets,bytes:assets.reduce((sum,f)=>sum+f.size,0),cacheName:`babel-d1-${target}-${inventory.revision}`};
}

// The decoder graphs ship in the extension. Audio adds only the optional encoder.
export const installProfiles = {
  text:installProfile('text',['tokenizer.json','tokenizer_config.json','calibration.json','onnx/decoder_q4f16.onnx_data']),
  audio:installProfile('audio',['onnx/audio_encoder.onnx','onnx/audio_encoder.onnx_data']),
};
export const downloadBase = `https://huggingface.co/${inventory.model}/resolve/${inventory.revision}/`;
export type InstallPhase = 'checking'|'verifying'|'downloading'|'saving';
export interface InstallProgress {phase:InstallPhase; name:string; filesDone:number; done:number; durable:number; fileBytes:number; fileTotal:number; rate:number; etaSeconds:number|null}
export type InstallerMessage = {type:'progress'; progress:InstallProgress} | {type:'ready'; files:[string,File][]} | {type:'paused'|'removed'} | {type:'error';message:string};
