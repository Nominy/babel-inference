import inventory from './d1-assets.json';

// Review is text-only. Its partitioned graphs and WASM ship in the extension. No audio
// encoder, original decoder graph, Python code or alternative precision is downloaded.
const required = ['tokenizer.json','tokenizer_config.json','calibration.json','onnx/decoder_q4f16.onnx_data'];
export const textAssets = inventory.files.filter(([name]) => required.includes(String(name))).map(([name,size,digest]) => ({name:String(name),size:Number(size),digest:String(digest)}));
export const textBytes = textAssets.reduce((sum,f)=>sum+f.size,0);
export const cacheName = `babel-d1-text-${inventory.revision}`;
export const downloadBase = `https://huggingface.co/${inventory.model}/resolve/${inventory.revision}/`;
export type InstallPhase = 'checking'|'verifying'|'downloading'|'saving';
export interface InstallProgress {phase:InstallPhase; name:string; filesDone:number; done:number; durable:number; fileBytes:number; fileTotal:number; rate:number; etaSeconds:number|null}
export type InstallerMessage = {type:'progress'; progress:InstallProgress} | {type:'ready'; files:[string,File][]} | {type:'paused'|'removed'} | {type:'error';message:string};
