/// <reference lib="webworker" />
import { sha256 } from '@noble/hashes/sha2.js';
import { installProfiles, downloadBase, type InstallTarget, type InstallerMessage, type InstallPhase } from './d1-text-install';

const CHUNK = 16*1024*1024;
const send = (message: InstallerMessage) => self.postMessage(message);
let active: AbortController | undefined;
interface Receipt {bytes:number; hash:string; complete:boolean}
const hex = (digest:Uint8Array)=>Array.from(digest,v=>v.toString(16).padStart(2,'0')).join('');

async function receipt(dir:FileSystemDirectoryHandle,name:string,size:number):Promise<Receipt|null>{
  try {
    const f=await (await dir.getFileHandle(name)).getFile();
    if(f.size>512)return null;
    const r=JSON.parse(await f.text());
    return Number.isSafeInteger(r.bytes)&&r.bytes>=0&&r.bytes<=size&&/^[a-f0-9]{64}$/.test(r.hash)&&typeof r.complete==='boolean'?r:null;
  } catch(e){if(e instanceof SyntaxError || e instanceof DOMException&&e.name==='NotFoundError')return null;throw e;}
}
async function checkpoint(dir:FileSystemDirectoryHandle,name:string,r:Receipt){
  const s=await (await dir.getFileHandle(name,{create:true})).createWritable();
  try{await s.write(JSON.stringify(r));await s.close();}catch(e){await s.abort().catch(()=>{});throw e;}
}
async function install(target:InstallTarget,signal:AbortSignal){
  const {assets,bytes,cacheName}=installProfiles[target];
  const root=await navigator.storage.getDirectory(),dir=await root.getDirectoryHandle(cacheName,{create:true});
  const files:[string,File][]=[];let accepted=0,received=0,networkStart=0,last=0;
  for(const spec of assets){
    signal.throwIfAborted();const {name,size,digest}=spec,meta=digest+'.json';
    const handle=await dir.getFileHandle(digest,{create:true});let r=await receipt(dir,meta,size);
    const f=await handle.getFile();
    const report=(phase:InstallPhase,pos:number,durable:number,force=false)=>{
      const now=performance.now();if(!force && now-last<200)return;last=now;
      const rate=networkStart&&received?received/Math.max(.001,(now-networkStart)/1000):0;
      send({type:'progress',progress:{phase,name,filesDone:files.length,done:accepted+pos,durable:accepted+durable,fileBytes:pos,fileTotal:size,rate,etaSeconds:phase==='downloading'&&rate?Math.ceil((bytes-accepted-pos)/rate):null}});
    };
    if(r?.complete&&r.hash===digest&&r.bytes===size&&f.size===size){files.push([name,f]);accepted+=size;continue;}
    if(!r || r.complete || f.size<r.bytes)r=null;
    let offset=r?.bytes??0,hash=sha256.create();const io=await handle.createSyncAccessHandle();
    try{
      // Data is flushed before atomically replacing its receipt. Ignore a crash's uncommitted tail.
      io.truncate(offset);
      if(offset){const buf=new Uint8Array(Math.min(1024*1024,offset));
        for(let p=0;p<offset;){signal.throwIfAborted();const view=buf.subarray(0,Math.min(buf.length,offset-p));if(io.read(view,{at:p})!==view.length)throw Error('Cannot read partial model file.');hash.update(view);p+=view.length;report('verifying',p,offset);await new Promise(resolve=>setTimeout(resolve,0));}
        if(hex(hash.clone().digest())!==r!.hash){io.truncate(0);offset=0;hash=sha256.create();await checkpoint(dir,meta,{bytes:0,hash:hex(hash.clone().digest()),complete:false});}
      }
      while(offset<size){
        signal.throwIfAborted();const count=Math.min(CHUNK,size-offset),end=offset+count-1;
        const url=downloadBase+name+`?chunk=${offset}`;report('downloading',offset,offset,true);networkStart ||= performance.now();
        const idle=new AbortController();let timer:ReturnType<typeof setTimeout>;
        const touch=()=>{clearTimeout(timer);timer=setTimeout(()=>idle.abort(new Error('Download stalled. Resume to continue.')),45000);};touch();
        let response:Response|undefined,got=0;
        try{
          response=await fetch(url,{credentials:'omit',referrerPolicy:'no-referrer',mode:'cors',cache:'no-store',headers:{Range:`bytes=${offset}-${end}`},signal:AbortSignal.any([signal,idle.signal])});
          const host=new URL(response.url);if(host.protocol!=='https:'||!(host.hostname==='huggingface.co'||host.hostname.endsWith('.hf.co')))throw Error('Unexpected model download origin.');
          if(!response.body || !(response.status===206&&response.headers.get('content-range')===`bytes ${offset}-${end}/${size}` || response.status===200&&offset===0&&count===size))throw Error(`Model server did not return the requested range (HTTP ${response.status}).`);
          const reader=response.body.getReader();try{for(;;){const part=await reader.read();if(part.done)break;signal.throwIfAborted();touch();const b=part.value;if(got+b.length>count)throw Error('Oversized model response.');
            for(let w=0;w<b.length;){const written=io.write(b.subarray(w),{at:offset+got+w});if(written<=0)throw Error('No disk space to save the model.');w+=written;}
            hash.update(b);got+=b.length;received+=b.length;report('downloading',offset+got,offset);
          }}finally{reader.releaseLock();}
          if(got!==count)throw Error('Incomplete model response. Resume to retry this part.');
        }catch(e){await response?.body?.cancel().catch(()=>{});throw e;}finally{clearTimeout(timer!);}
        signal.throwIfAborted();const next=offset+got,signature=hex(hash.clone().digest());
        if(next===size&&signature!==digest){io.truncate(0);io.flush();await checkpoint(dir,meta,{bytes:0,hash:hex(sha256(new Uint8Array())),complete:false});throw Error(`Checksum mismatch for ${name}; rejected. Resume to redownload this file.`);}
        report('saving',next,offset,true);io.flush();await checkpoint(dir,meta,{bytes:next,hash:signature,complete:next===size});offset=next;report('saving',next,next,true);
      }
    }finally{io.close();}
    files.push([name,await handle.getFile()]);accepted+=size;
  }
  signal.throwIfAborted();return files;
}
self.onmessage=async({data})=>{
  if(data==='pause'){active?.abort();return;}
  if(active||data!=='install'&&data!=='install-audio'&&data!=='remove')return;
  const target=data==='install-audio'?'audio':'text';
  const {cacheName}=installProfiles[target];
  const control=new AbortController();active=control;
  try{
    const result=await navigator.locks.request(cacheName,{mode:'exclusive',signal:control.signal},async():Promise<InstallerMessage>=>{
      if(data!=='remove')return {type:'ready',files:await install(target,control.signal)};
      const root=await navigator.storage.getDirectory();
      await root.removeEntry(cacheName,{recursive:true}).catch(e=>{if(e.name!=='NotFoundError')throw e;});
      return {type:'removed'};
    });
    control.signal.throwIfAborted();send(result);
  }catch(e){if(control.signal.aborted)send({type:'paused'});else send({type:'error',message:e instanceof DOMException&&e.name==='QuotaExceededError'?'Not enough device storage. Free up space, then resume.':e instanceof Error?e.message:String(e)});}finally{active=undefined;}
};
