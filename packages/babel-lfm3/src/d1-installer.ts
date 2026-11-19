import {textAssets,textBytes,cacheName,type InstallerMessage} from './d1-text-install';

export function createD1Installer(){
  const panel=document.querySelector<HTMLElement>('#automatic-setup')!, title=document.querySelector<HTMLElement>('#install-state')!, detail=document.querySelector<HTMLElement>('#install-detail')!;
  const bar=document.querySelector<HTMLProgressElement>('#install-progress')!,pause=document.querySelector<HTMLButtonElement>('#install-pause')!,resume=document.querySelector<HTMLButtonElement>('#install-resume')!,remove=document.querySelector<HTMLButtonElement>('#install-remove')!;
  panel.hidden=false;bar.max=textBytes;
  const pauseKey=cacheName+':pause';let enabled=false,running=false,inUse=false,loaded:ReadonlyMap<string,File>|undefined,flight:Promise<ReadonlyMap<string,File>>|undefined,worker:Worker|undefined;
  const mb=(n:number)=>(n/1e6).toLocaleString(undefined,{maximumFractionDigits:1});
  function display(message:string){title.textContent=message;pause.disabled=!running;resume.disabled=!enabled||running||!!loaded;remove.disabled=running||inUse;}
  async function install():Promise<ReadonlyMap<string,File>>{
    if(!enabled)throw Error('Save Local D1 preview in extension settings first.');
    if(loaded)return loaded;if(flight)return flight;
    if(localStorage.getItem(pauseKey))throw Error('Model download is paused. Select Resume download.');
    running=true;display('Checking local model and WebGPU…');
    flight=(async()=>{
      const adapter=await navigator.gpu?.requestAdapter();if(!adapter?.features.has('shader-f16'))throw Error('This device needs Chrome WebGPU with shader-f16. No model was downloaded.');
      if(!enabled||localStorage.getItem(pauseKey))throw Error('Model download paused.');
      const ready=Promise.withResolvers<ReadonlyMap<string,File>>();
      worker=new Worker(new URL('./model-install-worker.js',location.href),{type:'module'});
      worker.onerror=e=>ready.reject(Error(e.message||'Model installer stopped. Resume to continue.'));
      worker.onmessage=({data}:{data:InstallerMessage})=>{
        if(data.type==='progress'){const p=data.progress;bar.value=p.done;bar.dataset.durable=String(p.durable);bar.dataset.phase=p.phase;
          title.textContent=`${p.phase==='verifying'?'Verifying saved data':p.phase==='saving'?'Saving model':'Downloading model'} · ${p.name}`;
          detail.textContent=`${mb(p.done)} / ${mb(textBytes)} MB · ${p.filesDone}/${textAssets.length} files complete${p.rate?' · '+mb(p.rate)+' MB/s':''}${p.etaSeconds!==null?' · about '+Math.max(1,Math.ceil(p.etaSeconds/60))+' min remaining':''}`;
        }else if(data.type==='ready'){const files=new Map(data.files);if(textAssets.some(f=>files.get(f.name)?.size!==f.size)){ready.reject(Error('Verified model cache is incomplete.'));return;}ready.resolve(files);}
        else ready.reject(Error(data.type==='error'?data.message:'Paused. Completed download parts are saved.'));
      };
      worker.postMessage('install');return ready.promise;
    })().then(files=>{loaded=files;bar.value=textBytes;bar.dataset.durable=String(textBytes);bar.dataset.phase='ready';detail.textContent=`${mb(textBytes)} MB verified and saved on this device. Ready offline.`;title.textContent='Local D1 model ready.';return files;})
    .catch(e=>{title.textContent=e instanceof Error?e.message:String(e);throw e;})
    .finally(()=>{worker?.terminate();worker=undefined;flight=undefined;running=false;display(title.textContent??'');});
    return flight;
  }
  pause.onclick=()=>{localStorage.setItem(pauseKey,'paused');worker?.postMessage('pause');display('Pausing download…');};
  resume.onclick=()=>{localStorage.removeItem(pauseKey);void install().catch(()=>{});};
  remove.onclick=async()=>{if(running||inUse||!confirm('Remove the local D1 model and any partial downloads from this browser?'))return;
    localStorage.setItem(pauseKey,'removed');loaded=undefined;running=true;display('Removing model…');
    try{await navigator.locks.request(cacheName,async()=>{const root=await navigator.storage.getDirectory();await root.removeEntry(cacheName,{recursive:true}).catch(e=>{if(e.name!=='NotFoundError')throw e;});});bar.value=0;bar.dataset.durable='0';bar.dataset.phase='removed';title.textContent='Model removed.';detail.textContent='Select Resume download to install it again.';}
    catch(e){title.textContent=String(e);}finally{running=false;display(title.textContent??'');}};
  display('Choose Local D1 preview to install the model.');
  return {
    setEnabled(value:boolean){enabled=value;if(!value){worker?.postMessage('pause');display('Local D1 is off.');return;}if(localStorage.getItem(pauseKey)){display('Installation paused. Select Resume download to continue.');return;}void install().catch(()=>{});},
    inUse(value:boolean){inUse=value;remove.disabled=inUse||running;},
    async files(signal:AbortSignal){signal.throwIfAborted();const wait=Promise.withResolvers<never>();const abort=()=>wait.reject(signal.reason);signal.addEventListener('abort',abort,{once:true});
      try{return await Promise.race([install(),wait.promise]);}finally{signal.removeEventListener('abort',abort);}}
  };
}
