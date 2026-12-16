import {installProfiles,type InstallTarget,type InstallerMessage} from './d1-text-install';

export function createD1Installer(target:InstallTarget='text'){
  const audio=target==='audio',prefix=audio?'audio':'install',label=audio?'audio encoder':'model';
  const panel=document.querySelector<HTMLElement>(audio?'#audio-setup':'#automatic-setup')!;
  const title=document.querySelector<HTMLElement>(`#${prefix}-state`)!,detail=document.querySelector<HTMLElement>(`#${prefix}-detail`)!;
  const bar=document.querySelector<HTMLProgressElement>(`#${prefix}-progress`)!,pause=document.querySelector<HTMLButtonElement>(`#${prefix}-pause`)!,resume=document.querySelector<HTMLButtonElement>(`#${prefix}-resume`)!,remove=document.querySelector<HTMLButtonElement>(`#${prefix}-remove`)!;
  const {assets,bytes,cacheName}=installProfiles[target],pauseKey=cacheName+':pause';
  const readyTitle=`Local D1 ${label} ready.`,paused='Paused. Completed download parts are saved.';
  panel.hidden=false;bar.max=bytes;

  type Files=ReadonlyMap<string,File>;
  let enabled=false,removing=false,inUse=false,loaded:Files|undefined;
  let flight:{control:AbortController;promise:Promise<Files>}|undefined;
  const mb=(n:number)=>(n/1e6).toLocaleString(undefined,{maximumFractionDigits:1});
  function display(message?:string){
    if(message!==undefined)title.textContent=message;
    pause.disabled=!enabled||!flight||flight.control.signal.aborted;
    resume.disabled=!enabled||!!flight||removing||!!loaded;
    remove.disabled=!!flight||removing||inUse;
  }

  async function install():Promise<Files>{
    if(!enabled)throw Error(audio?'Enable Local D1 audio in extension settings first.':'Save Local D1 preview in extension settings first.');
    if(loaded)return loaded;
    if(localStorage.getItem(pauseKey))throw Error(`${audio?'Audio encoder':'Model'} download is paused. Select Resume download.`);
    if(flight){
      if(!flight.control.signal.aborted)return flight.promise;
      // Re-enabling during a pause must wait for the worker to release its cache lock.
      await flight.promise.catch(()=>{});
      return install();
    }

    const control=new AbortController(),{signal}=control;
    let worker:Worker|undefined;
    const promise=(async()=>{
      const adapter=await navigator.gpu?.requestAdapter();
      signal.throwIfAborted();
      if(!adapter?.features.has('shader-f16'))throw Error(`This device needs Chrome WebGPU with shader-f16. No ${label} was downloaded.`);
      if(localStorage.getItem(pauseKey))throw Error(paused);
      const ready=Promise.withResolvers<Files>();
      const installer=new Worker(new URL('./model-install-worker.js',location.href),{type:'module'});
      worker=installer;
      installer.onerror=e=>ready.reject(Error(e.message||'Model installer stopped. Resume to continue.'));
      installer.onmessage=({data}:{data:InstallerMessage})=>{
        if(data.type==='progress'){
          if(signal.aborted)return;
          const p=data.progress;bar.value=p.done;bar.dataset.durable=String(p.durable);bar.dataset.phase=p.phase;
          title.textContent=`${p.phase==='verifying'?'Verifying saved data':p.phase==='saving'?`Saving ${label}`:`Downloading ${label}`} · ${p.name}`;
          detail.textContent=`${mb(p.done)} / ${mb(bytes)} MB · ${p.filesDone}/${assets.length} files complete${p.rate?' · '+mb(p.rate)+' MB/s':''}${p.etaSeconds!==null?' · about '+Math.max(1,Math.ceil(p.etaSeconds/60))+' min remaining':''}`;
        }else if(data.type==='ready'){
          const files=new Map(data.files);
          if(files.size!==assets.length||assets.some(f=>files.get(f.name)?.size!==f.size)){ready.reject(Error(`Verified ${label} cache is incomplete.`));return;}
          ready.resolve(files);
        }else ready.reject(Error(data.type==='error'?data.message:paused));
      };
      signal.addEventListener('abort',()=>installer.postMessage('pause'),{once:true});
      installer.postMessage(audio?'install-audio':'install');
      return ready.promise;
    })().then(files=>{
      signal.throwIfAborted();
      loaded=files;bar.value=bytes;bar.dataset.durable=String(bytes);bar.dataset.phase='ready';
      detail.textContent=`${mb(bytes)} MB verified and saved on this device. Ready offline.`;
      title.textContent=readyTitle;
      return files;
    }).catch(e=>{
      const error=signal.aborted?signal.reason:e;
      if(enabled)title.textContent=error instanceof Error?error.message:String(error);
      throw error;
    }).finally(()=>{worker?.terminate();flight=undefined;display();});
    flight={control,promise};
    display(`Checking local ${label} and WebGPU…`);
    return promise;
  }

  pause.onclick=()=>{
    if(pause.disabled||!flight)return;
    localStorage.setItem(pauseKey,'paused');
    flight.control.abort(Error(paused));
    display('Pausing download…');
  };
  resume.onclick=()=>{if(!resume.disabled){localStorage.removeItem(pauseKey);void install().catch(()=>{});}};
  remove.onclick=async()=>{
    if(remove.disabled||!confirm(`Remove the local D1 ${label} and any partial downloads from this browser?`))return;
    localStorage.setItem(pauseKey,'removed');loaded=undefined;removing=true;display(`Removing ${label}…`);
    try{
      await navigator.locks.request(cacheName,async()=>{
        const root=await navigator.storage.getDirectory();
        await root.removeEntry(cacheName,{recursive:true}).catch(e=>{if(e.name!=='NotFoundError')throw e;});
      });
      bar.value=0;bar.dataset.durable='0';bar.dataset.phase='removed';
      title.textContent=audio?'Audio encoder removed.':'Model removed.';
      detail.textContent='Select Resume download to install it again.';
    }catch(e){title.textContent=String(e);}
    finally{removing=false;display();}
  };
  display(audio?'Enable Local D1 audio to install the audio encoder.':'Choose Local D1 preview to install the model.');
  return {
    get ready(){return enabled&&loaded!==undefined;},
    setEnabled(value:boolean){
      enabled=value;
      if(!value){flight?.control.abort(Error(paused));display(audio?'Local D1 audio is off.':'Local D1 is off.');return;}
      if(removing){display(`Removing ${label}…`);return;}
      if(loaded){display(readyTitle);return;}
      if(localStorage.getItem(pauseKey)){display('Installation paused. Select Resume download to continue.');return;}
      display();
      void install().catch(()=>{});
    },
    inUse(value:boolean){inUse=value;display();},
    async files(signal:AbortSignal){
      signal.throwIfAborted();const wait=Promise.withResolvers<never>();const abort=()=>wait.reject(signal.reason);signal.addEventListener('abort',abort,{once:true});
      try{return await Promise.race([install(),wait.promise]);}finally{signal.removeEventListener('abort',abort);}
    }
  };
}
