// Chrome extension internal ports, never page postMessage, fetch, or external messaging.
export const D1_LOCAL_BUILD=typeof __BABEL_LOCAL_D1__!=='undefined'&&__BABEL_LOCAL_D1__;
const channel='babel-local-d1-v1';
export function requestD1(input,signal){
  signal?.throwIfAborted();const port=chrome.runtime.connect({name:channel});const pending=Promise.withResolvers();
  const cancel=()=>pending.reject(signal.reason??Error('Local D1 request cancelled.'));
  signal?.addEventListener('abort',cancel,{once:true});
  port.onDisconnect.addListener(()=>{void chrome.runtime.lastError;pending.reject(Error('The local D1 workspace disconnected. Retry the request. No remote fallback.'));});
  const ready=setTimeout(()=>pending.reject(Error('Open this extension’s local D1 workspace and retry. No cloud request was made.')),3000);
  port.onMessage.addListener(reply=>{
    if(reply?.ready){clearTimeout(ready);port.postMessage(input);}
    else if(reply?.ok===true)pending.resolve(reply);else pending.reject(Error(reply?.error??'Local D1 failed.'));
  });
  return pending.promise.finally(()=>{clearTimeout(ready);signal?.removeEventListener('abort',cancel);port.disconnect();});
}
export function listenD1(allow,run,ready){
  // A second workspace must not execute the same request on a second GPU session.
  return navigator.locks.request(channel,{ifAvailable:true},async lock=>{
    if(!lock)throw Error('Another local decision workspace is open. Close it first.');
    chrome.runtime.onConnect.addListener(port=>{
      if(port.name!==channel||port.sender?.id!==chrome.runtime.id||!allow(port.sender))return;
      const controller=new AbortController();let dispatched=false;
      port.onDisconnect.addListener(()=>controller.abort(new Error('Task closed. No choices approved.')));
      port.onMessage.addListener(async input=>{if(dispatched)return;dispatched=true;
        let reply;try{reply=await run(input,controller.signal,port.sender);}catch(e){reply={ok:false,error:String(e?.message??e)};}
        if(!controller.signal.aborted)port.postMessage(reply);
      });
      port.postMessage({ready:true});
    });
    ready?.();
    await new Promise(resolve=>window.addEventListener('pagehide',resolve,{once:true}));
  });
}
