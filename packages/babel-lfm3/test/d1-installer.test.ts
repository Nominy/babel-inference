import test from 'node:test';
import assert from 'node:assert/strict';
import {createD1Installer} from '../src/d1-installer';
import inventory from '../src/d1-assets.json';
import type {InstallerMessage} from '../src/d1-text-install';

const audioNames=['onnx/audio_encoder.onnx','onnx/audio_encoder.onnx_data'];
const textNames=['tokenizer_config.json','tokenizer.json','calibration.json','onnx/decoder_q4f16.onnx_data'];
function readyMessage(names:string[]):InstallerMessage{
  return {type:'ready',files:names.map(name=>[name,{size:inventory.files.find(row=>row[0]===name)![1]} as File])};
}

test('audio pause and removal stay isolated; disable and re-enable cannot activate a cancelled install',async t=>{
  const controls=new Map<string,{disabled?:boolean;onclick?:()=>unknown;dataset:Record<string,string>}>();
  for(const name of ['automatic-setup','audio-setup',...['install','audio'].flatMap(prefix=>['state','detail','progress','pause','resume','remove'].map(suffix=>`${prefix}-${suffix}`))]){
    controls.set(`#${name}`,{dataset:{}});
  }
  const storage=new Map<string,string>(),removed:string[]=[];
  let starting=Promise.withResolvers<FakeWorker>();
  class FakeWorker{
    onmessage?: (event:{data:InstallerMessage})=>void;
    messages:string[]=[];
    constructor(script:URL){assert.match(script.href,/\/model-install-worker\.js$/);starting.resolve(this);}
    postMessage(message:string){this.messages.push(message);}
    emit(data:InstallerMessage){this.onmessage?.({data});}
    terminate(){}
  }
  async function nextWorker(){const worker=await starting.promise;starting=Promise.withResolvers<FakeWorker>();return worker;}
  for(const [name,value] of Object.entries({
    document:{querySelector:(selector:string)=>controls.get(selector)},
    location:{href:'https://example.test/d1/index.html'},Worker:FakeWorker,confirm:()=>true,
    localStorage:{getItem:(key:string)=>storage.get(key)??null,setItem:(key:string,value:string)=>storage.set(key,value),removeItem:(key:string)=>storage.delete(key)},
    navigator:{
      gpu:{requestAdapter:async()=>({features:new Set(['shader-f16'])})},
      locks:{request:async(name:string,run:()=>Promise<void>)=>{
        assert.equal(name,`babel-d1-audio-${inventory.revision}`);await run();
      }},
      storage:{getDirectory:async()=>({removeEntry:async(name:string)=>{removed.push(name);}})},
    },
  })){
    const previous=Object.getOwnPropertyDescriptor(globalThis,name);
    Object.defineProperty(globalThis,name,{value,configurable:true});
    t.after(()=>{if(previous)Object.defineProperty(globalThis,name,previous);else Reflect.deleteProperty(globalThis,name);});
  }
  const text=createD1Installer(),audio=createD1Installer('audio'),signal=new AbortController().signal;
  text.setEnabled(true);
  const textWorker=await nextWorker();
  assert.deepEqual(textWorker.messages,['install']);
  assert.equal(audio.ready,false);
  textWorker.emit(readyMessage(textNames));
  const installedText=await text.files(signal);
  assert.equal(text.ready,true);

  audio.setEnabled(true);
  const first=await nextWorker();
  assert.deepEqual(first.messages,['install-audio']);
  const paused=assert.rejects(audio.files(signal),/paused/i);
  controls.get('#audio-pause')!.onclick!();
  assert.deepEqual(first.messages,['install-audio','pause']);
  first.emit({type:'paused'});
  await paused;
  audio.setEnabled(false);
  audio.setEnabled(true);
  await assert.rejects(audio.files(signal),/paused/i);
  assert.equal(audio.ready,false);
  assert.equal(await text.files(signal),installedText);

  controls.get('#audio-resume')!.onclick!();
  const interrupted=await nextWorker();
  const stopped=assert.rejects(audio.files(signal),/paused/i);
  audio.setEnabled(false);
  audio.setEnabled(true);
  assert.equal(audio.ready,false);
  assert.deepEqual(interrupted.messages,['install-audio','pause']);
  // The worker may already have posted ready when the page disabled it.
  interrupted.emit(readyMessage(audioNames));
  await stopped;
  const resumed=await nextWorker();
  assert.equal(audio.ready,false);
  resumed.emit(readyMessage(audioNames));
  assert.deepEqual([...(await audio.files(signal)).keys()],audioNames);
  assert.equal(audio.ready,true);
  audio.setEnabled(false);
  assert.equal(audio.ready,false);
  await assert.rejects(audio.files(signal),/settings/i);
  audio.setEnabled(true);
  assert.equal(audio.ready,true);

  audio.inUse(true);
  assert.equal(controls.get('#audio-remove')!.disabled,true);
  audio.inUse(false);
  await controls.get('#audio-remove')!.onclick!();
  assert.deepEqual(removed,[`babel-d1-audio-${inventory.revision}`]);
  assert.equal(audio.ready,false);
  assert.equal(text.ready,true);
  assert.equal(await text.files(signal),installedText);
});