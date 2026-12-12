import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
const [outArg,script,...args]=process.argv.slice(2);
if(!outArg||!script)throw new Error('Usage: supervise.mjs RUN_DIR SCRIPT [ARGS...]');
const out=path.resolve(outArg);fs.mkdirSync(out,{recursive:true});
const log=fs.openSync(path.join(out,'process.log'),'a');
const start=new Date().toISOString();
function atomic(name,value){const target=path.join(out,name),temp=target+'.supervisor.tmp';fs.writeFileSync(temp,JSON.stringify(value,null,2));for(let n=0;;n++){try{fs.renameSync(temp,target);break;}catch(error){if(!['EPERM','EACCES','EBUSY'].includes(error.code)||n===20)throw error;Atomics.wait(new Int32Array(new SharedArrayBuffer(4)),0,0,50);}}}
function event(type,extra={}){const value={at:new Date().toISOString(),type,startedAt:start,...extra};fs.appendFileSync(path.join(out,'supervisor-events.jsonl'),JSON.stringify(value)+'\n');atomic('supervisor-status.json',value);console.log(JSON.stringify(value));}
const child=spawn(process.execPath,[script,...args],{stdio:['ignore','pipe','pipe'],env:process.env,windowsHide:true});
event('running',{pid:child.pid});
let lastOutputAt=null;
const heartbeat=setInterval(()=>event('running',{pid:child.pid,heartbeat:true,lastOutputAt,elapsedSeconds:(Date.now()-Date.parse(start))/1000}),5000);
for(const stream of [child.stdout,child.stderr])stream.on('data',chunk=>{lastOutputAt=new Date().toISOString();fs.writeSync(log,chunk);process.stdout.write(chunk);});
child.once('error',error=>event('spawn-failed',{message:error.message}));
child.once('close',(code,signal)=>{
 clearInterval(heartbeat);
 let latest;try{latest=JSON.parse(fs.readFileSync(path.join(out,'status.json'),'utf8'));}catch{}
 const terminalAt=Date.parse(latest?.updatedAt??latest?.heartbeatAt??latest?.heartbeat??latest?.lastActivityAt??latest?.lastActivity??latest?.at??'');
 const terminal=latest?.status??latest?.state??latest?.phase;
 const fresh=Number.isFinite(terminalAt)&&terminalAt>=Date.parse(start);
 if(!['completed','failed','stopped'].includes(terminal)||!fresh){
  atomic('status.json',{...latest,status:'failed',heartbeat:new Date().toISOString(),exitCode:code,signal,reason:'Workload exited without a current terminal receipt; see process.log and supervisor-events.jsonl'});
 }
 event(code===0?'completed':code===75||(code===3&&terminal==='stopped'&&fresh)?'stopped':'failed',{exitCode:code,signal});fs.closeSync(log);process.exitCode=code??1;
});
