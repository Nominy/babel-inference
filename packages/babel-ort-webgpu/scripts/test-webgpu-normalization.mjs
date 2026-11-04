#!/usr/bin/env node
import fs from 'node:fs';
import path from 'node:path';
import http from 'node:http';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {fileURLToPath} from 'node:url';
import { build } from 'esbuild';
import { createOrtJsepBuildOptions } from '../build/ort-jsep-options.mjs';
import { resolveOrtRuntimeAsset } from '../build/assets.mjs';
const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..'),args=process.argv.slice(2),out=args[args.indexOf('--out')+1];
const requirePass=!args.includes('--record-baseline');
const legacyHalfArray=args.includes('--legacy-half-array');
if(!out||!(process.env.PSMUX_SESSION_NAME||process.env.TMUX))throw Error('Detached psmux and --out required');fs.mkdirSync(out,{recursive:true});
const {chromium}=createRequire(path.join(root,'package.json'))('playwright');
const hash=b=>createHash('sha256').update(b).digest('hex');
const sleeper=new Int32Array(new SharedArrayBuffer(4));
function atomic(name,value){const file=path.join(out,name),tmp=file+'.tmp';fs.writeFileSync(tmp,JSON.stringify(value));for(let n=0;;n++){try{fs.renameSync(tmp,file);return}catch(e){if(!['EPERM','EACCES','EBUSY'].includes(e.code)||n===10)throw e;Atomics.wait(sleeper,0,0,50*(n+1));}}}
let phase='initializing',completed=0,total=12,exitCode=null,lastActivity=Date.now(),server,context;const started=Date.now();
function event(type,detail={}){const value={at:new Date().toISOString(),type,phase,completed,total,elapsedSeconds:(Date.now()-started)/1000,lastActivityAt:new Date(lastActivity).toISOString(),exitCode,cost:0,...detail};console.log(JSON.stringify(value));fs.appendFileSync(path.join(out,'events.jsonl'),JSON.stringify(value)+'\n');atomic('status.json',value);if(type!=='heartbeat')lastActivity=Date.now();}
const stopping=()=>fs.existsSync(path.join(out,'STOP'));
const heartbeat=setInterval(()=>event('heartbeat',{stopping:stopping(),etaSeconds:null}),2000);
try{
 if(stopping())throw Object.assign(Error('Stopped before fixtures'),{stopped:true});
 const fixtures=path.join(root,'test/fixtures/webgpu-normalization');
 if(!fs.existsSync(path.join(fixtures,'manifest.json')))throw Error('Normalization regression fixtures are missing');
 const cases=JSON.parse(fs.readFileSync(path.join(fixtures,'manifest.json')));total=cases.length;
 for(const c of cases)for(const [suffix,digest]of Object.entries(c.files))if(hash(fs.readFileSync(path.join(fixtures,c.id+suffix)))!==digest)throw Error('Fixture bytes changed');
 const bundled=await build({ ...createOrtJsepBuildOptions(), absWorkingDir: root, entryPoints:[path.join(root,'scripts/normalization-page.mjs')], bundle:true, platform:'browser',format:'esm',target:'chrome114',write:false,logLevel:'warning' });
 const code=bundled.outputFiles[0].text;
 const binding={runtime:hash(code),fixtures:hash(fs.readFileSync(path.join(fixtures,'manifest.json'))),script:hash(fs.readFileSync(fileURLToPath(import.meta.url))),requirePass,legacyHalfArray};
 if(fs.existsSync(path.join(out,'binding.json'))&&JSON.stringify(JSON.parse(fs.readFileSync(path.join(out,'binding.json'))))!==JSON.stringify(binding))throw Error('Input identity mismatch');atomic('binding.json',binding);
 server=http.createServer((req,res)=>{const url=new URL(req.url,'http://localhost');let file;if(url.pathname==='/'){res.setHeader('Content-Type','text/html');res.end('<script type="module" src="/runtime.js"></script>');return;}if(url.pathname==='/runtime.js'){res.setHeader('Content-Type','text/javascript');res.end(code);return;}if(url.pathname.startsWith('/fixtures/')&&!url.pathname.includes('..'))file=path.join(fixtures,url.pathname.slice(10));else if(['/dist/vendor/ort/ort-wasm-simd-threaded.jsep.mjs','/dist/vendor/ort/ort-wasm-simd-threaded.jsep.wasm'].includes(url.pathname))file=resolveOrtRuntimeAsset(path.basename(url.pathname));else{res.writeHead(404);res.end();return;}if(!fs.existsSync(file)){res.writeHead(404);res.end();return;}res.setHeader('Content-Length',fs.statSync(file).size);res.setHeader('Content-Type',file.endsWith('.mjs')?'text/javascript':file.endsWith('.wasm')?'application/wasm':'application/octet-stream');fs.createReadStream(file).pipe(res)});
 await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
 context=await chromium.launchPersistentContext(path.join(out,'profile'),{channel:'chromium',executablePath:process.env.BABEL_INFERENCE_BROWSER_EXECUTABLE||chromium.executablePath(),headless:true,ignoreDefaultArgs:['--enable-unsafe-swiftshader'],args:['--enable-unsafe-webgpu',...(process.platform==='win32'?['--use-angle=d3d11']:process.platform==='linux'?['--use-angle=vulkan','--enable-features=Vulkan','--disable-vulkan-surface','--disable-gpu-compositing']:[])]});
 const page=await context.newPage();
 await page.addInitScript(legacy => {
   globalThis.chrome ??= {};
   globalThis.chrome.runtime = { getURL: p => location.origin + '/' + p };
   // Exercise ORT's supported raw-half-buffer API on browsers without Float16Array.
   // This changes JS storage representation, not GPU arithmetic or adapter selection.
   if (legacy) globalThis.Float16Array = undefined;
 }, legacyHalfArray);
 await page.goto('http://127.0.0.1:'+server.address().port+'/');
 await page.waitForFunction(()=>Boolean(globalThis.runNormProbe));
 const results=[];
 function half(bits){const sign=bits&32768?-1:1,exp=(bits>>10)&31,m=bits&1023;return exp===0?sign*m*2**-24:exp===31?(m?NaN:sign*Infinity):sign*(1024+m)*2**(exp-25);}
 for(const spec of cases){if(stopping())throw Object.assign(Error('Stopped between operator cases'),{stopped:true});const receipt=spec.id+'.json';let result;if(fs.existsSync(path.join(out,receipt)))result=JSON.parse(fs.readFileSync(path.join(out,receipt)));else{phase='LayerNormalization '+spec.id;event('case-start',{id:spec.id,shape:spec.shape});const watchdog=setTimeout(()=>void page.close(),30000);let actual;try{actual=await page.evaluate(spec=>runNormProbe(spec),spec)}finally{clearTimeout(watchdog)}const expected=fs.readFileSync(path.join(fixtures,spec.id+'-expected.bin')),width=spec.shape[1];const rows=[];for(let row=0;row<spec.shape[0];row++){let nonfinite=0,maxError=0;for(let col=0;col<width;col++){const index=row*width+col,value=actual.values[index],reference=spec.dtype==='float16'?half(expected.readUInt16LE(index*2)):expected.readFloatLE(index*4);if(typeof value!=='number'||!Number.isFinite(value))nonfinite++;else maxError=Math.max(maxError,Math.abs(value-reference));}rows.push({...spec.labels[row],nonfinite,maxError,pass:nonfinite===0&&maxError<=(spec.dtype==='float16'?.002:.00003)});}result={id:spec.id,shape:spec.shape,dtype:spec.dtype,rows,programs:actual.programs,adapter:actual.adapter,pass:rows.every(row=>row.pass)};atomic(receipt,result);}results.push(result);completed++;event('case-completed',{id:spec.id,numericalPass:result.pass,nonfiniteRows:result.rows.filter(row=>row.nonfinite).length});}
 const summary={cases:results.length,passed:results.filter(r=>r.pass).length,failed:results.filter(r=>!r.pass).length,nonfiniteRows:results.flatMap(r=>r.rows).filter(r=>r.nonfinite).length,reference:'Float64 centered population variance on the exact stored input values; epsilon 1e-5',requirePass,cost:0};atomic('summary.json',summary);if(requirePass&&summary.failed)throw Error('Stable normalization verification failed');phase='completed';exitCode=0;event('complete',summary);
}catch(error){phase=error.stopped?'stopped':'failed';exitCode=error.stopped?75:1;event(phase,{error:String(error)});}
finally{clearInterval(heartbeat);if(context)await context.close();if(server)await new Promise(resolve=>server.close(resolve));event('exit');atomic('exit.json',{phase,exitCode,completed,total,cost:0});process.exitCode=exitCode;}
