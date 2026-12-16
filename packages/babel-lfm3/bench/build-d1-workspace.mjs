import {execFileSync} from 'node:child_process';
import {copyFile,mkdir} from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {build} from 'esbuild';
import {ortLfm3RuntimeAssets} from '../src/assets.mjs';
import {ortLfm3BuildPlugin} from '../src/ort-transforms.mjs';
/** The model directory is needed only for the SHA-pinned 276 KB graph; do not ship the weights. */
export async function buildD1Workspace(output,entry,plugins=[]){
  const model=process.env.BABEL_D1_MODEL_DIR;if(!model)throw Error('Set BABEL_D1_MODEL_DIR to the provisioned D1 revision directory.');
  const dir=path.resolve(output,'dist/d1'),wasm=path.resolve(output,'dist/vendor/ort-lfm3');await mkdir(dir,{recursive:true});await mkdir(wasm,{recursive:true});
  execFileSync(process.execPath,[fileURLToPath(new URL('export-d1-tiles.mjs',import.meta.url)),model,path.join(dir,'graphs')],{stdio:'inherit'});
  await Promise.all([copyFile(new URL('../src/d1-workspace.html',import.meta.url),path.join(dir,'index.html')),...ortLfm3RuntimeAssets.map(a=>copyFile(a.sourcePath,path.join(wasm,a.name)))]);
  await build({entryPoints:[entry],outfile:path.join(dir,'d1-page.js'),bundle:true,format:'esm',platform:'browser',target:'chrome130',conditions:['onnxruntime-web-use-extern-wasm'],plugins:[ortLfm3BuildPlugin(), ...plugins]});
}
