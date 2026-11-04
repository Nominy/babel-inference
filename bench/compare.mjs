import { readFile, readdir, writeFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import assert from 'node:assert/strict';
import path from 'node:path';
import { isDeepStrictEqual } from 'node:util';
import { semanticTracks as tracks } from './semantic-tracks.mjs';
const [baseline,candidate]=process.argv.slice(2);
if(!baseline||!candidate)throw new Error('Usage: node compare.mjs BASELINE_RUN CANDIDATE_RUN');
const sha=value=>createHash('sha256').update(JSON.stringify(value)).digest('hex');
const stripId=({id,...value})=>value;
async function load(root){
 const units=[];
 for(const file of (await readdir(path.join(root,'steps'))).filter(file=>/^r\d+-.*\.json$/.test(file)).sort()){
  const receipt=JSON.parse(await readFile(path.join(root,'steps',file),'utf8'));
  for(const [unit,value]of Object.entries(receipt.units)){
   assert.equal(value.invalidDecodeRecord,false,`${file}/${unit}: invalid record`);
   assert.equal(value.drafted.invalidTimes,0,`${file}/${unit}: invalid times`);
   const ortWarnings=value.offscreenErrors.filter(item=>item.type==='console-error' && /\[W:onnxruntime:/.test(item.text));
   assert.equal(value.offscreenErrors.length-ortWarnings.length,0,`${file}/${unit}: runtime errors (ORT warning-severity messages are reported separately)`);
   const results=value.results.filter(item=>['timing','draftText'].includes(item.kind));
   for(const kind of ['timing','draftText'])assert.ok(results.some(item=>item.kind===kind),`${file}/${unit}: missing ${kind}`);
   for(const result of results){assert.equal(result.execution.observedNeuralCpuFallback,false,`${file}/${unit}: CPU fallback or missing evidence`);assert.equal(result.execution.provider,'webgpu',`${file}/${unit}: unexpected provider`);}
   const semantic={rows:value.rows.map(stripId),results:results.map(result=>({kind:result.kind,tracks:tracks(result)}))};
   units.push({step:receipt.step,unit,sha256:sha(semantic),semantic,clickToReadyMs:value.clickToReadyMs,ortWarnings:ortWarnings.map(item=>item.text)});
  }
 }
 assert.ok(units.length>=6,'Need three cold/warm rounds; fewer is a partial run');return units;
}
const [a,b]=await Promise.all([load(baseline),load(candidate)]);
assert.equal(a.length,b.length,'Different completed unit counts');
const comparisons=a.map((before,index)=>{
 const after=b[index];assert.equal(before.unit,after.unit);
 assert.ok(isDeepStrictEqual(after.semantic,before.semantic),`Semantic output changed: ${before.step}/${before.unit} vs ${after.step}/${after.unit}; inspect the full saved receipts`);
 return {baseline:before.step,candidate:after.step,unit:before.unit,sha256:before.sha256,baselineMs:before.clickToReadyMs,candidateMs:after.clickToReadyMs,baselineOrtWarnings:before.ortWarnings,candidateOrtWarnings:after.ortWarnings};
});
const report={status:'passed',at:new Date().toISOString(),fixtureCoverage:'One two-lane fixture, three repeated cold/warm rounds',gpuAuditCoverage:'Patched JSEP acoustic graphs; LFM3 native ORT reports shape-op placement warnings and is not covered by the JSEP neural-placement audit',completedUnits:comparisons.length,comparisons};
const reportPath=path.join(candidate,'comparison.json');
await writeFile(reportPath,JSON.stringify(report,null,2)+'\n');
console.log(JSON.stringify({status:report.status,completedUnits:report.completedUnits,report:reportPath,
  comparisons:comparisons.map(({baselineOrtWarnings,candidateOrtWarnings,...value})=>({...value,baselineOrtWarnings:baselineOrtWarnings.length,candidateOrtWarnings:candidateOrtWarnings.length}))},null,2));
