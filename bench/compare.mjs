import { readFile, readdir, writeFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import assert from 'node:assert/strict';
import path from 'node:path';
const [baseline,candidate]=process.argv.slice(2);
if(!baseline||!candidate)throw new Error('Usage: node compare.mjs BASELINE_RUN CANDIDATE_RUN');
const sha=value=>createHash('sha256').update(JSON.stringify(value)).digest('hex');
const stripId=({id,...value})=>value;
function tracks(result){
 return result.tracks.map(track=>{
  const raw=track.semanticTracks;
  assert.ok(raw,'Missing full semantic receipt: summaries cannot establish output equivalence');
  return {lane:track.lane,tokens:raw.tokens.map(stripId),segments:raw.segments.map(stripId),e2e:raw.e2e&&{pipeline:raw.e2e.pipeline,segments:raw.e2e.segments,inputAudio:raw.e2e.inputAudio,frameStrideSamples:raw.e2e.frameStrideSamples}};
 });
}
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
 assert.deepEqual(after.semantic,before.semantic,`Semantic output changed: ${before.step}/${before.unit} vs ${after.step}/${after.unit}`);
 return {baseline:before.step,candidate:after.step,unit:before.unit,sha256:before.sha256,baselineMs:before.clickToReadyMs,candidateMs:after.clickToReadyMs,baselineOrtWarnings:before.ortWarnings,candidateOrtWarnings:after.ortWarnings};
});
const report={status:'passed',at:new Date().toISOString(),fixtureCoverage:'One two-lane fixture, three repeated cold/warm rounds',gpuAuditCoverage:'Patched JSEP acoustic graphs; LFM3 native ORT reports shape-op placement warnings and is not covered by the JSEP neural-placement audit',completedUnits:comparisons.length,comparisons};
await writeFile(path.join(candidate,'comparison.json'),JSON.stringify(report,null,2)+'\n');console.log(JSON.stringify(report,null,2));
