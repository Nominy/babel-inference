// Dev-only decoder profiler (bundled by run-lfm3-spec.mjs --run-cost; never shipped). Why does an LFM3 decoder run on
// ORT 1.30 WebGPU get much slower once it feeds several tokens, and how far do its logits disagree with one-token runs?
// - Per run: WebGPU API counts (pipelines/shaders created and ms spent, dispatches, bind groups, buffers, submits,
//   uploaded bytes), CPU time until session.run resolves vs GPU tail until the logits readback returns.
// - Per kernel: every compute pass gets begin/end timestamp writes into our query set (resolved after the run); its
//   duration is attributed to the pipelines set inside it. Pipelines are named by their label (or WGSL hash) and the
//   WGSL head is saved, so the slow kernel can be identified. Needs --enable-webgpu-developer-features (unquantized).
// - Numerics: a position's logits from a one-token run vs as the first token of a two-token run (same cache state).
import * as ort from '@nominy/babel-lfm3/ort-webgpu';
import { download, event, post } from './page-common';

interface RunCostConfig { decoder: { graph: string; externalData: { path: string; url: string }[] }; variant: string }

type Counters = { shaderModules: number; pipelines: number; pipelineMs: number; dispatches: number; bindGroups: number; buffers: number;
  submits: number; bytesWritten: number };
const counters: Counters = { shaderModules: 0, pipelines: 0, pipelineMs: 0, dispatches: 0, bindGroups: 0, buffers: 0, submits: 0, bytesWritten: 0 };
function wrap<T extends object>(proto: T, name: string, before: (self: unknown, args: unknown[]) => unknown[] | void, timed?: keyof Counters,
  after?: (self: unknown, args: unknown[], result: unknown) => void) {
  const original = (proto as Record<string, (...args: unknown[]) => unknown>)[name]!;
  (proto as Record<string, unknown>)[name] = function (this: unknown, ...args: unknown[]) {
    const replaced = before(this, args) ?? args;
    const started = performance.now();
    const result = original.apply(this, replaced);
    const done = (value: unknown) => { if (timed) counters[timed] += performance.now() - started; after?.(this, replaced, value); return value; };
    return result instanceof Promise ? result.then(done) : done(result);
  };
}

// Pipeline identity: label, else a hash of its WGSL; the WGSL head is kept for the report.
const shaderCode = new WeakMap<object, string>();
const pipelineName = new WeakMap<object, string>();
const shaderHeads = new Map<string, string>();
const hash = (text: string) => { let h = 2166136261; for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 16777619); return (h >>> 0).toString(16); };
const namePipeline = (args: unknown[], pipeline: unknown) => {
  const descriptor = args[0] as GPUComputePipelineDescriptor;
  const code = shaderCode.get(descriptor.compute.module as object) ?? '';
  const name = `${descriptor.label || 'unlabeled'}#${hash(code)}`;
  pipelineName.set(pipeline as object, name);
  if (!shaderHeads.has(name)) shaderHeads.set(name, code.slice(0, 1200));
};
wrap(GPUDevice.prototype, 'createShaderModule', () => { counters.shaderModules++; }, undefined,
  (_self, args, module) => { shaderCode.set(module as object, (args[0] as GPUShaderModuleDescriptor).code); });
wrap(GPUDevice.prototype, 'createComputePipeline', () => { counters.pipelines++; }, 'pipelineMs', (_s, args, p) => namePipeline(args, p));
wrap(GPUDevice.prototype, 'createComputePipelineAsync', () => { counters.pipelines++; }, 'pipelineMs', (_s, args, p) => namePipeline(args, p));
wrap(GPUDevice.prototype, 'createBindGroup', () => { counters.bindGroups++; });
wrap(GPUDevice.prototype, 'createBuffer', () => { counters.buffers++; });
wrap(GPUQueue.prototype, 'submit', () => { counters.submits++; });
wrap(GPUQueue.prototype, 'writeBuffer', (_s, args) => { counters.bytesWritten += Number((args[2] as ArrayBufferView | ArrayBuffer | undefined)?.byteLength ?? 0); });
wrap(GPUComputePassEncoder.prototype, 'dispatchWorkgroups', () => { counters.dispatches++; });
wrap(GPUComputePassEncoder.prototype, 'dispatchWorkgroupsIndirect', () => { counters.dispatches++; });

// GPU timestamps per compute pass, attributed to the pipelines set in that pass.
const QUERIES = 4096;  // WebGPU's maximum query count per query set
let timing: { device: GPUDevice; querySet: GPUQuerySet; resolve: GPUBuffer; readback: GPUBuffer } | null = null;
let timingActive = false, nextQuery = 0;
const passes: { query: number; pipelines: string[] }[] = [];
const passOf = new WeakMap<object, { query: number; pipelines: string[] }>();
wrap(GPUCommandEncoder.prototype, 'beginComputePass', (_self, args) => {
  const descriptor = (args[0] ?? {}) as GPUComputePassDescriptor;
  if (!timingActive || !timing || descriptor.timestampWrites || nextQuery + 2 > QUERIES) return args;
  return [{ ...descriptor, timestampWrites: { querySet: timing.querySet, beginningOfPassWriteIndex: nextQuery, endOfPassWriteIndex: nextQuery + 1 } }];
}, undefined, (_self, args, pass) => {
  const writes = (args[0] as GPUComputePassDescriptor | undefined)?.timestampWrites;
  if (writes?.querySet === timing?.querySet && timingActive) {
    const entry = { query: writes!.beginningOfPassWriteIndex!, pipelines: [] as string[] };
    passOf.set(pass as object, entry);
    passes.push(entry);
    nextQuery += 2;
  }
});
wrap(GPUComputePassEncoder.prototype, 'setPipeline', (self, args) => {
  passOf.get(self as object)?.pipelines.push(pipelineName.get(args[0] as object) ?? 'unknown');
});
async function collectTimes(): Promise<Map<string, { ms: number; passes: number }>> {
  const totals = new Map<string, { ms: number; passes: number }>();
  if (!timing || !passes.length) return totals;
  const { device, querySet, resolve, readback } = timing;
  const encoder = device.createCommandEncoder();
  encoder.resolveQuerySet(querySet, 0, nextQuery, resolve, 0);
  encoder.copyBufferToBuffer(resolve, 0, readback, 0, nextQuery * 8);
  device.queue.submit([encoder.finish()]);
  await readback.mapAsync(GPUMapMode.READ, 0, nextQuery * 8);
  const stamps = new BigUint64Array(readback.getMappedRange(0, nextQuery * 8).slice(0));
  readback.unmap();
  for (const pass of passes) {
    const ms = Number(stamps[pass.query + 1]! - stamps[pass.query]!) / 1e6;
    const names = pass.pipelines.length ? [...new Set(pass.pipelines)] : ['(no pipeline)'];
    for (const name of names) {
      const entry = totals.get(name) ?? { ms: 0, passes: 0 };
      entry.ms += ms / names.length; entry.passes++;
      totals.set(name, entry);
    }
  }
  return totals;
}

const CONV = [1, 2048, 7], KV = (length: number) => [1, 4, length, 128];

/** One profiled decoder run: wall time split at session.run resolution, WebGPU API counts, next cache, logits. */
interface StepResult {
  cpuMs: number; gpuTailMs: number; ms: number; counts: Record<string, number>;
  kernels: Map<string, { ms: number; passes: number }>; next: Record<string, ort.Tensor>; logits: Float32Array;
}

try {
  const config: RunCostConfig = await (await fetch('/config.json')).json();
  ort.env.wasm.wasmPaths = '/ort/';
  ort.env.wasm.numThreads = 1;
  const [graph, ...data] = await Promise.all([download(config.decoder.graph, 'graph'), ...config.decoder.externalData.map(f => download(f.url, f.path))]);
  const session = await ort.InferenceSession.create(new Uint8Array(graph), { executionProviders: ['webgpu'], graphOptimizationLevel: 'all',
    externalData: config.decoder.externalData.map((f, i) => ({ path: f.path, data: new Uint8Array(data[i]!) })), preferredOutputLocation: 'gpu-buffer' });
  const device = await ort.env.webgpu.device as GPUDevice;
  if (device.features.has('timestamp-query')) {
    timing = { device, querySet: device.createQuerySet({ type: 'timestamp', count: QUERIES }),
      resolve: device.createBuffer({ size: QUERIES * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }),
      readback: device.createBuffer({ size: QUERIES * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }) };
  }
  const caches = session.inputNames.filter(name => name.startsWith('past_'));
  const present = (name: string) => name.replace(/^past_key_values\./, 'present.').replace(/^past_conv\./, 'present_conv.');
  const empty = () => Object.fromEntries(caches.map(name => [name, name.startsWith('past_conv')
    ? new ort.Tensor('float16', new Uint16Array(2048 * 7), CONV) : new ort.Tensor('float16', new Uint16Array(0), KV(0))]));
  const noAudio = new ort.Tensor('float32', new Float32Array(0), [0, 2048]);
  const noCodes = new ort.Tensor('int64', new BigInt64Array(0), [0, 12]);
  const token = (position: number) => 1000 + (position * 37) % 900;
  /** One run of `count` tokens at `position` from `state` (left untouched); the logits are read back. */
  async function step(state: Record<string, ort.Tensor>, count: number, position: number, keep: number, timed = false): Promise<StepResult> {
    const before = { ...counters };
    passes.length = 0; nextQuery = 0; timingActive = timed;
    const started = performance.now();
    const result = await session.run({ ...state,
      input_ids: new ort.Tensor('int64', BigInt64Array.from({ length: count }, (_, i) => BigInt(token(position + i))), [1, count]),
      attention_mask: new ort.Tensor('int64', new BigInt64Array(position + count).fill(1n), [1, position + count]),
      position_ids: new ort.Tensor('int64', BigInt64Array.from({ length: count }, (_, i) => BigInt(position + i)), [1, count]),
      audio_features: noAudio, audio_out_codes: noCodes, logits_to_keep: new ort.Tensor('int64', BigInt64Array.from([BigInt(keep)]), [1])
    }, ['logits', ...caches.map(present)]);
    const resolved = performance.now();
    const logits = await result.logits.getData() as Float32Array;
    const ended = performance.now();
    timingActive = false;
    result.logits.dispose();
    const kernels = timed ? await collectTimes() : new Map();
    const counts = Object.fromEntries(Object.keys(counters).map(k => [k, Math.round((counters[k as keyof Counters] - before[k as keyof Counters]) * 10) / 10]));
    const next = Object.fromEntries(caches.map(name => [name, result[present(name)]!]));
    return { cpuMs: resolved - started, gpuTailMs: ended - resolved, ms: ended - started, counts, kernels, next, logits };
  }
  const release = (state: Record<string, ort.Tensor>) => { for (const t of Object.values(state)) if (t.location === 'gpu-buffer') t.dispose(); };
  let base = empty(), position = 0;
  for (const chunk of [300, 300]) {
    const { next } = await step(base, chunk, position, 1);
    release(base); base = next; position += chunk;
  }
  const probes: Record<string, unknown[]> = {};
  const kernels: Record<string, { name: string; ms: number; passes: number }[]> = {};
  for (const m of [1, 2, 3, 4, 8, 16]) {
    const warm = await step(base, m, position, m);  // compiles this shape's pipelines
    release(warm.next);
    const sum = new Map<string, { ms: number; passes: number }>();
    for (let i = 0; i < 3; i++) {
      const r = await step(base, m, position, m, true);
      (probes[`m${m}`] ??= []).push({ ms: +r.ms.toFixed(1), cpuMs: +r.cpuMs.toFixed(1), gpuTailMs: +r.gpuTailMs.toFixed(1), ...r.counts });
      for (const [name, value] of r.kernels) {
        const entry = sum.get(name) ?? { ms: 0, passes: 0 };
        entry.ms += value.ms / 3; entry.passes += value.passes / 3;
        sum.set(name, entry);
      }
      release(r.next);
    }
    kernels[`m${m}`] = [...sum].map(([name, v]) => ({ name, ms: +v.ms.toFixed(3), passes: +v.passes.toFixed(1) })).sort((a, b) => b.ms - a.ms);
    await event('probe', { m, runs: probes[`m${m}`], gpuMs: +kernels[`m${m}`].reduce((s, k) => s + k.ms, 0).toFixed(2),
      top: kernels[`m${m}`].slice(0, 6) });
  }
  // Numerics: the logits of position p computed alone (1 token) vs as the first of two tokens (keep 2, row 0).
  const numerics: unknown[] = [];
  let state = base, at = position;
  for (let i = 0; i < 8; i++) {
    const one = await step(state, 1, at, 1);
    const two = await step(state, 2, at, 2);
    const width = one.logits.length, row0 = two.logits.subarray(0, width);
    let maxAbs = 0, argOne = 0, argTwo = 0;
    for (let v = 0; v < width; v++) {
      maxAbs = Math.max(maxAbs, Math.abs(one.logits[v]! - row0[v]!));
      if (one.logits[v]! > one.logits[argOne]!) argOne = v;
      if (row0[v]! > row0[argTwo]!) argTwo = v;
    }
    numerics.push({ position: at, maxAbs: +maxAbs.toFixed(4), topLogit: +one.logits[argOne]!.toFixed(3), argmaxAgrees: argOne === argTwo });
    release(two.next);
    if (state !== base) release(state);
    state = one.next; at += 1;
  }
  if (state !== base) release(state);
  release(base);
  await post('/runcost', { variant: config.variant, timestamps: Boolean(timing), probes, kernels, numerics,
    shaders: Object.fromEntries(shaderHeads) });
  await session.release();
  await event('page-done');
} catch (error) {
  await event('page-failed', { error: String((error as Error)?.stack ?? error) });
}
