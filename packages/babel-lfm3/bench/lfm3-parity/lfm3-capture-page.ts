// Dev-only probe (bundled by run-lfm3-spec.mjs --capture; never shipped): can the LFM3 decode step run under ORT
// WebGPU graph capture (record the step's GPU commands once, replay them), and what does it save per token?
// Uses the capture-friendly graph (babel_experiment/scripts/make_lfm3_capture_graph.py: audio rows via Gather/Where and
// an `audio_index` input instead of NonZero/ScatterND; no audio-output branch). Static decode step: KV caches are
// fixed [1, 4, MAX, 128] GPU buffers passed as past and fetched as present (GQA's shared-buffer mode), attention_mask
// [1, MAX] marks the valid positions, every input/output is a preallocated GPU buffer (graph capture requires external
// buffers for all of them) and input_ids/position_ids/attention_mask are rewritten in place; present conv states are
// copied back into the past conv buffers after each step. Prefill and the reference (ordinary dynamic decoding) run in
// a second, uncaptured session (the probe holds the weights twice).
import * as ort from '@nominy/babel-lfm3/ort-webgpu';
import { download, event, post } from './page-common';

interface CaptureConfig {
  decoder: { graph: string; externalData: { path: string; url: string }[] }; variant: string; steps: number;
  /** Element type of the rewritten graph's audio_index input. */
  audioIndexType: 'int64' | 'int32';
  /** Run the static shared-buffer decode in a session without graph capture (isolates aliasing from capture). */
  staticOnly: boolean;
}

const MAX = 1024, PREFILL = 600, CONV_BYTES = 2048 * 7 * 2, KV_ROW = 128 * 2, VOCAB = 128000;

// Diagnostics: which kernel builds a bind group with a missing buffer (graph capture binds every tensor explicitly).
const shaderOf = new WeakMap<object, string>(), layoutOwner = new WeakMap<object, string>(), missing: unknown[] = [];
const createShaderModule = GPUDevice.prototype.createShaderModule;
GPUDevice.prototype.createShaderModule = function (descriptor) {
  const module = createShaderModule.call(this, descriptor);
  shaderOf.set(module, descriptor.code);
  return module;
};
for (const name of ['createComputePipeline', 'createComputePipelineAsync'] as const) {
  const original = GPUDevice.prototype[name] as (descriptor: GPUComputePipelineDescriptor) => unknown;
  (GPUDevice.prototype as unknown as Record<string, unknown>)[name] = function (this: GPUDevice, descriptor: GPUComputePipelineDescriptor) {
    const tag = (pipeline: unknown) => {
      const getLayout = (pipeline as GPUComputePipeline).getBindGroupLayout.bind(pipeline as GPUComputePipeline);
      (pipeline as { getBindGroupLayout: (index: number) => GPUBindGroupLayout }).getBindGroupLayout = (index: number) => {
        const layout = getLayout(index);
        layoutOwner.set(layout, (shaderOf.get(descriptor.compute.module as object) ?? '').replace(/\s+/g, ' ').slice(0, 700));
        return layout;
      };
      return pipeline;
    };
    // Explicit pipeline layouts: every bind group layout of this pipeline belongs to its shader.
    const layouts = descriptor.layout && descriptor.layout !== 'auto' ? groupLayoutsOf.get(descriptor.layout as object) ?? [] : [];
    for (const layout of layouts) layoutOwner.set(layout, (shaderOf.get(descriptor.compute.module as object) ?? '').replace(/\s+/g, ' ').slice(0, 700));
    const result = original.call(this, descriptor);
    return result instanceof Promise ? result.then(tag) : tag(result);
  };
}
const groupLayoutsOf = new WeakMap<object, readonly GPUBindGroupLayout[]>();
const createPipelineLayout = GPUDevice.prototype.createPipelineLayout;
GPUDevice.prototype.createPipelineLayout = function (descriptor) {
  const layout = createPipelineLayout.call(this, descriptor);
  groupLayoutsOf.set(layout, [...descriptor.bindGroupLayouts] as GPUBindGroupLayout[]);
  return layout;
};
const createBindGroup = GPUDevice.prototype.createBindGroup;
GPUDevice.prototype.createBindGroup = function (descriptor) {
  const entries = [...descriptor.entries] as GPUBindGroupEntry[];
  const bad = entries.filter(entry => entry.resource && typeof entry.resource === 'object' && 'buffer' in entry.resource && !entry.resource.buffer);
  if (bad.length && missing.length < 5) {
    missing.push({ bindings: bad.map(entry => entry.binding), entries: entries.length, kernel: layoutOwner.get(descriptor.layout) ?? 'unknown layout' });
  }
  return createBindGroup.call(this, descriptor);
};

try {
  const config: CaptureConfig = await (await fetch('/config.json')).json();
  ort.env.wasm.wasmPaths = '/ort/';
  ort.env.wasm.numThreads = 1;
  const [graph, ...data] = await Promise.all([download(config.decoder.graph, 'graph'), ...config.decoder.externalData.map(f => download(f.url, f.path))]);
  const externalData = config.decoder.externalData.map((f, i) => ({ path: f.path, data: new Uint8Array(data[i]!) }));
  const create = (capture: boolean) => ort.InferenceSession.create(new Uint8Array(graph), { executionProviders: ['webgpu'],
    graphOptimizationLevel: 'all', externalData, preferredOutputLocation: 'gpu-buffer', enableGraphCapture: capture });
  const session = await create(false);
  const capture = await create(!config.staticOnly);
  const device = await ort.env.webgpu.device as GPUDevice;
  const caches = session.inputNames.filter(name => name.startsWith('past_'));
  const kvNames = caches.filter(name => name.startsWith('past_key_values')), convNames = caches.filter(name => name.startsWith('past_conv'));
  const present = (name: string) => name.replace(/^past_key_values\./, 'present.').replace(/^past_conv\./, 'present_conv.');
  const token = (position: number) => 1000 + (position * 37) % 900;
  const argmax = (logits: Float32Array) => { let best = 0; for (let i = 1; i < logits.length; i++) if (logits[i]! > logits[best]!) best = i; return best; };
  const median = (values: number[]) => values.slice(1).sort((a, b) => a - b)[(values.length - 1) >> 1];

  // 1. Dynamic prefill (uncaptured session) from empty caches; no audio placeholders, one dummy audio row.
  const empty: Record<string, ort.Tensor> = Object.fromEntries(caches.map(name => [name, name.startsWith('past_conv')
    ? new ort.Tensor('float16', new Uint16Array(2048 * 7), [1, 2048, 7]) : new ort.Tensor('float16', new Uint16Array(0), [1, 4, 0, 128])]));
  const dummyAudio = new ort.Tensor('float32', new Float32Array(2048), [1, 2048]);
  const keepOne = new ort.Tensor('int64', BigInt64Array.from([1n]), [1]);
  // Audio inputs only when the graph has them (text-only probe graphs do not); `audioIndexType` from the config.
  const audio = session.inputNames.includes('audio_index'), int32Index = config.audioIndexType === 'int32';
  const indexTensor = (length: number) => int32Index ? new ort.Tensor('int32', new Int32Array(length), [1, length])
    : new ort.Tensor('int64', new BigInt64Array(length), [1, length]);
  const dynamicFeeds = (state: Record<string, ort.Tensor>, tokens: number[], position: number) => ({ ...state,
    input_ids: new ort.Tensor('int64', BigInt64Array.from(tokens, BigInt), [1, tokens.length]),
    attention_mask: new ort.Tensor('int64', new BigInt64Array(position + tokens.length).fill(1n), [1, position + tokens.length]),
    position_ids: new ort.Tensor('int64', BigInt64Array.from(tokens, (_, i) => BigInt(position + i)), [1, tokens.length]),
    ...audio ? { audio_index: indexTensor(tokens.length), audio_features: dummyAudio } : {}, logits_to_keep: keepOne });
  const prefill = await session.run(dynamicFeeds(empty, Array.from({ length: PREFILL }, (_, i) => token(i)), 0), ['logits', ...caches.map(present)]);
  const first = argmax(await prefill.logits.getData() as Float32Array);
  await event('prefill', { first });

  // 2. Reference: ordinary dynamic decoding (uncaptured) for `steps` tokens.
  let state: Record<string, ort.Tensor> = Object.fromEntries(caches.map(name => [name, prefill[present(name)]!]));
  const reference: number[] = [], referenceMs: number[] = [];
  let next = first;
  for (let step = 0; step < config.steps; step++) {
    const started = performance.now();
    const out = await session.run(dynamicFeeds(state, [next], PREFILL + step), ['logits', ...caches.map(present)]);
    next = argmax(await out.logits.getData() as Float32Array);
    referenceMs.push(performance.now() - started);
    reference.push(next);
    out.logits.dispose();
    if (step > 0) for (const t of Object.values(state)) t.dispose();
    state = Object.fromEntries(caches.map(name => [name, out[present(name)]!]));
  }
  await event('reference', { tokens: reference.slice(0, 12), msMedian: median(referenceMs) });

  // 3. Static buffers filled from the prefill caches (KV per head: [1,4,P,128] -> [1,4,MAX,128]).
  const buffer = (size: number) => device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
  const kv = Object.fromEntries(kvNames.map(name => [name, buffer(4 * MAX * KV_ROW)]));
  const convIn = Object.fromEntries(convNames.map(name => [name, buffer(CONV_BYTES)]));
  const convOut = Object.fromEntries(convNames.map(name => [name, buffer(CONV_BYTES)]));
  const fill = device.createCommandEncoder();
  for (const name of kvNames) {
    const source = prefill[present(name)]!.gpuBuffer;
    for (let head = 0; head < 4; head++) fill.copyBufferToBuffer(source, head * PREFILL * KV_ROW, kv[name]!, head * MAX * KV_ROW, PREFILL * KV_ROW);
  }
  for (const name of convNames) fill.copyBufferToBuffer(prefill[present(name)]!.gpuBuffer, 0, convIn[name]!, 0, CONV_BYTES);
  device.queue.submit([fill.finish()]);
  const ids = buffer(8), positions = buffer(8), mask = buffer(MAX * 8), logits = buffer(VOCAB * 4);
  const audioRow = buffer(2048 * 4), audioIndex = buffer(8), keep = buffer(8);
  device.queue.writeBuffer(keep, 0, BigInt64Array.from([1n]));
  const mask64 = new BigInt64Array(MAX);
  mask64.fill(1n, 0, PREFILL);
  device.queue.writeBuffer(mask, 0, mask64);
  const gpu = (b: GPUBuffer, dataType: 'int64' | 'int32' | 'float16' | 'float32', dims: number[]) => ort.Tensor.fromGpuBuffer(b, { dataType, dims });
  const feeds: Record<string, ort.Tensor> = { input_ids: gpu(ids, 'int64', [1, 1]), position_ids: gpu(positions, 'int64', [1, 1]),
    attention_mask: gpu(mask, 'int64', [1, MAX]), logits_to_keep: gpu(keep, 'int64', [1]),
    ...audio ? { audio_features: gpu(audioRow, 'float32', [1, 2048]), audio_index: gpu(audioIndex, int32Index ? 'int32' : 'int64', [1, 1]) } : {} };
  const fetches: Record<string, ort.Tensor> = { logits: gpu(logits, 'float32', [1, 1, VOCAB]) };
  for (const name of kvNames) { feeds[name] = gpu(kv[name]!, 'float16', [1, 4, MAX, 128]); fetches[present(name)] = feeds[name]!; }
  for (const name of convNames) { feeds[name] = gpu(convIn[name]!, 'float16', [1, 2048, 7]); fetches[present(name)] = gpu(convOut[name]!, 'float16', [1, 2048, 7]); }
  const readback = device.createBuffer({ size: VOCAB * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });

  // 4. Captured decoding: the first run records, later runs replay.
  const captured: number[] = [], capturedMs: number[] = [], cpuMs: number[] = [];
  next = first;
  for (let step = 0; step < config.steps; step++) {
    const position = PREFILL + step;
    const started = performance.now();
    device.queue.writeBuffer(ids, 0, BigInt64Array.from([BigInt(next)]));
    device.queue.writeBuffer(positions, 0, BigInt64Array.from([BigInt(position)]));
    device.queue.writeBuffer(mask, position * 8, BigInt64Array.from([1n]));
    await capture.run(feeds, fetches);
    cpuMs.push(performance.now() - started);
    const copy = device.createCommandEncoder();
    for (const name of convNames) copy.copyBufferToBuffer(convOut[name]!, 0, convIn[name]!, 0, CONV_BYTES);
    copy.copyBufferToBuffer(logits, 0, readback, 0, VOCAB * 4);
    device.queue.submit([copy.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    next = argmax(new Float32Array(readback.getMappedRange().slice(0)));
    readback.unmap();
    capturedMs.push(performance.now() - started);
    captured.push(next);
  }
  const diverged = captured.findIndex((id, i) => id !== reference[i]);
  await post('/capture', { variant: config.variant, steps: config.steps, referenceMsMedian: median(referenceMs), capturedMsMedian: median(capturedMs),
    capturedCpuMsMedian: median(cpuMs), firstCapturedMs: capturedMs[0], identicalTokens: diverged === -1 ? config.steps : diverged,
    reference: reference.slice(0, 24), captured: captured.slice(0, 24) });
  await event('page-done');
} catch (error) {
  await event('page-failed', { error: String((error as Error)?.stack ?? error).slice(0, 300), missing });
}
