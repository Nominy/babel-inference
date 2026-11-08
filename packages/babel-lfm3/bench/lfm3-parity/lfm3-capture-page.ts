// Dev-only probe (bundled by run-lfm3-spec.mjs --capture; never shipped): the hybrid static-KV LFM3 decoder graph
// (babel_experiment/scripts/make_lfm3_capture_graph.py --static-kv) under graph capture, teacher-forced against the
// original decoder graph (reference.onnx beside it: growing KV cache, no capture = production semantics).
// Hybrid: global layers = GroupQueryAttention over static [1, 4, MAX, 128] caches (past = present buffer), local layers =
// explicit attention over [1, 4, W, 128] ring caches (slot = position mod W) whose new rows come back as new_kv.N.* and
// are copied into the ring after each run; local_key_positions [1, W] holds each slot's position (-1e9 empty).
// Prefill runs uncaptured (gpu_graph_id -1), one-token steps captured (gpu_graph_id 1). Reports per-step max |logit
// difference| and argmax agreement by position bucket, and ms/step of both.
import * as ort from '@nominy/babel-lfm3/ort-webgpu';
import { download, event, post } from './page-common';

interface CaptureConfig { decoder: { graph: string; externalData: { path: string; url: string }[] }; variant: string; steps: number; prefill: number }

const MAX = 4096, W = 256, VOCAB = 128000, HIDDEN = 2048, CONV_BYTES = HIDDEN * 7 * 2, ROW = 128 * 2, EMPTY = -1e9;
const uncaptured = { extra: { gpu_graph_id: '-1' } } as ort.InferenceSession.RunOptions;
const captured = { extra: { gpu_graph_id: '1' } } as ort.InferenceSession.RunOptions;

try {
  const config: CaptureConfig = await (await fetch('/config.json')).json();
  ort.env.wasm.wasmPaths = '/ort/';
  ort.env.wasm.numThreads = 1;
  const referenceUrl = config.decoder.graph.replace(/[^/]+$/, 'reference.onnx');
  const [graph, reference, ...data] = await Promise.all([download(config.decoder.graph, 'graph'), download(referenceUrl, 'reference'),
    ...config.decoder.externalData.map(f => download(f.url, f.path))]);
  const externalData = config.decoder.externalData.map((f, i) => ({ path: f.path, data: new Uint8Array(data[i]!) }));
  const sessionA = await ort.InferenceSession.create(new Uint8Array(reference), { executionProviders: ['webgpu'], graphOptimizationLevel: 'all',
    externalData, preferredOutputLocation: 'gpu-buffer' });
  // The EP entry must be an object: only then does session-options.ts pass enableGraphCapture to the native WebGPU EP.
  const sessionB = await ort.InferenceSession.create(new Uint8Array(graph), { executionProviders: [{ name: 'webgpu' }], graphOptimizationLevel: 'all',
    externalData, preferredOutputLocation: 'gpu-buffer', enableGraphCapture: true });
  const device = await ort.env.webgpu.device as GPUDevice;
  const buffer = (size: number) => device.createBuffer({ size: Math.max(16, Math.ceil(size / 16) * 16), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
  const gpu = (b: GPUBuffer, dataType: 'int64' | 'int32' | 'float16' | 'float32', dims: number[]) => ort.Tensor.fromGpuBuffer(b, { dataType, dims });
  const token = (position: number) => 1000 + (position * 37) % 900;

  // A: the original graph exactly as the shipped runtime drives it (growing caches, CPU inputs).
  const cachesA = sessionA.inputNames.filter(name => name.startsWith('past_'));
  const presentA = (name: string) => name.replace(/^past_key_values\./, 'present.').replace(/^past_conv\./, 'present_conv.');
  const feedsA: Record<string, ort.Tensor> = {};
  for (const name of cachesA) feedsA[name] = name.startsWith('past_conv') ? new ort.Tensor('float16', new Uint16Array(HIDDEN * 7), [1, HIDDEN, 7]) : new ort.Tensor('float16', new Uint16Array(0), [1, 4, 0, 128]);
  async function runA(start: number, tokens: number[]): Promise<Float32Array> {
    const result = await sessionA.run({ ...feedsA, input_ids: new ort.Tensor('int64', BigInt64Array.from(tokens, BigInt), [1, tokens.length]),
      attention_mask: new ort.Tensor('int64', new BigInt64Array(start + tokens.length).fill(1n), [1, start + tokens.length]),
      position_ids: new ort.Tensor('int64', BigInt64Array.from(tokens, (_, i) => BigInt(start + i)), [1, tokens.length]),
      audio_features: new ort.Tensor('float32', new Float32Array(0), [0, HIDDEN]), audio_out_codes: new ort.Tensor('int64', new BigInt64Array(0), [0, 12]),
      logits_to_keep: new ort.Tensor('int64', BigInt64Array.from([1n]), [1]) }, ['logits', ...cachesA.map(presentA)]);
    for (const name of cachesA) { if (feedsA[name]!.location === 'gpu-buffer') feedsA[name]!.dispose(); feedsA[name] = result[presentA(name)]!; }
    const logits = await result.logits!.getData() as Float32Array;
    result.logits!.dispose();
    return logits;
  }

  // B: the hybrid graph with static buffers, as the capture runtime will drive it.
  const globalNames = sessionB.outputNames.filter(name => /^present\.\d+\.key$/.test(name)).map(name => name.split('.')[1]!);
  const localNames = sessionB.outputNames.filter(name => /^new_kv\.\d+\.key$/.test(name)).map(name => name.split('.')[1]!);
  const convNames = sessionB.inputNames.filter(name => name.startsWith('past_conv'));
  const kinds = ['key', 'value'] as const;
  const globalKv = Object.fromEntries(globalNames.flatMap(layer => kinds.map(kind => [`${layer}.${kind}`, buffer(4 * MAX * ROW)])));
  const ring = Object.fromEntries(localNames.flatMap(layer => kinds.map(kind => [`${layer}.${kind}`, buffer(4 * W * ROW)])));
  const convIn = Object.fromEntries(convNames.map(name => [name, buffer(CONV_BYTES)]));
  const convOut = Object.fromEntries(convNames.map(name => [name, buffer(CONV_BYTES)]));
  const seqlens = buffer(4), total = buffer(4), logits = buffer(VOCAB * 4), keep = buffer(8), audioRow = buffer(HIDDEN * 4), slots = buffer(W * 4);
  const slotPositions = new Float32Array(W).fill(EMPTY);
  device.queue.writeBuffer(total, 0, Int32Array.from([MAX]));
  device.queue.writeBuffer(keep, 0, BigInt64Array.from([1n]));
  const shapes = new Map<number, { ids: GPUBuffer; positions: GPUBuffer; newRows: Record<string, GPUBuffer>; feeds: Record<string, ort.Tensor>; fetches: Record<string, ort.Tensor> }>();
  const shape = (S: number) => {
    if (!shapes.has(S)) {
      const ids = buffer(S * 8), positions = buffer(S * 8), audioIndex = buffer(S * 8);
      const newRows = Object.fromEntries(localNames.flatMap(layer => kinds.map(kind => [`${layer}.${kind}`, buffer(4 * S * ROW)])));
      const feeds: Record<string, ort.Tensor> = { input_ids: gpu(ids, 'int64', [1, S]), position_ids: gpu(positions, 'int64', [1, S]),
        audio_index: gpu(audioIndex, 'int64', [1, S]), audio_features: gpu(audioRow, 'float32', [1, HIDDEN]),
        seqlens_k: gpu(seqlens, 'int32', [1]), total_sequence_length: gpu(total, 'int32', []), logits_to_keep: gpu(keep, 'int64', [1]),
        local_key_positions: gpu(slots, 'float32', [1, W]) };
      const fetches: Record<string, ort.Tensor> = { logits: gpu(logits, 'float32', [1, 1, VOCAB]) };
      for (const key of Object.keys(globalKv)) { feeds[`past_key_values.${key}`] = gpu(globalKv[key]!, 'float16', [1, 4, MAX, 128]); fetches[`present.${key}`] = feeds[`past_key_values.${key}`]!; }
      for (const key of Object.keys(ring)) { feeds[`past_key_values.${key}`] = gpu(ring[key]!, 'float16', [1, 4, W, 128]); fetches[`new_kv.${key}`] = gpu(newRows[key]!, 'float16', [1, 4, S, 128]); }
      for (const name of convNames) { feeds[name] = gpu(convIn[name]!, 'float16', [1, HIDDEN, 7]); fetches[name.replace('past_conv.', 'present_conv.')] = gpu(convOut[name]!, 'float16', [1, HIDDEN, 7]); }
      shapes.set(S, { ids, positions, newRows, feeds, fetches });
    }
    return shapes.get(S)!;
  };
  async function runB(start: number, tokens: number[], options: ort.InferenceSession.RunOptions): Promise<Float32Array> {
    const S = tokens.length, run = shape(S);
    device.queue.writeBuffer(run.ids, 0, BigInt64Array.from(tokens, BigInt));
    device.queue.writeBuffer(run.positions, 0, BigInt64Array.from(tokens, (_, i) => BigInt(start + i)));
    device.queue.writeBuffer(seqlens, 0, Int32Array.from([start + S - 1]));
    device.queue.writeBuffer(slots, 0, slotPositions);
    await sessionB.run(run.feeds, run.fetches, options);
    // Commit: conv state, and the last min(S, W) new rows into ring slots (position mod W; contiguous ranges per head).
    const encoder = device.createCommandEncoder();
    for (const name of convNames) encoder.copyBufferToBuffer(convOut[name]!, 0, convIn[name]!, 0, CONV_BYTES);
    for (let j = Math.max(0, S - W); j < S;) {
      const slot = (start + j) % W, count = Math.min(S - j, W - slot);
      for (const key of Object.keys(ring)) for (let head = 0; head < 4; head++) {
        encoder.copyBufferToBuffer(run.newRows[key]!, (head * S + j) * ROW, ring[key]!, (head * W + slot) * ROW, count * ROW);
      }
      for (let i = 0; i < count; i++) slotPositions[slot + i] = start + j + i;
      j += count;
    }
    device.queue.submit([encoder.finish()]);
    const readback = device.createBuffer({ size: VOCAB * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const copy = device.createCommandEncoder();
    copy.copyBufferToBuffer(logits, 0, readback, 0, VOCAB * 4);
    device.queue.submit([copy.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const values = new Float32Array(readback.getMappedRange()).slice();
    readback.destroy();
    return values;
  }

  const argmax = (values: Float32Array) => { let best = 0; for (let i = 1; i < values.length; i++) if (values[i]! > values[best]!) best = i; return best; };
  const steps: { position: number; maxDiff: number; agree: boolean; msA: number; msB: number }[] = [];
  const compare = async (start: number, tokens: number[], options: ort.InferenceSession.RunOptions) => {
    let t = performance.now();
    const la = await runA(start, tokens);
    const msA = performance.now() - t;
    t = performance.now();
    const lb = await runB(start, tokens, options);
    const msB = performance.now() - t;
    let maxDiff = 0;
    for (let i = 0; i < VOCAB; i++) maxDiff = Math.max(maxDiff, Math.abs(la[i]! - lb[i]!));
    steps.push({ position: start + tokens.length - 1, maxDiff, agree: argmax(la) === argmax(lb), msA, msB });
  };
  await compare(0, Array.from({ length: config.prefill }, (_, i) => token(i)), uncaptured);
  for (let step = 0; step < config.steps; step++) await compare(config.prefill + step, [token(config.prefill + step)], captured);
  const median = (values: number[]) => values.slice(1).sort((x, y) => x - y)[(values.length - 1) >> 1];
  const bucket = (from: number, to: number) => {
    const inRange = steps.filter(s => s.position >= from && s.position < to);
    return { positions: `${from}-${to}`, steps: inRange.length, maxDiff: Math.max(0, ...inRange.map(s => s.maxDiff)), argmaxAgree: inRange.filter(s => s.agree).length };
  };
  await post('/capture', { variant: config.variant, prefill: config.prefill, steps: config.steps, prefillStep: steps[0],
    buckets: [bucket(0, 256), bucket(256, 512), bucket(512, MAX)], msAMedian: median(steps.slice(1).map(s => s.msA)), msBMedian: median(steps.slice(1).map(s => s.msB)),
    worst: [...steps].sort((x, y) => y.maxDiff - x.maxDiff).slice(0, 5) });
  await event('page-done');
} catch (error) {
  await event('page-failed', { error: String((error as Error)?.stack ?? error).slice(0, 600) });
}
