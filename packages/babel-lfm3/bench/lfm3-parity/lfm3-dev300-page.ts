// Dev-only experiment-7 dev300 page (bundled by run-lfm3-dev300.mjs; never shipped): Python log-mel features ->
// gigaam-connector.fp16.onnx on ORT 1.30 WebGPU -> @nominy/babel-lfm3/runtime, one clip at a time. The
// python-embeddings variant feeds the CUDA connector's embeddings instead (isolates the decoder).
import * as ort from '@nominy/babel-lfm3/ort-webgpu';
import { LFM3_HIDDEN_SIZE, type Lfm3Decoder } from '@nominy/babel-lfm3/helpers';
import { createLfm3Decoder } from '@nominy/babel-lfm3/runtime';
import { adapterInfo, download, event, post, stopRequested, tokenReporter } from './page-common';

interface Dev300Clip { clipId: string; name: string; duration: number; melFrames: number; audioTokens: number }
interface Dev300Config {
  variant: string; embeddings: 'browser' | 'python'; connector: string;
  /** A static-KV graph (make_lfm3_capture_graph.py --static-kv) and its geometry. */
  decoder: { graph: string; externalData: { path: string; url: string }[]; staticKv: { maxPositions: number; localWindow: number } };
  clips: Dev300Clip[]; warmup: Dev300Clip | null;
  /** Clip names whose raw step-0 decoder logits are posted to /logits (precision diagnostics). */
  logitsClips: string[];
}


// Diagnostics: every WGSL program ORT 1.30 compiles (its WebGPU EP generates them inside the WASM and creates them
// through this API), posted to /shaders at the end so the kernels' accumulation types can be inspected.
const shaders = new Map<string, number>();
const createShaderModule = GPUDevice.prototype.createShaderModule;
GPUDevice.prototype.createShaderModule = function (descriptor: GPUShaderModuleDescriptor) {
  shaders.set(descriptor.code, (shaders.get(descriptor.code) ?? 0) + 1);
  return createShaderModule.call(this, descriptor);
};

/** Each model is downloaded inside its own function so its bytes are collectable once the session exists. */
async function loadConnector(url: string): Promise<ort.InferenceSession> {
  const bytes = await download(url, 'connector');
  return ort.InferenceSession.create(new Uint8Array(bytes), { executionProviders: ['webgpu'], graphOptimizationLevel: 'all' });
}
async function loadDecoder(config: Dev300Config['decoder']): Promise<Lfm3Decoder> {
  const [textAssets, vocab, graph, ...data] = await Promise.all([
    download('/assets/lfm3-text.json', 'lfm3-text.json'), download('/assets/lfm3-vocab.bin', 'lfm3-vocab.bin'),
    download(config.graph, 'graph'), ...config.externalData.map(file => download(file.url, file.path))]);
  return createLfm3Decoder({ textAssets, vocab, graph, staticKv: config.staticKv,
    externalData: config.externalData.map((file, index) => ({ path: file.path, data: data[index] })) },
    { wasmPaths: '/ort/' });
}

/** Connector rows vs the CUDA connector's rows: max/mean abs difference and the worst row cosine. */
function embeddingError(browser: Float32Array, python: Float32Array) {
  const rowsMatch = browser.length === python.length;
  let maxAbs = 0, sumAbs = 0, minRowCosine = 1;
  const rows = Math.min(browser.length, python.length) / LFM3_HIDDEN_SIZE;
  for (let row = 0; row < rows; row++) {
    let dot = 0, a2 = 0, b2 = 0;
    for (let i = row * LFM3_HIDDEN_SIZE; i < (row + 1) * LFM3_HIDDEN_SIZE; i++) {
      const a = browser[i], b = python[i], diff = Math.abs(a - b);
      if (diff > maxAbs || Number.isNaN(diff)) maxAbs = Number.isNaN(diff) ? Infinity : diff;
      sumAbs += diff; dot += a * b; a2 += a * a; b2 += b * b;
    }
    minRowCosine = Math.min(minRowCosine, dot / Math.sqrt(a2 * b2));
  }
  return { rowsMatch, maxAbs, meanAbs: sumAbs / Math.max(1, rows * LFM3_HIDDEN_SIZE), minRowCosine };
}

try {
  const config: Dev300Config = await (await fetch('/config.json')).json(); // written by run-lfm3-dev300.mjs
  await event('page-start', { adapter: await adapterInfo(), userAgent: navigator.userAgent, variant: config.variant, pending: config.clips.length });
  ort.env.wasm.wasmPaths = '/ort/';
  ort.env.wasm.numThreads = 1;
  const t0 = performance.now();
  const connector = await loadConnector(config.connector);
  const connectorLoadMs = performance.now() - t0;
  await event('connector-session', { loadMs: Math.round(connectorLoadMs), inputs: connector.inputNames, outputs: connector.outputNames });
  const t1 = performance.now();
  const decoder = await loadDecoder(config.decoder);
  await event('session', { connectorLoadMs: Math.round(connectorLoadMs), decoderLoadMs: Math.round(performance.now() - t1) });
  const controller = new AbortController();
  const poll = setInterval(() => { void stopRequested().then(stop => { if (stop) controller.abort(new DOMException('stop requested', 'AbortError')); }); }, 1000);

  async function transcribe(clip: Dev300Clip, durationSeconds: number, onToken?: (index: number, id: number) => void) {
    const features = new Uint16Array(await download(`/data/features/${clip.name}.f16`, `features ${clip.name}`));
    const python = new Float32Array(await download(`/data/embeddings/${clip.name}.f32`, `embeddings ${clip.name}`));
    if (features.length !== 64 * clip.melFrames) throw new Error(`${clip.clipId}: features ${features.length} != 64 x ${clip.melFrames}`);
    const c0 = performance.now();
    const outputs = await connector.run({
      features: new ort.Tensor('float16', features, [1, 64, clip.melFrames]),
      feature_lengths: new ort.Tensor('int64', BigInt64Array.from([BigInt(clip.melFrames)]), [1]),
      audio_token_count: new ort.Tensor('int64', BigInt64Array.from([BigInt(clip.audioTokens)]), [1])
    }, ['audio_embeddings']);
    const browser = await outputs.audio_embeddings.getData() as Float32Array;
    outputs.audio_embeddings.dispose();
    const connectorMs = performance.now() - c0;
    const embedding = embeddingError(browser, python);
    const input = config.embeddings === 'browser' ? browser : python;
    if (input.length !== clip.audioTokens * LFM3_HIDDEN_SIZE) throw new Error(`${clip.clipId}: ${input.length / LFM3_HIDDEN_SIZE} rows for ${clip.audioTokens} placeholders`);
    const g0 = performance.now();
    let firstTokenMs: number | null = null, logits0: Float32Array | null = null;
    const result = await decoder.generate(input, durationSeconds, { signal: controller.signal, onToken: token => {
      firstTokenMs ??= performance.now() - g0;
      onToken?.(token.index, token.id);
    }, onLogits: (logits, step) => { if (step === 0 && config.logitsClips.includes(clip.name)) logits0 = logits; } });
    if (logits0) await (await fetch(`/logits?clip=${encodeURIComponent(clip.name)}`, { method: 'POST', body: logits0 })).arrayBuffer();
    return { result, embedding, timings: { connectorMs, ...result.timings, firstTokenMs, totalMs: performance.now() - c0 } };
  }

  try {
    if (config.warmup) {
      // Shader compilation and first-run allocation of both graphs, timed separately from the evaluated clips.
      const warm = await transcribe(config.warmup, 0);
      await event('warmup', { clip: config.warmup.clipId, tokens: warm.result.ids.length, timings: warm.timings });
    }
    for (const [index, clip] of config.clips.entries()) {
      if (await stopRequested()) { await event('stopped', { before: clip.clipId }); break; }
      await event('clip-start', { clip: clip.name, clipId: clip.clipId, index, total: config.clips.length, maxNewTokens: decoder.maxNewTokens(clip.duration) });
      const { result, embedding, timings } = await transcribe(clip, clip.duration, tokenReporter(clip.name));
      await post('/result', { clipId: clip.clipId, name: clip.name, duration: clip.duration, hypothesis: result.text, ids: result.ids,
        stoppedBy: result.stoppedBy, tokens: result.ids.length, audioTokens: clip.audioTokens, embedding, timings });
    }
  } finally {
    clearInterval(poll);
    await decoder.release();
    await connector.release();
  }
  await post('/shaders', [...shaders].map(([code, count]) => ({ code, count })));
  await event('page-done');
} catch (error) {
  const aborted = error instanceof DOMException && error.name === 'AbortError';
  await event(aborted ? 'stopped' : 'page-failed', { error: String((error as Error)?.stack ?? error) });
}
