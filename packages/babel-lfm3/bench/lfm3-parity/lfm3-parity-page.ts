// Dev-only parity page (bundled by run-lfm3-parity.mjs with esbuild; never shipped). Runs @nominy/babel-lfm3/runtime
// on ORT 1.30 WebGPU over the harness's fixed audio_features clips and POSTs progress/results to the local harness server.
import { LFM3_HIDDEN_SIZE, lfm3SuppressMask } from '@nominy/babel-lfm3/helpers';
import { createLfm3Decoder } from '@nominy/babel-lfm3/runtime';
import { adapterInfo, download, event, post, stopRequested, tokenReporter } from './page-common';

interface ParityClip { name: string; rows: number; durationSeconds: number; file: string; sha256: string }
/** `graph`: a static-KV graph (make_lfm3_capture_graph.py --static-kv) with its `staticKv` geometry. */
interface ParityConfig { clips: ParityClip[]; warmup: ParityClip | null; graph: string; externalData: { path: string; url: string }[];
  staticKv: { maxPositions: number; localWindow: number } }

try {
  const config: ParityConfig = await (await fetch('/config.json')).json(); // written by run-lfm3-parity.mjs
  await event('page-start', { adapter: await adapterInfo(), userAgent: navigator.userAgent, clips: config.clips.map(clip => clip.name) });
  const t0 = performance.now();
  const [textAssets, vocab, graph, ...data] = await Promise.all([
    download('/assets/lfm3-text.json', 'lfm3-text.json'), download('/assets/lfm3-vocab.bin', 'lfm3-vocab.bin'),
    download(config.graph, 'graph'), ...config.externalData.map(file => download(file.url, file.path))]);
  const fetchMs = performance.now() - t0;
  const externalData = config.externalData.map((file, index) => ({ path: file.path, data: data[index] }));
  const decoder = await createLfm3Decoder({ textAssets, vocab, graph, externalData, staticKv: config.staticKv }, { wasmPaths: '/ort/' });
  const createMs = performance.now() - t0 - fetchMs;
  await event('session', { fetchMs: Math.round(fetchMs), createMs: Math.round(createMs) });
  const controller = new AbortController();
  let suppressed: Uint8Array | null = null;
  const poll = setInterval(() => { void stopRequested().then(stop => { if (stop) controller.abort(new DOMException('stop requested', 'AbortError')); }); }, 1000);
  const features = async (clip: ParityClip) => {
    const values = new Float32Array(await download(`/features/${clip.file}`, clip.name));
    if (values.length !== clip.rows * LFM3_HIDDEN_SIZE) throw new Error(`${clip.name}: expected ${clip.rows} rows`);
    return values;
  };
  try {
    if (config.warmup) {
      // Shader compilation and first-run allocation, timed separately from the parity clips.
      const warm = await decoder.generate(await features(config.warmup), config.warmup.durationSeconds, { signal: controller.signal });
      await event('warmup', { clip: config.warmup.name, tokens: warm.ids.length, timings: warm.timings });
    }
    for (const [index, clip] of config.clips.entries()) {
      if (await stopRequested()) { await event('stopped', { before: clip.name }); break; }
      const audio = await features(clip);
      await event('clip-start', { clip: clip.name, index, total: config.clips.length, maxNewTokens: decoder.maxNewTokens(clip.durationSeconds) });
      const started = performance.now();
      let firstTokenMs: number | null = null, firstLogits: Float32Array | null = null;
      const top2Gaps: number[] = [];
      const reportToken = tokenReporter(clip.name);
      const result = await decoder.generate(audio, clip.durationSeconds, { signal: controller.signal, onToken: token => {
        firstTokenMs ??= performance.now() - started;
        reportToken(token.index, token.id);
      }, onLogits: (logits, step) => {
        // Same statistic as the Python reference: top-1 minus top-2 after suppression (~0.2 ms per step).
        let first = -Infinity, second = -Infinity;
        const mask = suppressed ??= lfm3SuppressMask(decoder.assets.suppressIds, logits.length);
        for (let i = 0; i < logits.length; i++) {
          if (mask[i]) continue;
          const value = logits[i];
          if (value > first) { second = first; first = value; } else if (value > second) second = value;
        }
        top2Gaps.push(first - second);
        if (step === 0) firstLogits = logits;
      } });
      if (firstLogits) await (await fetch(`/logits?clip=${encodeURIComponent(clip.name)}`, { method: 'POST', body: firstLogits })).arrayBuffer();
      await post('/result', { clip: clip.name, featuresSha256: clip.sha256, ids: result.ids, text: result.text,
        stoppedBy: result.stoppedBy, stopId: result.stopId, promptTokens: result.promptTokens, maxNewTokens: result.maxNewTokens,
        top2Gaps, timings: { ...result.timings, firstTokenMs, totalMs: performance.now() - started } });
    }
  } finally {
    clearInterval(poll);
    await decoder.release();
  }
  await event('page-done');
} catch (error) {
  const aborted = error instanceof DOMException && error.name === 'AbortError';
  await event(aborted ? 'stopped' : 'page-failed', { error: String((error as Error)?.stack ?? error) });
}
