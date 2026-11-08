// Dev-only speculative-decoding bench page (bundled by run-lfm3-spec.mjs; never shipped): precomputed LLM-encoder
// embeddings -> @nominy/babel-lfm3/runtime on ORT 1.30 WebGPU, every row decoded greedily and with CTC-drafted
// speculation (alternating which goes first), so outputs and speed compare on the same rows.
import { type Lfm3Decoder, type Lfm3Speculation } from '@nominy/babel-lfm3/helpers';
import { Lfm3BpeEncoder, Lfm3CtcDrafter } from '@nominy/babel-lfm3/draft';
import { createLfm3Decoder } from '@nominy/babel-lfm3/runtime';
import { adapterInfo, download, event, post, stopRequested, tokenReporter } from './page-common';

interface SpecRow { clipId: string; name: string; duration: number; audioTokens: number; ctc: string }
interface SpecConfig {
  variant: string;
  decoder: { graph: string; externalData: { path: string; url: string }[]; staticKv: { maxPositions: number; localWindow: number } };
  rows: SpecRow[]; warmup: SpecRow | null;
  /** (row, mode) pairs already recorded; skipped. */
  done: string[];
  modes: ('greedy' | 'spec')[];
  maxDraftTokens: number; maxRunTokens: number;
  /** Cost of one run vs tokens fed: the row is decoded greedily, then with drafts that are always the true next `k`
   * tokens (every run feeds 1 + k tokens and accepts all), for each k. */
  costCurve: { row: SpecRow; ks: number[]; repeats: number } | null;
}

async function loadDecoder(config: SpecConfig['decoder']): Promise<{ decoder: Lfm3Decoder; vocab: ArrayBuffer }> {
  const [textAssets, vocab, graph, ...data] = await Promise.all([
    download('/assets/lfm3-text.json', 'lfm3-text.json'), download('/assets/lfm3-vocab.bin', 'lfm3-vocab.bin'),
    download(config.graph, 'graph'), ...config.externalData.map(file => download(file.url, file.path))]);
  const decoder = await createLfm3Decoder({ textAssets, vocab: vocab.slice(0), graph, staticKv: config.staticKv,
    externalData: config.externalData.map((file, index) => ({ path: file.path, data: data[index]! })) }, { wasmPaths: '/ort/' });
  await event('decoder', { graphCapture: decoder.graphCapture });
  return { decoder, vocab };
}

try {
  const config: SpecConfig = await (await fetch('/config.json')).json();
  await event('page-start', { adapter: await adapterInfo(), userAgent: navigator.userAgent, variant: config.variant, pending: config.rows.length });
  const t0 = performance.now();
  const { decoder, vocab } = await loadDecoder(config.decoder);
  const encoder = new Lfm3BpeEncoder(vocab, await download('/assets/lfm3-merges.bin', 'lfm3-merges.bin'));
  await event('session', { decoderLoadMs: Math.round(performance.now() - t0) });
  const controller = new AbortController();
  const poll = setInterval(() => { void stopRequested().then(stop => { if (stop) controller.abort(new DOMException('stop requested', 'AbortError')); }); }, 1000);
  const done = new Set(config.done);

  async function decode(row: SpecRow, mode: 'greedy' | 'spec', onToken?: (index: number, id: number) => void) {
    const embeddings = new Float32Array(await download(`/data/embeddings/${row.name}.f32`, `embeddings ${row.name}`));
    const drafter = new Lfm3CtcDrafter(row.ctc, encoder);
    const speculation: Lfm3Speculation | undefined = mode === 'spec'
      ? { draft: (text, maxTokens) => drafter.draft(text, maxTokens), maxDraftTokens: config.maxDraftTokens, maxRunTokens: config.maxRunTokens } : undefined;
    const started = performance.now();
    const result = await decoder.generate(embeddings, row.duration, { signal: controller.signal, speculation,
      onToken: token => onToken?.(token.index, token.id) });
    return { result, totalMs: performance.now() - started };
  }

  try {
    if (config.costCurve) {
      const { row, ks, repeats } = config.costCurve;
      const embeddings = new Float32Array(await download(`/data/embeddings/${row.name}.f32`, `embeddings ${row.name}`));
      const greedy = await decoder.generate(embeddings, row.duration, { signal: controller.signal });
      for (const k of ks) {
        for (let repeat = 0; repeat < repeats; repeat++) {
          let emitted = 0;
          const speculation: Lfm3Speculation | undefined = k === 0 ? undefined
            : { draft: (_text, maxTokens) => greedy.ids.slice(emitted, emitted + Math.min(k, maxTokens)), maxDraftTokens: k, maxRunTokens: 64 };
          const result = await decoder.generate(embeddings, row.duration, { signal: controller.signal, speculation,
            onToken: token => { emitted = token.index + 1; } });
          await post('/curve', { k, repeat, tokens: result.ids.length, identical: result.ids.join() === greedy.ids.join(), timings: result.timings });
        }
      }
    }
    if (config.warmup) {
      // Shader compilation for both run shapes (1 token and multi-token verification), timed apart from the rows.
      for (const mode of config.modes) {
        const warm = await decode(config.warmup, mode);
        await event('warmup', { mode, tokens: warm.result.ids.length, timings: warm.result.timings });
      }
    }
    for (const [index, row] of config.rows.entries()) {
      const order = index % 2 ? [...config.modes].reverse() : config.modes;
      for (const mode of order) {
        if (done.has(`${row.clipId}|${mode}`)) continue;
        if (await stopRequested()) { await event('stopped', { before: row.clipId }); throw new DOMException('stop requested', 'AbortError'); }
        await event('row-start', { clipId: row.clipId, name: row.name, mode, index, total: config.rows.length, maxNewTokens: decoder.maxNewTokens(row.duration) });
        const { result, totalMs } = await decode(row, mode, tokenReporter(`${row.name}:${mode}`));
        await post('/result', { clipId: row.clipId, name: row.name, mode, duration: row.duration, audioTokens: row.audioTokens,
          hypothesis: result.text, ids: result.ids, stoppedBy: result.stoppedBy, tokens: result.ids.length, timings: result.timings, totalMs });
      }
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
