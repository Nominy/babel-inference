// LFM3-Audio text decoder on ONNX Runtime Web 1.30 native WebGPU (npm alias `onnxruntime-web-lfm3`).
// Greedy transcription with the semantics of the PyTorch reference (train_lfm3_connector.Setup.transcribe):
// suppressed ids get -inf, argmax (first maximum), stop after any stop id (not part of ids/text), no repetition
// penalty, max_new_tokens = int(16 + 12 * seconds), text = skip-special decode stripped of surrounding whitespace.
import type * as Ort from './ort-webgpu.mjs';
import { LFM3_HIDDEN_SIZE, Lfm3Detokenizer, lfm3AudioTokenCount, lfm3GreedyToken, lfm3MaxNewTokens,
  lfm3PrefillChunks, lfm3PromptIds, lfm3Speculate, lfm3SuppressMask, parseLfm3TextAssets,
  type Lfm3Decoder, type Lfm3DecoderOptions, type Lfm3DecoderSource, type Lfm3GenerateOptions, type Lfm3Generation } from './helpers.js';
import { Lfm3GpuGreedy } from './gpu-greedy.js';

// Stock/merged decoder cache geometry: past_conv.N fp16 [1, 2048, 7]; past_key_values.N.{key,value} fp16 [1, 4, P, 128].
const CONV_STATE_SHAPE = [1, LFM3_HIDDEN_SIZE, 7] as const;
const KV_HEADS = 4, KV_HEAD_DIM = 128;
const AUDIO_OUT_CODEBOOKS = 12;
const REQUIRED_INPUTS = ['input_ids', 'attention_mask', 'position_ids', 'audio_features', 'audio_out_codes', 'logits_to_keep'] as const;

async function sha256Hex(bytes: ArrayBuffer): Promise<string> {
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  return Array.from(digest, byte => byte.toString(16).padStart(2, '0')).join('');
}

const presentName = (past: string) => past.replace(/^past_key_values\./, 'present.').replace(/^past_conv\./, 'present_conv.');
const throwIfAborted = (signal: AbortSignal | undefined) => {
  if (signal?.aborted) throw signal.reason ?? new DOMException('LFM3 generation aborted.', 'AbortError');
};

/** Loads the text assets and creates the WebGPU decoder session (caches and greedy selection stay on the GPU). */
export async function createLfm3Decoder(source: Lfm3DecoderSource, options: Lfm3DecoderOptions): Promise<Lfm3Decoder> {
  const assets = parseLfm3TextAssets(JSON.parse(new TextDecoder('utf-8').decode(source.textAssets)));
  const vocabSha256 = await sha256Hex(source.vocab);
  if (vocabSha256 !== assets.vocab.sha256) throw new Error('LFM3 vocab does not match lfm3-text.json.');
  const detokenizer = new Lfm3Detokenizer(source.vocab);
  if (detokenizer.count !== assets.vocab.count) throw new Error('LFM3 vocab count does not match lfm3-text.json.');
  const stopIds = new Set(assets.stopIds);

  // Loaded on demand: ORT 1.30 stays a separate instance beside ORT 1.29, and importing the decoder factory
  // does not evaluate the GPU runtime. The package-owned bridge supplies the matching non-ambient 1.30 types.
  const ort: typeof Ort = await import('./ort-webgpu.mjs');
  ort.env.wasm.wasmPaths = options.wasmPaths;
  ort.env.wasm.numThreads = options.numThreads ?? 1;
  // Every fetched output stays on the GPU. Native ORT 1.30 publishes its default device after session creation;
  // greedy selection uses that same device, never the connector runtime's device. hidden_states is not fetched.
  const session = await ort.InferenceSession.create(new Uint8Array(source.graph), {
    executionProviders: ['webgpu'], graphOptimizationLevel: 'all',
    externalData: source.externalData.map(({ path, data }) => ({ path, data: new Uint8Array(data) })),
    preferredOutputLocation: 'gpu-buffer'
  });
  const caches = session.inputNames.filter(name => name.startsWith('past_'));
  const fetches = ['logits', ...caches.map(presentName)];
  let gpuGreedy!: Lfm3GpuGreedy;
  let noCodes!: Ort.Tensor;
  let keepLast!: Ort.Tensor;
  try {
    for (const name of REQUIRED_INPUTS) if (!session.inputNames.includes(name)) throw new Error(`LFM3 decoder graph lacks input ${name}.`);
    for (const name of fetches) {
      if (!session.outputNames.includes(name)) throw new Error(`LFM3 decoder graph lacks output ${name}.`);
    }
    gpuGreedy = await Lfm3GpuGreedy.create(await ort.env.webgpu.device);
    noCodes = new ort.Tensor('int64', new BigInt64Array(0), [0, AUDIO_OUT_CODEBOOKS]);
    keepLast = new ort.Tensor('int64', BigInt64Array.from([1n]), [1]);
  } catch (error) {
    try {
      gpuGreedy?.dispose();
      noCodes?.dispose();
      keepLast?.dispose();
    } finally {
      await session.release();
    }
    throw error;
  }
  let suppress: Uint8Array | null = null;
  let released = false;
  let tail: Promise<unknown> = Promise.resolve();

  /** One decoder run from the cache in `feeds` (left untouched); `keep` = trailing positions with logits. */
  async function forward(feeds: Record<string, Ort.Tensor>, tokens: readonly number[], position: number, audio: Float32Array,
    audioRows: number, keep: number): Promise<{ logits: Ort.Tensor; presents: Record<string, Ort.Tensor> }> {
    const keepTensor = keep === 1 ? keepLast : new ort.Tensor('int64', BigInt64Array.from([BigInt(keep)]), [1]);
    const result = await session.run({
      ...feeds,
      input_ids: new ort.Tensor('int64', BigInt64Array.from(tokens, BigInt), [1, tokens.length]),
      attention_mask: new ort.Tensor('int64', new BigInt64Array(position + tokens.length).fill(1n), [1, position + tokens.length]),
      position_ids: new ort.Tensor('int64', BigInt64Array.from(tokens, (_, i) => BigInt(position + i)), [1, tokens.length]),
      audio_features: new ort.Tensor('float32', audio, [audioRows, LFM3_HIDDEN_SIZE]),
      audio_out_codes: noCodes, logits_to_keep: keepTensor
    }, fetches);
    const presents: Record<string, Ort.Tensor> = {};
    for (const name of caches) presents[name] = result[presentName(name)];
    return { logits: result.logits, presents };
  }

  /** The run's caches become the committed cache. */
  function commit(feeds: Record<string, Ort.Tensor>, presents: Record<string, Ort.Tensor>): void {
    for (const name of caches) {
      const previous = feeds[name];
      feeds[name] = presents[name];
      if (previous.location === 'gpu-buffer') previous.dispose();
    }
  }

  async function run(feeds: Record<string, Ort.Tensor>, tokens: readonly number[], position: number, audio: Float32Array,
    audioRows: number, download: boolean): Promise<Float32Array | Ort.Tensor> {
    const { logits, presents } = await forward(feeds, tokens, position, audio, audioRows, 1);
    commit(feeds, presents);
    if (!download) return logits;
    try {
      return await logits.getData() as Float32Array;
    } finally {
      logits.dispose();
    }
  }

  async function generateNow(audioFeatures: Float32Array, durationSeconds: number,
    { signal, onToken, onLogits, speculation }: Lfm3GenerateOptions): Promise<Lfm3Generation> {
    if (speculation && onLogits) throw new Error('LFM3 speculative decoding does not report per-step logits.');
    if (speculation && (!Number.isSafeInteger(speculation.maxDraftTokens) || speculation.maxDraftTokens < 1 ||
        !Number.isSafeInteger(speculation.maxRunTokens) || speculation.maxRunTokens < 2)) {
      throw new RangeError('LFM3 speculation needs a positive draft limit and room for at least two tokens per run.');
    }
    if (released) throw new Error('The LFM3 decoder was released.');
    if (audioFeatures.length === 0 || audioFeatures.length % LFM3_HIDDEN_SIZE !== 0) {
      throw new RangeError(`LFM3 audio features must be N x ${LFM3_HIDDEN_SIZE} float32 values.`);
    }
    const audioTokens = audioFeatures.length / LFM3_HIDDEN_SIZE;
    const maxNewTokens = lfm3MaxNewTokens(assets, durationSeconds);
    const prompt = lfm3PromptIds(assets, audioTokens);
    throwIfAborted(signal);
    const feeds: Record<string, Ort.Tensor> = {};
    for (const name of caches) {
      feeds[name] = name.startsWith('past_conv')
        ? new ort.Tensor('float16', new Uint16Array(CONV_STATE_SHAPE[0] * CONV_STATE_SHAPE[1] * CONV_STATE_SHAPE[2]), [...CONV_STATE_SHAPE])
        : new ort.Tensor('float16', new Uint16Array(0), [1, KV_HEADS, 0, KV_HEAD_DIM]);
    }
    let logits: Float32Array | Ort.Tensor | null = null;
    try {
      const prefillStart = performance.now();
      const chunks = lfm3PrefillChunks(prompt, assets.prompt.audioToken);
      for (const chunk of chunks) {
        throwIfAborted(signal);
        const rows = chunk.audioEnd - chunk.audioStart;
        logits = await run(feeds, prompt.slice(chunk.start, chunk.end), chunk.start,
          audioFeatures.slice(chunk.audioStart * LFM3_HIDDEN_SIZE, chunk.audioEnd * LFM3_HIDDEN_SIZE), rows,
          Boolean(onLogits) || chunk !== chunks[chunks.length - 1]);
      }
      const prefillMs = performance.now() - prefillStart, decodeStart = performance.now();
      const ids: number[] = [];
      let stopId: number | null = null, decodeRuns = 0, draftedTokens = 0, acceptedTokens = 0;
      const emit = (token: number): boolean => {
        if (stopIds.has(token)) { stopId = token; return false; }
        ids.push(token);
        onToken?.({ id: token, index: ids.length - 1, text: detokenizer.decode(ids) });
        return ids.length < maxNewTokens;
      };
      // First token from the prefill logits.
      const tensor = logits;
      logits = null;
      let first: number;
      if (tensor instanceof Float32Array) {
        suppress ??= lfm3SuppressMask(assets.suppressIds, tensor.length);
        if (suppress.length !== tensor.length) throw new Error('LFM3 logits width changed between runs.');
        onLogits?.(tensor, 0);
        first = lfm3GreedyToken(tensor, suppress);
      } else {
        try {
          if (!tensor || tensor.type !== 'float32') throw new Error('LFM3 GPU greedy selection requires float32 logits.');
          suppress ??= lfm3SuppressMask(assets.suppressIds, tensor.size);
          if (suppress.length !== tensor.size) throw new Error('LFM3 logits width changed between runs.');
          first = await gpuGreedy.select(tensor.gpuBuffer, suppress);
        } finally {
          tensor?.dispose();
        }
      }
      const mask = suppress!;
      let going = emit(first);
      if (!speculation) {
        while (going) {
          throwIfAborted(signal);
          const next = await run(feeds, [ids[ids.length - 1]!], prompt.length + ids.length - 1, new Float32Array(0), 0, Boolean(onLogits));
          decodeRuns++;
          let token: number;
          if (next instanceof Float32Array) {
            onLogits?.(next, ids.length);
            token = lfm3GreedyToken(next, mask);
          } else {
            try {
              token = await gpuGreedy.select(next.gpuBuffer, mask);
            } finally {
              next.dispose();
            }
          }
          going = emit(token);
        }
      } else if (going) {
        const counts = await lfm3Speculate(ids, prompt.length, maxNewTokens, speculation, () => detokenizer.decode(ids), emit,
          async (tokens, position, keep) => {
            const { logits: verified, presents } = await forward(feeds, tokens, position, new Float32Array(0), 0, keep);
            const drop = () => { for (const tensor of Object.values(presents)) tensor.dispose(); };
            try {
              if (verified.type !== 'float32') throw new Error('LFM3 GPU greedy selection requires float32 logits.');
              const selected = await gpuGreedy.selectRows(verified.gpuBuffer, keep, mask);
              return { selected, commit: () => commit(feeds, presents), discard: drop };
            } catch (error) {
              drop();
              throw error;
            } finally {
              verified.dispose();
            }
          }, signal);
        decodeRuns = counts.runs;
        draftedTokens = counts.drafted;
        acceptedTokens = counts.accepted;
      }
      return { ids, text: detokenizer.decode(ids).trim(), stoppedBy: stopId === null ? 'length' : 'stop', stopId,
        promptTokens: prompt.length, audioTokens, maxNewTokens,
        timings: { prefillMs, prefillRuns: chunks.length, decodeMs: performance.now() - decodeStart, decodeRuns, draftedTokens, acceptedTokens } };
    } finally {
      try {
        if (logits && !(logits instanceof Float32Array)) logits.dispose();
      } finally {
        for (const tensor of Object.values(feeds)) if (tensor.location === 'gpu-buffer') tensor.dispose();
      }
    }
  }

  return {
    assets, detokenizer,
    audioTokenCount: samples => lfm3AudioTokenCount(assets, samples),
    promptIds: audioTokens => lfm3PromptIds(assets, audioTokens),
    maxNewTokens: durationSeconds => lfm3MaxNewTokens(assets, durationSeconds),
    generate(audioFeatures, durationSeconds, options = {}) {
      const job = tail.then(() => generateNow(audioFeatures, durationSeconds, options));
      tail = job.catch(() => undefined);
      return job;
    },
    async release() {
      if (released) return;
      released = true;
      try {
        await tail;
        await session.release();
      } finally {
        gpuGreedy.dispose();
        noCodes.dispose();
        keepLast.dispose();
      }
    }
  };
}
