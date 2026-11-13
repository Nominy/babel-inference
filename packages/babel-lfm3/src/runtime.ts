// LFM3-Audio text decoder on ONNX Runtime Web 1.30 native WebGPU (npm alias `onnxruntime-web-lfm3`).
// Greedy transcription with the semantics of the PyTorch reference (train_lfm3_connector.Setup.transcribe):
// suppressed ids get -inf, argmax (first maximum), stop after any stop id (not part of ids/text), no repetition
// penalty, max_new_tokens = int(16 + 12 * seconds), text = skip-special decode stripped of surrounding whitespace.
//
// Static-KV graph with ORT graph capture (babel_experiment/scripts/make_lfm3_capture_graph.py --static-kv):
// - global-attention layers: GroupQueryAttention over static caches past_key_values.N.* [1, 4, maxPositions, 128],
//   fetched as present.N.* into the same buffers (written in place); `seqlens_k` = valid positions after the run - 1,
//   `total_sequence_length` = maxPositions;
// - sliding-window layers: a ring of localWindow slots per cache (slot = position mod window); each run returns its new
//   rows as new_kv.N.*, copied into the ring when the run is committed; `local_key_positions` holds each slot's position;
// - conv layers: present_conv.N copied into past_conv.N when the run is committed.
// Every input/output is a preallocated GPU buffer. Prefill chunks run uncaptured (gpu_graph_id -1); decode and
// speculative verification runs of S tokens replay graph S (captured on its first run), always keeping the logits of
// all S positions. A discarded run leaves the committed state untouched: its in-place global rows lie past the
// committed length (not attended, overwritten by the next run) and ring/conv copies only happen on commit.
// Needs the ORT 1.30 graph-capture rebind transform (src/ort-transforms.mjs) in the bundle.
import type * as Ort from './ort-webgpu.mjs';
import { LFM3_HIDDEN_SIZE, Lfm3Detokenizer, lfm3AudioTokenCount, lfm3GreedyToken, lfm3MaxNewTokens,
  lfm3PrefillChunks, lfm3PromptIds, lfm3Speculate, lfm3SuppressMask, parseLfm3TextAssets,
  type Lfm3Decoder, type Lfm3DecoderOptions, type Lfm3DecoderSource, type Lfm3GenerateOptions, type Lfm3Generation } from './helpers.js';
import { Lfm3GpuGreedy } from './gpu-greedy.js';

const KV_HEADS = 4, KV_HEAD_DIM = 128, ROW_BYTES = KV_HEAD_DIM * 2, CONV_BYTES = LFM3_HIDDEN_SIZE * 7 * 2;
const EMPTY_SLOT = -1e9;
/** Prefill run size: the sliding-window layers materialize [4S, window + S] float32 scores per run. */
const PREFILL_CHUNK_TOKENS = 512;
const REQUIRED_INPUTS = ['input_ids', 'position_ids', 'audio_features', 'audio_index', 'logits_to_keep', 'seqlens_k',
  'total_sequence_length', 'local_key_positions'] as const;
const KINDS = ['key', 'value'] as const;

async function sha256Hex(bytes: ArrayBuffer): Promise<string> {
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  return Array.from(digest, byte => byte.toString(16).padStart(2, '0')).join('');
}

const throwIfAborted = (signal: AbortSignal | undefined) => {
  if (signal?.aborted) throw signal.reason ?? new DOMException('LFM3 generation aborted.', 'AbortError');
};

/** Buffers and bound tensors of one run size. Decode shapes live as long as the decoder (captured graphs replay on
 * exactly these buffers); prefill shapes are per chunk. */
interface RunShape {
  readonly S: number;
  readonly ids: GPUBuffer;
  readonly positions: GPUBuffer;
  readonly audioIndex: GPUBuffer;
  /** Prefill audio rows (decode runs bind the shared dummy row). */
  readonly audio: GPUBuffer;
  readonly logits: GPUBuffer;
  /** New rows of each sliding-window cache (`${layer}.${kind}`), [1, 4, S, 128]. */
  readonly newRows: ReadonlyMap<string, GPUBuffer>;
  readonly feeds: Record<string, Ort.Tensor>;
  readonly fetches: Record<string, Ort.Tensor>;
  /** Buffers owned by this shape alone (destroyed with it). */
  readonly owned: readonly GPUBuffer[];
}

/** Loads the text assets and creates the WebGPU decoder session (caches and greedy selection stay on the GPU). */
export async function createLfm3Decoder(source: Lfm3DecoderSource, options: Lfm3DecoderOptions): Promise<Lfm3Decoder> {
  const assets = parseLfm3TextAssets(JSON.parse(new TextDecoder('utf-8').decode(source.textAssets)));
  const vocabSha256 = await sha256Hex(source.vocab);
  if (vocabSha256 !== assets.vocab.sha256) throw new Error('LFM3 vocab does not match lfm3-text.json.');
  const detokenizer = new Lfm3Detokenizer(source.vocab);
  if (detokenizer.count !== assets.vocab.count) throw new Error('LFM3 vocab count does not match lfm3-text.json.');
  const stopIds = new Set(assets.stopIds);
  const { maxPositions, localWindow } = source.staticKv;

  // Loaded on demand: ORT 1.30 stays a separate instance beside ORT 1.29, and importing the decoder factory
  // does not evaluate the GPU runtime. The package-owned bridge supplies the matching non-ambient 1.30 types.
  const ort: typeof Ort = await import('./ort-webgpu.mjs');
  ort.env.wasm.wasmPaths = options.wasmPaths;
  ort.env.wasm.numThreads = options.numThreads ?? 1;
  const externalData = source.externalData.map(({ path, data }) => ({ path, data: new Uint8Array(data) }));
  // The EP entry must be an object: only then does ORT Web pass enableGraphCapture to the native WebGPU EP. An adapter
  // whose kernels cannot all be captured is refused at creation; the same graph then runs uncaptured.
  const create = (capture: boolean) => ort.InferenceSession.create(new Uint8Array(source.graph), {
    executionProviders: [{ name: 'webgpu' }], graphOptimizationLevel: 'all', externalData, preferredOutputLocation: 'gpu-buffer',
    ...capture ? { enableGraphCapture: true } : {}
  });
  let graphCapture = true;
  let session: Ort.InferenceSession;
  try {
    session = await create(true);
  } catch (error) {
    if (!/graph capture/i.test(String((error as Error)?.message ?? error))) throw error;
    graphCapture = false;
    session = await create(false);
  }

  const globalLayers = session.outputNames.flatMap(name => /^present\.(\d+)\.key$/.exec(name)?.slice(1) ?? []);
  const localLayers = session.outputNames.flatMap(name => /^new_kv\.(\d+)\.key$/.exec(name)?.slice(1) ?? []);
  const convNames = session.inputNames.filter(name => name.startsWith('past_conv.'));
  const presentConv = (name: string) => name.replace(/^past_conv\./, 'present_conv.');
  const owned: GPUBuffer[] = [];
  let gpuGreedy: Lfm3GpuGreedy | undefined;
  const decodeShapes = new Map<number, RunShape>();
  let device!: GPUDevice, vocabSize = 0;
  const cache = new Map<string, GPUBuffer>(), ring = new Map<string, GPUBuffer>();
  const convIn = new Map<string, GPUBuffer>(), convOut = new Map<string, GPUBuffer>();
  let seqlens!: GPUBuffer, totalLength!: GPUBuffer, slots!: GPUBuffer, dummyAudio!: GPUBuffer;
  const slotPositions = new Float32Array(localWindow).fill(EMPTY_SLOT);
  const buffer = (size: number, list: GPUBuffer[] = owned) => {
    const created = device.createBuffer({ size: Math.max(16, Math.ceil(size / 16) * 16),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    list.push(created);
    return created;
  };
  const gpuTensor = (data: GPUBuffer, dataType: 'int64' | 'int32' | 'float16' | 'float32', dims: number[]) =>
    ort.Tensor.fromGpuBuffer(data, { dataType, dims });
  try {
    for (const name of REQUIRED_INPUTS) if (!session.inputNames.includes(name)) throw new Error(`LFM3 decoder graph lacks input ${name}.`);
    if (!globalLayers.length || !localLayers.length || !convNames.length || !session.outputNames.includes('logits')) {
      throw new Error('LFM3 decoder graph is not a static-KV graph (global caches, sliding-window rings, conv states).');
    }
    for (const layer of [...globalLayers, ...localLayers]) for (const kind of KINDS) {
      if (!session.inputNames.includes(`past_key_values.${layer}.${kind}`)) throw new Error(`LFM3 decoder graph lacks cache ${layer}.${kind}.`);
    }
    for (const name of convNames) if (!session.outputNames.includes(presentConv(name))) throw new Error(`LFM3 decoder graph lacks ${presentConv(name)}.`);
    const logitsShape = (session.outputMetadata as readonly { name: string; isTensor: boolean; shape?: readonly unknown[] }[])
      .find(item => item.name === 'logits')?.shape;
    vocabSize = typeof logitsShape?.[2] === 'number' ? logitsShape[2] : 0;
    if (!Number.isSafeInteger(vocabSize) || vocabSize <= 0) throw new Error('LFM3 decoder graph has no static logits width.');
    device = await ort.env.webgpu.device as GPUDevice;
    gpuGreedy = await Lfm3GpuGreedy.create(device);
    for (const layer of globalLayers) for (const kind of KINDS) cache.set(`${layer}.${kind}`, buffer(KV_HEADS * maxPositions * ROW_BYTES));
    for (const layer of localLayers) for (const kind of KINDS) ring.set(`${layer}.${kind}`, buffer(KV_HEADS * localWindow * ROW_BYTES));
    for (const name of convNames) { convIn.set(name, buffer(CONV_BYTES)); convOut.set(name, buffer(CONV_BYTES)); }
    seqlens = buffer(4); totalLength = buffer(4); slots = buffer(localWindow * 4); dummyAudio = buffer(LFM3_HIDDEN_SIZE * 4);
    device.queue.writeBuffer(totalLength, 0, Int32Array.from([maxPositions]));
  } catch (error) {
    try {
      gpuGreedy?.dispose();
      for (const created of owned) created.destroy();
    } finally {
      await session.release();
    }
    throw error;
  }

  /** Buffers and tensors of an S-token run; `audioRows` > 0 only for prefill (decode runs bind one dummy row). */
  function createShape(S: number, audioRows: number, keep: number): RunShape {
    const list: GPUBuffer[] = [];
    const ids = buffer(S * 8, list), positions = buffer(S * 8, list), audioIndex = buffer(S * 8, list);
    const logits = buffer(keep * vocabSize * 4, list), keepBuffer = buffer(8, list);
    const audio = audioRows > 0 ? buffer(audioRows * LFM3_HIDDEN_SIZE * 4, list) : dummyAudio;
    device.queue.writeBuffer(keepBuffer, 0, BigInt64Array.from([BigInt(keep)]));
    const newRows = new Map<string, GPUBuffer>();
    const feeds: Record<string, Ort.Tensor> = {
      input_ids: gpuTensor(ids, 'int64', [1, S]), position_ids: gpuTensor(positions, 'int64', [1, S]),
      audio_index: gpuTensor(audioIndex, 'int64', [1, S]), audio_features: gpuTensor(audio, 'float32', [Math.max(1, audioRows), LFM3_HIDDEN_SIZE]),
      logits_to_keep: gpuTensor(keepBuffer, 'int64', [1]), seqlens_k: gpuTensor(seqlens, 'int32', [1]),
      total_sequence_length: gpuTensor(totalLength, 'int32', []), local_key_positions: gpuTensor(slots, 'float32', [1, localWindow])
    };
    const fetches: Record<string, Ort.Tensor> = { logits: gpuTensor(logits, 'float32', [1, keep, vocabSize]) };
    for (const [key, data] of cache) {
      feeds[`past_key_values.${key}`] = gpuTensor(data, 'float16', [1, KV_HEADS, maxPositions, KV_HEAD_DIM]);
      fetches[`present.${key}`] = feeds[`past_key_values.${key}`]!;
    }
    for (const [key, data] of ring) {
      feeds[`past_key_values.${key}`] = gpuTensor(data, 'float16', [1, KV_HEADS, localWindow, KV_HEAD_DIM]);
      const rows = buffer(KV_HEADS * S * ROW_BYTES, list);
      newRows.set(key, rows);
      fetches[`new_kv.${key}`] = gpuTensor(rows, 'float16', [1, KV_HEADS, S, KV_HEAD_DIM]);
    }
    for (const name of convNames) {
      feeds[name] = gpuTensor(convIn.get(name)!, 'float16', [1, LFM3_HIDDEN_SIZE, 7]);
      fetches[presentConv(name)] = gpuTensor(convOut.get(name)!, 'float16', [1, LFM3_HIDDEN_SIZE, 7]);
    }
    return { S, ids, positions, audioIndex, audio, logits, newRows, feeds, fetches, owned: list };
  }
  const decodeShape = (S: number) => {
    let shape = decodeShapes.get(S);
    if (!shape) decodeShapes.set(S, shape = createShape(S, 0, S));
    return shape;
  };
  const destroyShape = (shape: RunShape) => { for (const created of shape.owned) created.destroy(); };

  /** Writes the run's tokens, positions and lengths, then runs it (`graph` = gpu_graph_id). */
  async function execute(shape: RunShape, tokens: readonly number[], position: number, graph: number): Promise<void> {
    device.queue.writeBuffer(shape.ids, 0, BigInt64Array.from(tokens, BigInt));
    device.queue.writeBuffer(shape.positions, 0, BigInt64Array.from(tokens, (_, i) => BigInt(position + i)));
    device.queue.writeBuffer(seqlens, 0, Int32Array.from([position + tokens.length - 1]));
    device.queue.writeBuffer(slots, 0, slotPositions);
    await session.run(shape.feeds, shape.fetches, { extra: { gpu_graph_id: String(graphCapture ? graph : -1) } } as Ort.InferenceSession.RunOptions);
  }
  /** The run becomes committed state: conv states, and the last min(S, window) new rows into their ring slots. */
  function commit(shape: RunShape, position: number): void {
    const encoder = device.createCommandEncoder({ label: 'LFM3 commit' });
    for (const name of convNames) encoder.copyBufferToBuffer(convOut.get(name)!, 0, convIn.get(name)!, 0, CONV_BYTES);
    for (let j = Math.max(0, shape.S - localWindow); j < shape.S;) {
      const slot = (position + j) % localWindow, count = Math.min(shape.S - j, localWindow - slot);
      for (const [key, target] of ring) for (let head = 0; head < KV_HEADS; head++) {
        encoder.copyBufferToBuffer(shape.newRows.get(key)!, (head * shape.S + j) * ROW_BYTES, target, (head * localWindow + slot) * ROW_BYTES, count * ROW_BYTES);
      }
      for (let i = 0; i < count; i++) slotPositions[slot + i] = position + j + i;
      j += count;
    }
    device.queue.submit([encoder.finish()]);
  }
  async function download(logits: GPUBuffer, row: number): Promise<Float32Array> {
    const bytes = vocabSize * 4;
    const staging = device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    try {
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(logits, row * bytes, staging, 0, bytes);
      device.queue.submit([encoder.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      return new Float32Array(staging.getMappedRange()).slice();
    } finally {
      staging.destroy();
    }
  }

  let suppress: Uint8Array | null = null;
  let released = false;
  let tail: Promise<unknown> = Promise.resolve();

  async function generateNow(audioFeatures: Float32Array, durationSeconds: number,
    { signal, onToken, onLogits, speculation, hint = [] }: Lfm3GenerateOptions): Promise<Lfm3Generation> {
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
    // A hint that would not fit the static cache with the row's token limit is left out: the row decodes from audio only.
    const hintTokens = lfm3PromptIds(assets, audioTokens, hint).length + maxNewTokens > maxPositions ? 0 : hint.length;
    const prompt = lfm3PromptIds(assets, audioTokens, hintTokens ? hint : []);
    if (prompt.length + maxNewTokens > maxPositions) {
      throw new RangeError(`LFM3 row needs ${prompt.length + maxNewTokens} positions; the static cache holds ${maxPositions}.`);
    }
    throwIfAborted(signal);
    suppress ??= lfm3SuppressMask(assets.suppressIds, vocabSize);
    const mask = suppress;
    // A new sequence: empty ring slots and zero conv states (global caches are bounded by seqlens_k).
    slotPositions.fill(EMPTY_SLOT);
    const reset = device.createCommandEncoder();
    for (const data of convIn.values()) reset.clearBuffer(data);
    device.queue.submit([reset.finish()]);

    const prefillStart = performance.now();
    const chunks = lfm3PrefillChunks(prompt, assets.prompt.audioToken, PREFILL_CHUNK_TOKENS);
    let first = -1;
    for (const chunk of chunks) {
      throwIfAborted(signal);
      const tokens = prompt.slice(chunk.start, chunk.end), rows = chunk.audioEnd - chunk.audioStart;
      const shape = createShape(tokens.length, rows, 1);
      try {
        if (rows > 0) {
          // GPUAllowSharedBufferSource accepts any (also shared) buffer view; @webgpu/types narrows it to ArrayBuffer.
          device.queue.writeBuffer(shape.audio, 0, audioFeatures.subarray(chunk.audioStart * LFM3_HIDDEN_SIZE,
            chunk.audioEnd * LFM3_HIDDEN_SIZE) as Float32Array<ArrayBuffer>);
          let row = 0;
          device.queue.writeBuffer(shape.audioIndex, 0, BigInt64Array.from(tokens, id => id === assets.prompt.audioToken ? BigInt(row++) : 0n));
        }
        await execute(shape, tokens, chunk.start, -1);
        commit(shape, chunk.start);
        if (chunk === chunks[chunks.length - 1]) {
          if (onLogits) {
            const logits = await download(shape.logits, 0);
            onLogits(logits, 0);
            first = lfm3GreedyToken(logits, mask);
          } else {
            first = await gpuGreedy!.select(shape.logits, mask);
          }
        }
      } finally {
        await device.queue.onSubmittedWorkDone();
        destroyShape(shape);
      }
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
    let going = emit(first);
    if (!speculation) {
      const shape = decodeShape(1);
      while (going) {
        throwIfAborted(signal);
        const position = prompt.length + ids.length - 1;
        await execute(shape, [ids[ids.length - 1]!], position, 1);
        commit(shape, position);
        decodeRuns++;
        let token: number;
        if (onLogits) {
          const logits = await download(shape.logits, 0);
          onLogits(logits, ids.length);
          token = lfm3GreedyToken(logits, mask);
        } else {
          token = await gpuGreedy!.select(shape.logits, mask);
        }
        going = emit(token);
      }
    } else if (going) {
      const counts = await lfm3Speculate(ids, prompt.length, maxNewTokens, speculation, () => detokenizer.decode(ids), emit,
        async (tokens, position, keep) => {
          const shape = decodeShape(tokens.length);
          await execute(shape, tokens, position, tokens.length);
          const selected = await gpuGreedy!.selectRows(shape.logits, keep, mask, tokens.length - keep);
          return { selected, commit: () => commit(shape, position), discard: () => undefined };
        }, signal);
      decodeRuns = counts.runs;
      draftedTokens = counts.drafted;
      acceptedTokens = counts.accepted;
    }
    return { ids, text: detokenizer.decode(ids).trim(), stoppedBy: stopId === null ? 'length' : 'stop', stopId,
      promptTokens: prompt.length, hintTokens, audioTokens, maxNewTokens,
      timings: { prefillMs, prefillRuns: chunks.length, decodeMs: performance.now() - decodeStart, decodeRuns, draftedTokens, acceptedTokens } };
  }

  return {
    assets, detokenizer, graphCapture,
    audioTokenCount: samples => lfm3AudioTokenCount(assets, samples),
    promptIds: (audioTokens, hint) => lfm3PromptIds(assets, audioTokens, hint),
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
        gpuGreedy!.dispose();
        for (const created of owned) created.destroy();
        for (const shape of decodeShapes.values()) destroyShape(shape);
        decodeShapes.clear();
      }
    }
  };
}
