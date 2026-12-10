import * as ort from '@nominy/babel-ort-webgpu/runtime';
import { runExclusiveGpuInference } from '@nominy/babel-ort-webgpu/queue';
import { ASR_MEL_BINS as MEL_BINS, featureFrameCount, parseAsrFrontend, type AsrFrontendFeatures } from '@nominy/babel-inference-core/asr-frontend';
import { LocalAsrFrontendClient } from '@nominy/babel-inference-core/asr-frontend-client';
import { float32ToFloat16 } from '@nominy/babel-inference-core/audio-dsp';
import { originalSegmentationAudio, segmentationDbfs, segmentationChunks, packSegmentationChunk,
  packSegmentationAuxChunk, extractSegmentationCtcAux, poolVocalGuardAux,
  segmentationCandidates, assembleSegmentationRows, segmentationPeer, type SegmentationPeer } from '@nominy/babel-inference-core/e2e-segmentation';
import { createEdgeMelReader, createEdgeStatisticsAccumulator, segmentationEdgeRequests, packEdgeWindows,
  packEdgeWindowsV3, vocalGuardDbfs, decodeEdgeLogits, edgeHalfToFloat } from '@nominy/babel-inference-core/e2e-edge-frontend';
import { SHARED_FEATURE_DIM, SHARED_FRAME_SAMPLES, sharedFrameCount, sharedEncoderWindows, rowDecodeWindow, rowFrameSpan,
  learnedRowSamples, llmPieceAudio, llmRowPieces, parseSegmentationModel, type SegmentationModel, type LearnedRow } from '@nominy/babel-inference-core/e2e-shared';
import { parseE2ELanguageModel, type E2ELanguageModel, type E2ELmSearchParams } from '@nominy/babel-inference-core/e2e-lm';
import { polishRowText } from '@nominy/babel-inference-core/policy/polish';
import { E2E_CTC_TARGETS_PATH, assertE2ETargetEncoderMatches, createE2ETargetEncoder, type E2ETargetEncoder } from '@nominy/babel-inference-core/e2e-encode';
import { LFM3_HIDDEN_SIZE, LFM3_LLM_ENCODER_GRAPH_PATH, LFM3_LLM_ENCODER_PATCH_INDEX_PATH, LFM3_LLM_ENCODER_PATCH_PATH,
  LFM3_LLM_ENCODER_SIDECAR_PATH, LFM3_TEXT_DECODER_PATH, applyLfm3GraphPatch, lfm3CtcHintText, parseLfm3GraphPatchIndex,
  parseLfm3TextDecoderDeclaration, type Lfm3Decoder, type Lfm3Speculation, type Lfm3TextDecoderDeclaration } from '@nominy/babel-lfm3/helpers';
import { createLfm3Decoder } from '@nominy/babel-lfm3/runtime';
import { Lfm3BpeEncoder, Lfm3CtcDrafter } from '@nominy/babel-lfm3/draft';
import type { E2ETextResources } from '@nominy/babel-inference-core/e2e-numerals';
import { loadTypeScriptMorphology } from '@nominy/babel-inference-core/morphology-resources';
import {
  E2E_ARCHITECTURE, SAMPLE_RATE, assembleLane, createE2EModel, ctcGreedyText, hydrateE2ETiming, laneSignature, llmRowChunk, llmRowText, renderLaneInterval,
  renderLaneSegment, renderTimingRows, timingRowChunk, type CachedLane, type DecodedChunk, type DecodedLlmChunk, type E2EModel, type E2ERecordProvenance,
  type E2ERuntimeSidecar
} from '@nominy/babel-inference-core/e2e-record';
import { LocalDraftTextUnavailableError, LocalTimingUnavailableError } from '@nominy/babel-inference-core/errors';
import { LEARNED_SEGMENTATION_MAX_LANES, LearnedSegmentationLaneLimitError, SpeakerLaneLimitError } from '@nominy/babel-inference-core/lane-errors';
import {
  GpuRunAudit, largestInitializerBytes, validatePlacementPolicy, LOCAL_NEURAL_SESSION_POLICY,
  type GraphPlacementDiagnostic, type PlacementGraph, type PlacementPolicy
} from '@nominy/babel-ort-webgpu/placement';
import {
  isMultiPeerMode, lanePeerRule, MAX_SPEAKER_LANES, timingPeerRule, type L0AudioInputProvenance, type L0DraftResponse, type L0LlmChunk, type L0TimingResponse, type L0TimingTrack,
  type LocalInferenceProgress, type LocalModelVerification, type MultiPeerMode
} from '@nominy/babel-inference-core/contracts';
import type { E2EDraftRowRequest } from '@nominy/babel-inference-core/e2e-record';
import type { InferenceRuntimeDependencies, InferenceTextDecoder, InferenceTrackSource, InferenceAudioTrack, InferenceCallbacks, InferenceQueueStatus,
  InferenceLaneOptions } from './host';
import type { LocalTranscriptResult, LocalAdapterDiagnostic, LocalGraphPlacementDiagnostic, LocalExecutionDiagnostic } from './types';



const E2E_GRAPH_PATH = 'e2e/e2e-tag.fp16.onnx';
const E2E_SIDECAR_PATH = 'e2e/e2e-tag.json';
const E2E_FRONTEND_PATH = 'e2e/asr-frontend.json';
const SEGMENTATION_SIDECAR_PATH = 'e2e/segmentation.json';
/** `llmEncoder` exists only in bundles whose e2e/text-decoder.json declares an LLM-only encoder; its graph is built
 * in memory from the shared graph and the declared byte patch (the path is a label, not a bundle file). */
const NEURAL_GRAPHS = { e2e: E2E_GRAPH_PATH, segmentation: 'e2e/segmentation.onnx', edges: 'e2e/edges.onnx',
  vocalGuard: 'e2e/vocal-guard.onnx', llmEncoder: LFM3_LLM_ENCODER_GRAPH_PATH } as const;
type GraphKey = keyof typeof NEURAL_GRAPHS;
const E2E_PLACEMENT_PATH = 'e2e/gpu-placement.json';
const E2E_TEXT_RESOURCES_PATH = 'e2e/text-resources.json';
const E2E_DECODER_PATH = 'e2e/decoder.json';
const E2E_LM_PATH = 'e2e/e2e-lm.json';
const MORPHOLOGY_MANIFEST_PATH = 'morphology/manifest.json';
/** Timing words of bundles without the CTC word LM: the grammar-constrained best CTC path (no LM, no angle spans). */
const CTC_CONSTRAINED_DECODE = 'ctc-constrained-best-path-v1';
const E2E_INPUTS = ['features', 'feature_lengths'] as const;
/** LLM encoder graphs also take the number of LLM audio placeholders and return their embeddings. */
const E2E_AUDIO_TOKEN_INPUT = 'audio_token_count', E2E_EMBEDDINGS_OUTPUT = 'audio_embeddings';
/** Shared lane pass: CTC scores, encoder features and lengths; angle logits only for CTC text. */
const E2E_LANE_OUTPUTS = ['log_probs', 'encoded_lengths', 'encoder_features'] as const;
const E2E_ANGLE_OUTPUT = 'angle_logits';
type TextDecoderMode = 'ctc' | 'llm';

/** LFM3_TEXT_DECODER_PATH, bound by its SHA-256 into LLM row records. */
interface TextDecoderDeclaration extends Lfm3TextDecoderDeclaration { sha256: string }
interface PreparedLocalAudio {
  raw: Float32Array;
  pcmSha256: string;
  durationSeconds: number;
  inputAudio: L0AudioInputProvenance;
}
interface SharedLane extends PreparedLocalAudio {
  lane: string;
  frames: number;
  features: Uint16Array;
  logProbs: Uint16Array;
  /** CTC text only: the LLM pipeline neither fetches nor caches angle logits. */
  angleLogits: Uint16Array | null;
  db: Float32Array;
}
interface RecognizedLane { track: L0TimingTrack; cached: CachedLane; durationSeconds: number }
interface RecognizedLanes { lanes: RecognizedLane[]; mode: TextDecoderMode; declaration: TextDecoderDeclaration | null }
/** One encoded lane with its learned rows: everything a later LLM draft-text pass needs. */
interface EncodedLane { own: SharedLane; rows: LearnedRow[] }
type Session = ort.InferenceSession;
interface GpuLimits { maxBufferSize: number; maxStorageBufferBindingSize: number }
interface HardwareGpuDevice extends Pick<GPUDevice, 'createCommandEncoder' | 'createShaderModule' | 'createComputePipeline' | 'createBindGroup'> {
  limits: GpuLimits;
  features: { has: (feature: string) => boolean };
  queue: Pick<GPUQueue, 'onSubmittedWorkDone' | 'writeBuffer' | 'submit'>;
  lost: Promise<{ message: string }>;
  createBuffer(descriptor: GPUBufferDescriptor): GPUBuffer;
}
type HardwareGpuAdapter = GPUAdapter & { readonly isFallbackAdapter?: boolean };
/** `multiPeer`: the peer rule of a 3+ lane run (lanePeerRule), part of its cache identity; absent for one or two lanes. */
type CachedTask = { identity: string; timing: L0TimingResponse; lanes: Map<string, CachedLane>; multiPeer?: MultiPeerMode };
/** Own one instance per host realm; the shared ORT queue serializes acoustic and enhancement dispatches. */
export function createInferenceRuntime(dependencies: InferenceRuntimeDependencies) {
  const INFERENCE_RELEASE = dependencies.release;
  const getLocalApplicationSourceSha256 = dependencies.getApplicationSourceSha256;
  const getLocalOrtRuntimeBuildSha256 = dependencies.getRuntimeBuildSha256;
  let disposed = false;
  let disposing: Promise<void> | undefined;
  function assertOpen(): void { if (disposed) throw new Error('Inference runtime has been disposed.'); }
  let resourceOperations = 0;
  let resourceDrain: Promise<void> | undefined;
  let resolveResourceDrain: (() => void) | undefined;
  function beginResourceOperation(): void { assertOpen(); resourceOperations++; }
  function endResourceOperation(): void {
    if (--resourceOperations === 0) {
      resolveResourceDrain?.();
      resolveResourceDrain = undefined;
      resourceDrain = undefined;
    }
  }
  function drainResourceOperations(): Promise<void> | undefined {
    if (resourceOperations === 0) return undefined;
    return resourceDrain ??= new Promise<void>(resolve => { resolveResourceDrain = resolve; });
  }


  /** Timing words (published timestamps) and LLM draft text, each at most two tasks. */
  const taskCache = new Map<string, CachedTask>();
  const draftTextCache = new Map<string, CachedTask>();
  /** Encoder state of the latest timing run, kept so its draft text needs no second encoder pass (one task only: two
   * lanes of features, CTC scores and PCM are tens of megabytes). */
  let retainedEncoding: { taskId: string; identity: string; lanes: EncodedLane[]; multiPeer?: MultiPeerMode } | null = null;
  let currentBundleIdentity: string | null = null;
  let currentBundleFiles: ReadonlySet<string> = new Set();
  let gpuPromise: Promise<void> | null = null;
  let adapterDiagnostic: LocalAdapterDiagnostic | null = null;
  let gpuDevice: HardwareGpuDevice | null = null;
  let placementPolicyPromise: Promise<PlacementPolicy> | null = null;
  let e2eModelPromise: Promise<E2EModel & { graphBytes: number }> | null = null;
  let llmEncoderModelPromise: Promise<E2EModel & { graphBytes: number; graphSha256: string }> | null = null;
  let e2eSearchPromise: Promise<{ lm: E2ELanguageModel; params: E2ELmSearchParams }> | null = null;
  let textDecoderPromise: Promise<TextDecoderDeclaration | null> | null = null;
  let lfm3DecoderPromise: Promise<Lfm3Decoder> | null = null;
  let lfm3DraftEncoderPromise: Promise<Lfm3BpeEncoder> | null = null;
  /** This pipeline's LLM decoder runs, reported in its execution diagnostic. */
  let pipelineTextDecoder: { declaration: TextDecoderDeclaration; runs: number; stopped: number; lengthLimited: number;
    generatedTokens: number; prefillMs: number; decodeMs: number; decodeRuns: number; draftedTokens: number; acceptedTokens: number;
    graphCapture: boolean; ctcFallbackRows: number; ctcHintRuns: number } | null = null;
  let currentVerification: LocalModelVerification | null = null;
  let textResourcesPromise: Promise<E2ETextResources> | null = null;
  const sessionPromises = new Map<GraphKey, Promise<Session>>();
  let segmentationModelPromise: Promise<SegmentationModel> | null = null;
  let localPipelineTail: Promise<void> = Promise.resolve();
  let activePipelineCallbacks: InferenceCallbacks | undefined;
  let activePipelineSignal: AbortSignal | undefined;
  let activePipelineLane: string | undefined;
  const pipelineAudioInputs: (L0AudioInputProvenance & { lane: string })[] = [];
  const placementDiagnostics = new Map<string, LocalGraphPlacementDiagnostic>();
  const requestedGraphs = new Set<GraphKey>();
  const reusableModelBytes = new Map<string, Blob>();
  const MODEL_BYTE_REUSE_BUDGET = 32 * 1024 * 1024;
  let reusableModelByteCount = 0;
  let asrFrontend: LocalAsrFrontendClient | null = null;
  let stageProfile: LocalStageProfile | undefined;
  let ortConfigured = false;

  function actionableError(stage: string, error: unknown): Error {
    const detail = error instanceof Error ? error.message : String(error);
    return new Error(`Local model ${stage} failed: ${detail}`, { cause: error });
  }

  function resolveMaxDurationSeconds(value: number | null | undefined): number | null {
    if (value === undefined) return 15;
    if (value === null) return null;
    if (!Number.isFinite(value) || value <= 0) {
      throw new Error(`maxDurationSeconds must be positive, finite, or null; received ${value}.`);
    }
    return value;
  }

  async function decodeSourceAudio(blob: Blob, maxDurationSeconds: number | null): Promise<{ samples: Float32Array; sampleRate: number; inputAudio: L0AudioInputProvenance }> {
    if (!(blob instanceof Blob) || !blob.size) throw new Error('The audio is empty.');
    const bytes = await blob.arrayBuffer();
    const view = new DataView(bytes);
    if (bytes.byteLength >= 12 && view.getUint32(0, false) === 0x52494646 && view.getUint32(8, false) === 0x57415645) {
      const decoded = decodeNativeWav(bytes);
      const durationSeconds = decoded.samples.length / decoded.sampleRate;
      if (maxDurationSeconds !== null && durationSeconds > maxDurationSeconds) {
        throw new Error(`This clip is ${durationSeconds.toFixed(1)} seconds. Choose one up to ${maxDurationSeconds} seconds.`);
      }
      return { ...decoded, inputAudio: { decoder: 'native-wav', decodedSampleRate: decoded.sampleRate, exactNativeRate: true } };
    }
    const Constructor = globalThis.AudioContext || (globalThis as typeof globalThis & { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!Constructor) throw new Error('This browser can’t read audio files.');
    const context = new Constructor();
    let decoded: AudioBuffer;
    try { decoded = await context.decodeAudioData(bytes); } finally { await context.close(); }
    const durationSeconds = decoded.length / decoded.sampleRate;
    if (maxDurationSeconds !== null && durationSeconds > maxDurationSeconds) {
      throw new Error(`This clip is ${durationSeconds.toFixed(1)} seconds. Choose one up to ${maxDurationSeconds} seconds.`);
    }
    const length = decoded.length;
    if (!length || !decoded.numberOfChannels) throw new Error('The audio is empty.');
    const mono = new Float32Array(length);
    for (let channel = 0; channel < decoded.numberOfChannels; channel += 1) {
      const data = decoded.getChannelData(channel);
      for (let sample = 0; sample < length; sample += 1) mono[sample] += data[sample];
    }
    for (let sample = 0; sample < length; sample++) mono[sample] /= decoded.numberOfChannels;
    return { samples: mono, sampleRate: decoded.sampleRate,
      inputAudio: { decoder: 'browser-decoded', decodedSampleRate: decoded.sampleRate, exactNativeRate: false } };
  }

  function decodeNativeWav(bytes: ArrayBuffer): { samples: Float32Array; sampleRate: number } {
    const view = new DataView(bytes);
    if (
      bytes.byteLength < 44 ||
      view.getUint32(0, false) !== 0x52494646 ||
      view.getUint32(8, false) !== 0x57415645
    ) {
      throw new Error('This task’s audio couldn’t be read. Reload the task and try again.');
    }
    let channels = 0;
    let sampleRate = 0;
    let bitsPerSample = 0;
    let format = 0;
    let dataOffset = -1;
    let dataLength = 0;
    for (let offset = 12; offset + 8 <= bytes.byteLength;) {
      const chunkSize = view.getUint32(offset + 4, true);
      const next = offset + 8 + chunkSize + (chunkSize & 1);
      if (offset + 8 + chunkSize > bytes.byteLength) throw new Error('WAV contains a truncated chunk.');
      const chunk = view.getUint32(offset, false);
      if (chunk === 0x666d7420) {
        if (chunkSize < 16) throw new Error('WAV has an invalid format chunk.');
        format = view.getUint16(offset + 8, true);
        channels = view.getUint16(offset + 10, true);
        sampleRate = view.getUint32(offset + 12, true);
        bitsPerSample = view.getUint16(offset + 22, true);
        if (format === 0xfffe) {
          if (chunkSize < 40 || view.getUint16(offset + 24, true) < 22) throw new Error('WAV has an invalid extensible format.');
          format = view.getUint16(offset + 32, true);
        }
      } else if (chunk === 0x64617461) {
        dataOffset = offset + 8;
        dataLength = chunkSize;
      }
      offset = next;
    }
    const width = bitsPerSample / 8;
    if (channels < 1 || sampleRate <= 0 || !(format === 1 && [8, 16, 24, 32].includes(bitsPerSample) ||
        format === 3 && [32, 64].includes(bitsPerSample))) {
      throw new Error('Local original WAV must contain integer PCM or IEEE floating-point samples.');
    }
    if (dataOffset < 0 || dataLength < width * channels || dataLength % (width * channels)) {
      throw new Error('WAV has no complete PCM sample frames.');
    }
    const samples = new Float32Array(dataLength / (width * channels));
    const sampleAt = (at: number): number => {
      if (format === 3) return bitsPerSample === 32 ? view.getFloat32(at, true) : view.getFloat64(at, true);
      if (bitsPerSample === 8) return (view.getUint8(at) - 128) / 128;
      if (bitsPerSample === 16) return view.getInt16(at, true) / 32768;
      if (bitsPerSample === 24) return ((view.getUint8(at) | view.getUint8(at + 1) << 8 | view.getInt8(at + 2) << 16) / 8388608);
      return view.getInt32(at, true) / 2147483648;
    };
    for (let index = 0; index < samples.length; index++) {
      let sum = 0;
      for (let channel = 0; channel < channels; channel++) {
        sum = Math.fround(sum + Math.fround(sampleAt(dataOffset + (index * channels + channel) * width)));
      }
      samples[index] = sum / channels;
    }
    return { samples, sampleRate };
  }


  async function prepareDraftAudio(blob: Blob, maxDurationSeconds: number | null = null): Promise<PreparedLocalAudio> {
    const { samples, sampleRate, inputAudio } = await decodeSourceAudio(blob, maxDurationSeconds);
    if (!samples.length || samples.some((value) => !Number.isFinite(value))) throw new Error('Source PCM is empty or nonfinite.');
    const raw = originalSegmentationAudio([samples], sampleRate);
    if (raw.some(value => !Number.isFinite(value))) throw new Error('Resampled original PCM is nonfinite.');
    const pcmSha256 = await sha256Hex(raw.buffer as ArrayBuffer);
    return { raw, pcmSha256, durationSeconds: samples.length / sampleRate, inputAudio };
  }

  function configureOrtRuntime(): void {
    if (ortConfigured) return;
    // WASM may run host metadata only. Every run, including every dynamic shape,
    // must prove all required neural source nodes on GPU before outputs are accepted.
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmPaths = dependencies.getOrtWasmPaths();
    // Initialization must not replace another model's in-flight observer.
    ort.env.webgpu.profiling ??= { mode: 'off' };
    ort.env.webgpu.profiling.mode = 'off';
    // JSEP setQueryType() also honors trace, which would otherwise keep timestamps enabled.
    ort.env.trace = false;
    ort.env.wasm.trace = false;
    ortConfigured = true;
  }

  function requireSafeRuntimePath(path: string): string {
    if (typeof path !== 'string' || !/^[A-Za-z0-9_-]+(?:\/[A-Za-z0-9_.-]+)+$/.test(path) ||
        path.split('/').some(part => part === '.' || part === '..')) {
      throw new Error(`Unsafe Local runtime resource path: ${String(path)}.`);
    }
    return path;
  }

  async function sha256Hex(bytes: ArrayBuffer): Promise<string> {
    return Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)), byte => byte.toString(16).padStart(2, '0')).join('');
  }

  async function cachedArrayBuffer(path: string): Promise<ArrayBuffer> {
    requireSafeRuntimePath(path);
    const reusable = reusableModelBytes.get(path);
    if (reusable) return reusable.arrayBuffer();
    const response = await dependencies.modelFiles.getFile(path);
    if (!response) {
      throw new Error(`Models are missing. Download them in Gold settings. (${path})`);
    }
    if (!response.ok) {
      throw new Error(`Models are damaged. Remove and download them again in Gold settings. (${path}, HTTP ${response.status})`);
    }
    const bytes = await response.arrayBuffer();
    if (bytes.byteLength === 0) throw new Error(`Models are damaged. Remove and download them again in Gold settings. (${path})`);
    if (!reusableModelBytes.has(path) && bytes.byteLength <= MODEL_BYTE_REUSE_BUDGET - reusableModelByteCount) {
      reusableModelBytes.set(path, new Blob([bytes]));
      reusableModelByteCount += bytes.byteLength;
    }
    return bytes;
  }

  async function cachedJson(path: string): Promise<Record<string, unknown>> {
    const bytes = await cachedArrayBuffer(path);
    try {
      const parsed = JSON.parse(new TextDecoder().decode(bytes));
      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) throw new Error('expected a JSON object');
      return parsed as Record<string, unknown>;
    } catch (error) {
      throw new Error(`Cached model file "${path}" is not valid JSON: ${String(error)}`);
    }
  }

  /** e2e/decoder.json binds the sidecar, the word LM bytes and the beam-search parameters (e2e_lm_decode.Searcher). */
  function decoderSearchParams(value: Record<string, unknown>): E2ELmSearchParams {
    const lm = value.lm as Record<string, unknown> | undefined, search = value.search as Record<string, unknown> | undefined;
    const finite = (key: string) => typeof search?.[key] === 'number' && Number.isFinite(search[key]);
    const count = (key: string) => Number.isSafeInteger(search?.[key]) && (search![key] as number) > 0;
    if (value.schema !== 'babel-e2e-tag-decoder-v1' ||
        lm?.path !== E2E_LM_PATH || lm.schema !== 'babel-e2e-trigram-kn-v1' ||
        search?.semiring !== 'max' || !count('beam') || !count('topk') || !finite('prune') || !finite('alpha') || !finite('beta')) {
      throw new Error('The e2e-tag decoder config has an unsupported schema, LM path, or search parameters.');
    }
    return { semiring: 'max', beam: search.beam as number, topk: search.topk as number, prune: search.prune as number,
      alpha: search.alpha as number, beta: search.beta as number };
  }

  /** Encoder sidecar geometry and I/O. CTC bundles: features/feature_lengths -> log_probs, encoded_lengths, angle_logits,
   * encoder_features. LLM bundles add audio_token_count -> audio_embeddings [N, 2048] float32; angle_logits is optional. */
  function parseEncoderSidecar(value: unknown, label: string): { sidecar: E2ERuntimeSidecar; angleLogits: boolean; audioEmbeddings: boolean } {
    const sidecar = value as unknown as E2ERuntimeSidecar, io = sidecar.io;
    const input = (name: string, dtype: string) => io?.inputs?.some(item => item.name === name && item.dtype === dtype) === true;
    const output = (name: string, dtype: string, rank?: number, last?: number) => io?.outputs?.some(item => item.name === name &&
      item.dtype === dtype && (rank === undefined || item.shape.length === rank && item.shape[rank - 1] === last)) === true;
    // Sidecar dtypes are the exporter's numpy names: audio_embeddings is FP32 ("float").
    const audioEmbeddings = input(E2E_AUDIO_TOKEN_INPUT, 'int64') && output(E2E_EMBEDDINGS_OUTPUT, 'float', 2, LFM3_HIDDEN_SIZE);
    const angleLogits = output(E2E_ANGLE_OUTPUT, 'float16');
    if (!Number.isSafeInteger(sidecar.graphBytes) || sidecar.graphBytes <= 0 ||
        sidecar.geometry?.audio_dim !== SHARED_FEATURE_DIM ||
        sidecar.geometry.chunking?.core_samples !== 320000 || sidecar.geometry.chunking.context_samples !== 64000 ||
        io?.inputs?.length !== 2 + Number(audioEmbeddings) || io.outputs?.length !== 3 + Number(angleLogits) + Number(audioEmbeddings) ||
        !input('features', 'float16') || !input('feature_lengths', 'int64') || !output('log_probs', 'float16') ||
        !output('encoded_lengths', 'int64') || !output('encoder_features', 'float16', 3, SHARED_FEATURE_DIM)) {
      throw new Error(`${label} has unsupported graph geometry or inputs/outputs.`);
    }
    return { sidecar, angleLogits, audioEmbeddings };
  }

  /** The shared e2e encoder. With e2e/ctc-targets.json in the bundle, the CTC-target encoder must describe exactly this
   * CTC head. */
  async function getE2EModel(): Promise<E2EModel & { graphBytes: number }> {
    e2eModelPromise ??= cachedJson(E2E_SIDECAR_PATH).then(async value => {
      const { sidecar, angleLogits, audioEmbeddings } = parseEncoderSidecar(value, 'The e2e-tag sidecar');
      let targets: E2ETargetEncoder | undefined;
      if (currentBundleFiles.has(E2E_CTC_TARGETS_PATH)) {
        targets = createE2ETargetEncoder(await cachedJson(E2E_CTC_TARGETS_PATH));
        assertE2ETargetEncoderMatches(targets, sidecar);
      }
      return { ...createE2EModel(sidecar), graphBytes: sidecar.graphBytes, angleLogits, audioEmbeddings, targets };
    }).catch(error => { e2eModelPromise = null; throw error; });
    return e2eModelPromise;
  }

  /** The declared LLM-only encoder: the shared graph's I/O contract, read only for audio_embeddings. */
  async function getLlmEncoderModel(): Promise<E2EModel & { graphBytes: number; graphSha256: string }> {
    llmEncoderModelPromise ??= cachedJson(LFM3_LLM_ENCODER_SIDECAR_PATH).then(value => {
      const { sidecar, angleLogits, audioEmbeddings } = parseEncoderSidecar(value, 'The LLM encoder sidecar');
      const graphSha256 = value && typeof value === 'object' && 'graphSha256' in value ? value.graphSha256 : undefined;
      if (!audioEmbeddings) throw new Error('The LLM encoder sidecar declares no audio_embeddings output.');
      if (typeof graphSha256 !== 'string' || !/^[0-9a-f]{64}$/.test(graphSha256)) throw new Error('The LLM encoder sidecar has no graph identity.');
      return { ...createE2EModel(sidecar), graphBytes: sidecar.graphBytes, graphSha256, angleLogits, audioEmbeddings };
    }).catch(error => { llmEncoderModelPromise = null; throw error; });
    return llmEncoderModelPromise;
  }

  /** The LLM-only encoder graph: the released shared graph with the bundle's byte patch, verified end to end (patch base =
   * the release's e2e graph pin, result = the LLM encoder sidecar identity). */
  async function patchedLlmEncoderGraph(graphSha256: string): Promise<ArrayBuffer> {
    const index = parseLfm3GraphPatchIndex(await cachedJson(LFM3_LLM_ENCODER_PATCH_INDEX_PATH));
    if (index.baseSha256 !== INFERENCE_RELEASE.e2e.graphSha256 || index.resultSha256 !== graphSha256) {
      throw new Error('The LLM encoder patch does not connect the released e2e graph to the LLM encoder sidecar.');
    }
    const graph = applyLfm3GraphPatch(await cachedArrayBuffer(E2E_GRAPH_PATH), index, await cachedArrayBuffer(LFM3_LLM_ENCODER_PATCH_PATH));
    if (await sha256Hex(graph) !== graphSha256) throw new Error('The patched LLM encoder graph differs from its sidecar identity.');
    return graph;
  }

  /** CTC text only: the word LM and beam-search parameters of e2e/decoder.json. */
  async function getE2ESearch(): Promise<{ lm: E2ELanguageModel; params: E2ELmSearchParams }> {
    e2eSearchPromise ??= cachedJson(E2E_DECODER_PATH).then(async decoder => {
      const params = decoderSearchParams(decoder);
      emitInferenceProgress(activePipelineCallbacks, { phase: 'loading-word-lm', completed: 0, total: 1, unit: 'models' });
      const lm = parseE2ELanguageModel(await cachedJson(E2E_LM_PATH));
      emitInferenceProgress(activePipelineCallbacks, { phase: 'loading-word-lm', completed: 1, total: 1, unit: 'models' });
      return { lm, params };
    }).catch(error => { e2eSearchPromise = null; throw error; });
    return e2eSearchPromise;
  }

  /** null for bundles without an LLM text decoder (their default is CTC text). */
  function getTextDecoderDeclaration(): Promise<TextDecoderDeclaration | null> {
    if (!currentBundleFiles.has(LFM3_TEXT_DECODER_PATH)) return Promise.resolve(null);
    textDecoderPromise ??= cachedArrayBuffer(LFM3_TEXT_DECODER_PATH).then(async bytes => {
      let value: unknown;
      try { value = JSON.parse(new TextDecoder().decode(bytes)); } catch (error) { throw new Error(`Cached model file "${LFM3_TEXT_DECODER_PATH}" is not valid JSON: ${String(error)}`); }
      return { ...parseLfm3TextDecoderDeclaration(value, currentBundleFiles), sha256: await sha256Hex(bytes) };
    }).catch(error => { textDecoderPromise = null; throw error; });
    return textDecoderPromise;
  }

  /** The text decoder of this run: the setting, or the bundle's declared default. A decoder the bundle cannot run is an
   * actionable error, never a silent switch to the other decoder. */
  async function resolveTextDecoder(requested: InferenceTextDecoder): Promise<{ mode: TextDecoderMode; declaration: TextDecoderDeclaration | null }> {
    const declaration = await getTextDecoderDeclaration();
    const mode = requested === 'bundle' ? declaration?.default ?? 'ctc' : requested;
    const model = await getE2EModel();
    if (mode === 'llm' && (!declaration || !model.audioEmbeddings || !model.targets)) {
      throw new Error('The downloaded models have no LLM text model. Set Text model to “Model default” in Gold settings, or download the current models.');
    }
    if (mode === 'ctc' && (!model.angleLogits || !currentBundleFiles.has(E2E_DECODER_PATH) || !currentBundleFiles.has(E2E_LM_PATH))) {
      throw new Error('The downloaded models have no CTC text model. Set Text model to “Model default” in Gold settings.');
    }
    return { mode, declaration };
  }

  /** The LFM3 text decoder (ORT 1.30 native WebGPU), created once per bundle from its declared files. */
  function getLfm3Decoder(declaration: TextDecoderDeclaration): Promise<Lfm3Decoder> {
    lfm3DecoderPromise ??= (async () => {
      // Admission: the adapter must bind the decoder's largest weight (free VRAM itself is not measurable from WebGPU).
      await requireHardwareGpu(declaration.requiredBufferBytes);
      const files = [declaration.textAssets, declaration.vocab, declaration.graph, ...declaration.externalData.map(item => item.file)];
      const bytes: ArrayBuffer[] = [];
      for (const file of files) {
        emitInferenceProgress(activePipelineCallbacks, { phase: 'loading-text-decoder', model: declaration.graph, completed: bytes.length, total: files.length + 1, unit: 'files' });
        bytes.push(await cachedArrayBuffer(file));
      }
      emitInferenceProgress(activePipelineCallbacks, { phase: 'loading-text-decoder', model: declaration.graph, completed: files.length, total: files.length + 1, unit: 'files' });
      const decoder = await createLfm3Decoder({ textAssets: bytes[0]!, vocab: bytes[1]!, graph: bytes[2]!, staticKv: declaration.staticKv,
        externalData: declaration.externalData.map((item, index) => ({ path: item.path, data: bytes[3 + index]! })) },
      { wasmPaths: dependencies.getLfm3WasmPaths() });
      emitInferenceProgress(activePipelineCallbacks, { phase: 'loading-text-decoder', model: declaration.graph, completed: files.length + 1, total: files.length + 1, unit: 'files' });
      return decoder;
    })().catch(error => { lfm3DecoderPromise = null; throw error; });
    return lfm3DecoderPromise;
  }

  /** Tokenizer of speculative drafts: the decoder vocab and the declared merge table. */
  function getLfm3DraftEncoder(declaration: TextDecoderDeclaration & { speculative: NonNullable<TextDecoderDeclaration['speculative']> }): Promise<Lfm3BpeEncoder> {
    lfm3DraftEncoderPromise ??= Promise.all([cachedArrayBuffer(declaration.vocab), cachedArrayBuffer(declaration.speculative.merges)])
      .then(([vocab, merges]) => new Lfm3BpeEncoder(vocab, merges))
      .catch(error => { lfm3DraftEncoderPromise = null; throw error; });
    return lfm3DraftEncoderPromise;
  }

  async function getTextResources(): Promise<E2ETextResources> {
    textResourcesPromise ??= (async () => {
      emitInferenceProgress(activePipelineCallbacks, { phase: 'loading-text-resources', completed: 0, total: 1, unit: 'resources' });
      const [document, morphology] = await Promise.all([cachedJson(E2E_TEXT_RESOURCES_PATH),
        loadTypeScriptMorphology({ manifestPath: MORPHOLOGY_MANIFEST_PATH, loadFile: async path => new Uint8Array(await cachedArrayBuffer(path)) })]);
      const { numeralValues, casefold } = document;
      if (document.schema !== 'babel-e2e-text-resources-v1' || !numeralValues || typeof numeralValues !== 'object' ||
          !casefold || typeof casefold !== 'object') throw new Error('Unsupported e2e text resources.');
      emitInferenceProgress(activePipelineCallbacks, { phase: 'loading-text-resources', completed: 1, total: 1, unit: 'resources' });
      return { numeralValues, casefold, morphology } as E2ETextResources;
    })().catch(error => { textResourcesPromise = null; throw error; });
    return textResourcesPromise;
  }

  async function getPlacementPolicy(): Promise<PlacementPolicy> {
    // The policy covers exactly the bundle's graphs: llmEncoder when declared, vocalGuard for segmentation-v3.
    placementPolicyPromise ??= Promise.all([cachedJson(E2E_PLACEMENT_PATH), getTextDecoderDeclaration(), getSegmentationModel()])
      .then(([value, declaration, segmentation]) => validatePlacementPolicy(value,
        Object.keys(NEURAL_GRAPHS).filter(key =>
          (key !== 'llmEncoder' || Boolean(declaration?.encoder)) &&
          (key !== 'vocalGuard' || segmentation.schema === 'babel-e2e-segmentation-v3')
        ), 'babel-e2e-tag-gpu-placement-v1'))
      .catch(error => { placementPolicyPromise = null; throw error; });
    return placementPolicyPromise;
  }

  /** Own session lifetimes across complete tasks; the separate GPU queue still audits individual dispatches. */
  function runLocalPipeline<T>(operation: () => Promise<T>, callbacks?: InferenceCallbacks, taskId = 'local-model-test', signal?: AbortSignal): Promise<T> {
    assertOpen();
    const execute = async (): Promise<T> => {
      const previousSignal = activePipelineSignal;
      activePipelineSignal = signal;
      activePipelineCallbacks = callbacks;
      requestedGraphs.clear();
      pipelineAudioInputs.length = 0;
      const profile = new LocalStageProfile();
      stageProfile = profile;
      try { signal?.throwIfAborted(); return await operation(); }
      catch (error) {
        // A cancelled run (a background draft-text pass yielding to a new task's timing) leaves healthy sessions for the
        // next run; only failures release them.
        if (!signal?.aborted) await releaseSession().catch(() => undefined);
        throw error;
      }
      finally {
        console.info('Local inference stage timings (ms)', { taskId, stageTimingsMs: profile.finish() });
        activePipelineSignal = previousSignal;
        stageProfile = undefined; activePipelineCallbacks = undefined; activePipelineLane = undefined;
      }
    };
    const result = localPipelineTail.then(execute, execute);
    localPipelineTail = result.then(() => undefined, () => undefined);
    return result;
  }

  async function releaseSession(): Promise<void> {
    asrFrontend?.dispose(); asrFrontend = null;
    const pending = [...sessionPromises.values()], decoder = lfm3DecoderPromise;
    sessionPromises.clear();
    lfm3DecoderPromise = null; lfm3DraftEncoderPromise = null;
    await Promise.all([...pending.map(async promise => { try { await (await promise).release(); } catch { /* Failed initialization owns no session. */ } }),
      (async () => { try { await (await decoder)?.release(); } catch { /* Failed initialization owns no decoder. */ } })()]);
  }

  function auditSession(session: Session, graph: PlacementGraph, device: HardwareGpuDevice | null = gpuDevice): Session {
    const run = session.run;
    let verifiedRuns = 0, executedRuns = 0;
    placementDiagnostics.delete(graph.path);
    session.run = ((...args: Parameters<Session['run']>) => runExclusiveGpuInference(async () => {
      activePipelineSignal?.throwIfAborted();
      if (!device) throw new Error('The hardware WebGPU audit device is unavailable.');
      const profiling = ort.env.webgpu.profiling!;
      // ORT 1.29 JSEP backend-webgpu.ts:onRunStart calls setQueryType(), reading
      // env.webgpu.profiling.mode on EACH run (not just at session creation).
      // Keep admission because JSEP's currentSessionId and env observer are global.
      // A run fetching only some outputs (LLM lane pass / row embeddings) must dispatch every GPU node those outputs need.
      const fetches = Array.isArray(args[1]) ? args[1] as readonly string[] : null;
      const partial = fetches && session.outputNames.some(name => !fetches.includes(name)) ? fetches : undefined;
      const audit = new GpuRunAudit(graph, partial), previousObserver = profiling.ondata;
      profiling.mode = 'default';
      let lastProgressAt = 0;
      profiling.ondata = data => {
        audit.observe(data);
        if (performance.now() - lastProgressAt >= 250) {
          lastProgressAt = performance.now();
          emitInferenceProgress(activePipelineCallbacks, { phase: 'inference-kernels', model: graph.path, lane: activePipelineLane,
            completed: audit.verifiedGpuNodes, total: audit.requiredGpuNodes, unit: 'neural nodes' });
        }
      };
      let outputs: ort.InferenceSession.ReturnType | undefined;
      try {
        executedRuns++;
        outputs = await run.apply(session, args);
        await device.queue.onSubmittedWorkDone();
        activePipelineSignal?.throwIfAborted();
        placementDiagnostics.set(graph.path, { ...await audit.finishAfterDispatches(verifiedRuns + 1), executedRuns });
        verifiedRuns++;
        emitInferenceProgress(activePipelineCallbacks, { phase: 'inference-kernels', model: graph.path, lane: activePipelineLane,
          completed: audit.verifiedGpuNodes, total: audit.requiredGpuNodes, unit: 'neural nodes' });
        return outputs;
      } catch (error) {
        placementDiagnostics.delete(graph.path);
        if (outputs) for (const tensor of Object.values(outputs)) tensor.dispose();
        throw error;
      } finally {
        profiling.ondata = previousObserver;
        profiling.mode = 'off';
      }
    })) as Session['run'];
    return session;
  }

  async function requireHardwareGpu(required: number): Promise<void> {
    if (!gpuPromise) gpuPromise = (async () => {
      const gpu = navigator.gpu;
      if (!gpu) throw new Error('This browser can’t use your GPU. Turn on hardware acceleration in Chrome, or use Remote GPU instead.');
      const existingAdapter = ort.env.webgpu.adapter as HardwareGpuAdapter | undefined;
      const adapter = (existingAdapter ?? await gpu.requestAdapter({ powerPreference: 'high-performance', forceFallbackAdapter: false })) as HardwareGpuAdapter | null;
      if (!adapter || (adapter.info.isFallbackAdapter ?? adapter.isFallbackAdapter) !== false || !adapter.features.has('shader-f16')) throw new Error('This GPU can’t run local models. Use Remote GPU instead.');
      if (!adapter.features.has('timestamp-query')) throw new Error('This GPU can’t run local models. Use Remote GPU instead.');
      // The pinned JSEP backend owns its device. Supplying this confirmed adapter
      // keeps hardware selection exact without allocating an unused second device.
      if (!existingAdapter) ort.env.webgpu.adapter = adapter;
      const info = adapter.info;
      adapterDiagnostic = Object.freeze({ vendor: info.vendor, architecture: info.architecture, device: info.device, description: info.description,
        isFallbackAdapter: false, shaderF16: true, maxBufferSize: adapter.limits.maxBufferSize, maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize });
    })().catch((error) => { gpuPromise = null; throw error; });
    await gpuPromise;
    if (!adapterDiagnostic || adapterDiagnostic.maxBufferSize < required || adapterDiagnostic.maxStorageBufferBindingSize < required) {
      throw new Error(`This GPU doesn’t have enough memory for local models. Use Remote GPU instead. (needs ${required} bytes, max ${adapterDiagnostic?.maxStorageBufferBindingSize})`);
    }
  }

  async function getSegmentationModel(): Promise<SegmentationModel> {
    segmentationModelPromise ??= cachedJson(SEGMENTATION_SIDECAR_PATH)
      .then(value => parseSegmentationModel(value))
      .catch(error => { segmentationModelPromise = null; throw error; });
    return segmentationModelPromise;
  }

  async function createNeuralSession(key: GraphKey): Promise<Session> {
    const path = NEURAL_GRAPHS[key];
    emitInferenceProgress(activePipelineCallbacks, { phase: 'loading-neural-session', model: path, lane: activePipelineLane, completed: 0, total: 1 });
    configureOrtRuntime();
    const policy = await getPlacementPolicy(), placement = policy.graphs[key];
    if (!placement) throw new Error(`The GPU placement policy does not cover ${path}.`);
    const required = largestInitializerBytes(placement);
    const llmEncoder = key === 'llmEncoder' ? await getLlmEncoderModel() : null;
    const e2eModel = key === 'e2e' ? await getE2EModel() : llmEncoder;
    const segmentation = e2eModel ? null : await getSegmentationModel();
    const graphBytes = e2eModel ? e2eModel.graphBytes
      : key === 'vocalGuard' ? segmentation!.graphs.vocalGuard!.bytes
      : segmentation!.graphs[key as 'segmentation' | 'edges'].bytes;
    await requireHardwareGpu(required);
    if (placement.path !== path) throw new Error(`GPU placement policy describes a different graph than ${path}.`);
    const bytes = llmEncoder ? await patchedLlmEncoderGraph(llmEncoder.graphSha256) : await cachedArrayBuffer(path);
    if (bytes.byteLength !== graphBytes) throw new Error(`The cached ${path} graph size differs from its sidecar identity.`);
    const session = await ort.InferenceSession.create(bytes, { ...LOCAL_NEURAL_SESSION_POLICY });
    emitInferenceProgress(activePipelineCallbacks, { phase: 'loading-neural-session', model: path, lane: activePipelineLane, completed: 1, total: 1 });
    // ORT types this public device handle as Promise<unknown>; JSEP returns its GPUDevice.
    const device = await ort.env.webgpu.device as HardwareGpuDevice | undefined;
    if (!device?.features.has('shader-f16') ||
        !(device.features.has('timestamp-query') || device.features.has('chromium-experimental-timestamp-query-inside-passes')) ||
        device.limits.maxBufferSize < required || device.limits.maxStorageBufferBindingSize < required) {
      await session.release();
      throw new Error('This GPU can’t run local models. Use Remote GPU instead.');
    }
    const inputs = e2eModel ? [...E2E_INPUTS, ...e2eModel.audioEmbeddings ? [E2E_AUDIO_TOKEN_INPUT] : []]
      : key === 'segmentation'
        ? (segmentation!.schema === 'babel-e2e-segmentation-v3'
          ? ['own_features', 'other_features', 'energy', 'ctc_aux', 'guard_aux', 'valid']
          : ['own_features', 'other_features', 'energy', 'valid'])
        : key === 'vocalGuard' ? ['mel_db'] : ['windows'];
    const outputs = e2eModel ? [...E2E_LANE_OUTPUTS, ...e2eModel.angleLogits ? [E2E_ANGLE_OUTPUT] : [],
      ...e2eModel.audioEmbeddings ? [E2E_EMBEDDINGS_OUTPUT] : []] : ['logits'];
    const missing = [...inputs.filter(name => !session.inputNames.includes(name)), ...outputs.filter(name => !session.outputNames.includes(name))];
    if (missing.length) {
      await session.release();
      throw new Error(`The e2e-tag graph is missing required inputs/outputs: ${missing.join(', ')}.`);
    }
    if (gpuDevice !== device) {
      gpuDevice = device;
      adapterDiagnostic = Object.freeze({ ...adapterDiagnostic!, maxBufferSize: device.limits.maxBufferSize,
        maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize });
      void device.lost.then((lost) => {
        void releaseSession();
        adapterDiagnostic = null; gpuDevice = null; gpuPromise = null; placementDiagnostics.clear(); clearTaskCaches(); currentBundleIdentity = null;
        currentVerification = null;
        console.error(`Local e2e-tag WebGPU device lost: ${lost.message}`);
      });
    }
    return auditSession(session, placement);
  }

  function getNeuralSession(key: GraphKey): Promise<Session> {
    requestedGraphs.add(key);
    let promise = sessionPromises.get(key);
    if (!promise) {
      promise = createNeuralSession(key).catch(error => {
        sessionPromises.delete(key);
        throw actionableError(`${key} initialization`, error);
      });
      sessionPromises.set(key, promise);
    }
    return promise;
  }

  function tensorEncodedLength(tensor: ort.Tensor | undefined): number {
    if (!tensor || tensor.dims.length !== 1 || tensor.dims[0] !== 1 || tensor.data.length !== 1) {
      throw new Error(`encoded_lengths must have shape [1], received [${tensor?.dims.join(', ') ?? 'none'}].`);
    }
    const value = Number(tensor.data[0]);
    if (!Number.isSafeInteger(value) || value <= 0) {
      throw new Error(`encoded_lengths[0] must be a positive safe integer, received ${String(tensor.data[0])}.`);
    }
    return value;
  }

  /** Row-major [1, T, width] scores as fp16 bits or float32; Chrome's Float16Array is reinterpreted, never rounded. */
  function tensorScores(tensor: ort.Tensor | undefined, length: number, width: number, name: string): Uint16Array | Float32Array {
    if (!tensor || tensor.dims.length !== 3 || tensor.dims[0] !== 1 || tensor.dims[2] !== width || tensor.dims[1] < length ||
        tensor.data.length !== tensor.dims[1] * width) {
      throw new Error(`${name} must have shape [1, T>=${length}, ${width}], received [${tensor?.dims.join(', ') ?? 'none'}].`);
    }
    const data = tensor.data as ArrayBufferView & { length: number };
    if (tensor.type === 'float32' && data instanceof Float32Array) return data;
    if (tensor.type === 'float16' && ArrayBuffer.isView(data) && (data as unknown as { BYTES_PER_ELEMENT: number }).BYTES_PER_ELEMENT === 2) {
      return new Uint16Array(data.buffer, data.byteOffset, data.length);
    }
    throw new Error(`${name} must be float16 or float32 scores.`);
  }

  /** Encoder inputs; LLM graphs also take the audio placeholder count (the lane pass feeds 1 and fetches no embeddings). */
  function encoderInputs(features: AsrFrontendFeatures, model: E2EModel, audioTokens = 1): Record<string, ort.Tensor> {
    return { features: new ort.Tensor('float16', features.data, [1, MEL_BINS, features.frames]),
      feature_lengths: new ort.Tensor('int64', BigInt64Array.of(BigInt(features.frames)), [1]),
      ...model.audioEmbeddings ? { [E2E_AUDIO_TOKEN_INPUT]: new ort.Tensor('int64', BigInt64Array.of(BigInt(audioTokens)), [1]) } : {} };
  }

  /** Copy only owned frames before disposing ORT outputs; context never enters the lane twice. */
  async function runSharedWindow(features: AsrFrontendFeatures, lane: SharedLane, startSample: number,
    keepFrom: number, keepTo: number, model: E2EModel): Promise<void> {
    const session = await getNeuralSession('e2e'), inputs = encoderInputs(features, model);
    let output: ort.InferenceSession.ReturnType;
    try { output = await session.run(inputs, [...E2E_LANE_OUTPUTS, ...lane.angleLogits ? [E2E_ANGLE_OUTPUT] : []]); }
    finally { for (const tensor of Object.values(inputs)) tensor.dispose(); }
    try {
      const length = tensorEncodedLength(output.encoded_lengths), left = keepFrom - startSample / SHARED_FRAME_SAMPLES;
      const right = keepTo - startSample / SHARED_FRAME_SAMPLES;
      if (length !== Math.ceil(features.frames / 4) || left < 0 || right > length) throw new Error('Shared encoder window does not cover its owned frames.');
      const encoded = tensorScores(output.encoder_features, length, SHARED_FEATURE_DIM, 'encoder_features');
      if (!(encoded instanceof Uint16Array)) throw new Error('Shared encoder cache requires the release FP16 features.');
      lane.features.set(encoded.subarray(left * SHARED_FEATURE_DIM, right * SHARED_FEATURE_DIM), keepFrom * SHARED_FEATURE_DIM);
      const caches: Array<[string, Uint16Array, number]> = [['log_probs', lane.logProbs, model.config.vocabularySize]];
      if (lane.angleLogits) caches.push([E2E_ANGLE_OUTPUT, lane.angleLogits, model.config.angleClasses.length]);
      for (const [name, target, width] of caches) {
        const source = tensorScores(output[name], length, width, name);
        if (!(source instanceof Uint16Array)) throw new Error(`Shared ${name} cache requires release FP16 scores.`);
        target.set(source.subarray(left * width, right * width), keepFrom * width);
      }
    } finally { for (const tensor of Object.values(output)) tensor.dispose(); }
  }

  /** One LLM decoder piece: the encoder's audio_embeddings [N, 2048] for N audio placeholders, copied off ORT. `key` is
   * the shared graph, or the bundle's declared LLM-only encoder. */
  async function runEncoderEmbeddings(features: AsrFrontendFeatures, audioTokens: number, model: E2EModel,
    key: 'e2e' | 'llmEncoder'): Promise<Float32Array> {
    const session = await getNeuralSession(key), inputs = encoderInputs(features, model, audioTokens);
    let output: ort.InferenceSession.ReturnType;
    try { output = await session.run(inputs, [E2E_EMBEDDINGS_OUTPUT]); }
    finally { for (const tensor of Object.values(inputs)) tensor.dispose(); }
    try {
      const tensor = output[E2E_EMBEDDINGS_OUTPUT];
      if (tensor?.type !== 'float32' || !(tensor.data instanceof Float32Array) || tensor.dims.length !== 2 ||
          tensor.dims[0] !== audioTokens || tensor.dims[1] !== LFM3_HIDDEN_SIZE) {
        throw new Error(`audio_embeddings must be float32 [${audioTokens}, ${LFM3_HIDDEN_SIZE}], received [${tensor?.dims.join(', ') ?? 'none'}].`);
      }
      if (tensor.data.some(value => !Number.isFinite(value))) throw new Error('The encoder returned nonfinite audio embeddings.');
      return tensor.data.slice();
    } finally { for (const tensor of Object.values(output)) tensor.dispose(); }
  }


  async function prepareAsrFeatures(samples: Float32Array): Promise<AsrFrontendFeatures> {
    asrFrontend ??= new LocalAsrFrontendClient(parseAsrFrontend(await cachedJson(E2E_FRONTEND_PATH)), dependencies.createAsrFrontendWorker);
    const lane = activePipelineLane, total = featureFrameCount(samples.length);
    emitInferenceProgress(activePipelineCallbacks, { phase: 'asr-frontend', model: 'asr-frontend', lane, completed: 0, total, unit: 'frames' });
    const features = await asrFrontend.extract(samples, { onProgress: progress => emitInferenceProgress(activePipelineCallbacks, {
      phase: 'asr-frontend', model: 'asr-frontend', lane, completed: progress.completed, total: progress.total, unit: 'frames'
    }) });
    emitInferenceProgress(activePipelineCallbacks, { phase: 'asr-frontend', model: 'asr-frontend', lane, completed: features.frames, total, unit: 'frames' });
    return features;
  }

  /** At most the current and one prepared-next chunk; iterator close cancels unconsumed CPU work. */
  async function* prepareAsrChunks(chunks: readonly Float32Array[], prepare = prepareAsrFeatures,
    cancel: () => void = () => asrFrontend?.cancel('ASR feature lookahead closed')): AsyncGenerator<AsrFrontendFeatures, void> {
    let pending = chunks.length ? prepare(chunks[0]) : undefined;
    try {
      for (let index = 0; index < chunks.length; index++) {
        const features = await pending!;
        pending = index + 1 < chunks.length ? prepare(chunks[index + 1]) : undefined;
        // A next-chunk worker failure may arrive while the current GPU run is in flight.
        void pending?.catch(() => undefined);
        yield features;
      }
    } finally { if (pending) cancel(); }
  }

  class LocalStageProfile {
    private readonly totals: Record<string, number> = {};
    private readonly active = new Map<string, { phase: string; startedAt: number }>();

    record(progress: LocalInferenceProgress, now = performance.now()): LocalInferenceProgress {
      const scope = progress.model ?? '__pipeline';
      let stage = this.active.get(scope);
      if (stage && stage.phase !== progress.phase) {
        this.totals[stage.phase] = (this.totals[stage.phase] ?? 0) + now - stage.startedAt;
        this.active.delete(scope);
        stage = undefined;
      }
      stage ??= { phase: progress.phase, startedAt: progress.phaseStartedAtMs ?? now };
      this.active.set(scope, stage);
      const completed = progress.phaseCompleted === true || progress.total > 0 && progress.completed >= progress.total;
      if (completed) {
        this.totals[stage.phase] = (this.totals[stage.phase] ?? 0) + now - stage.startedAt;
        this.active.delete(scope);
      }
      return { ...progress, phaseStartedAtMs: stage.startedAt, phaseEndedAtMs: now, phaseCompleted: completed };
    }

    finish(now = performance.now()): Readonly<Record<string, number>> {
      for (const stage of this.active.values()) this.totals[stage.phase] = (this.totals[stage.phase] ?? 0) + now - stage.startedAt;
      this.active.clear();
      return this.snapshot(now);
    }

    snapshot(now = performance.now()): Readonly<Record<string, number>> {
      const result = { ...this.totals };
      for (const stage of this.active.values()) result[stage.phase] = (result[stage.phase] ?? 0) + now - stage.startedAt;
      return Object.freeze(result);
    }
  }

  function emitInferenceProgress(callbacks: InferenceCallbacks | undefined, progress: LocalInferenceProgress): void {
    const now = performance.now();
    // A queued request must never add its waiting phase to the currently running task.
    const profile = progress.phase === 'waiting-local-pipeline' && progress.completed === 0 ? undefined : stageProfile;
    const timed = profile?.record(progress, now) ?? { ...progress, phaseStartedAtMs: progress.phaseStartedAtMs ?? now, phaseEndedAtMs: now, phaseCompleted: false };
    if (currentVerification && progress.phase !== 'waiting-local-pipeline') {
      timed.validationOnly = currentVerification.validationOnly;
      timed.strictNumericPass = currentVerification.strictNumericPass;
    }
    try { callbacks?.onInferenceProgress?.(timed); } catch { /* Progress is observational. */ }
  }

  async function encodeSharedLane(lane: string, captured: InferenceAudioTrack, maxDurationSeconds: number | null,
    model: E2EModel, angles: boolean, callbacks?: InferenceCallbacks): Promise<SharedLane> {
    activePipelineLane = lane;
    if (!captured.originalBlob?.size) throw new Error(`Audio for speaker "${lane}" is missing. Reload the task and try again.`);
    emitInferenceProgress(callbacks, { phase: 'decoding-audio', lane, completed: 0, total: 1, unit: 'lanes' });
    const audio = await prepareDraftAudio(captured.originalBlob, maxDurationSeconds), frames = sharedFrameCount(audio.raw.length);
    pipelineAudioInputs.push(Object.freeze({ lane, ...audio.inputAudio }));
    emitInferenceProgress(callbacks, { phase: 'decoding-audio', lane, completed: 1, total: 1, unit: 'lanes' });
    const cached: SharedLane = { ...audio, lane, frames, features: new Uint16Array(frames * SHARED_FEATURE_DIM),
      logProbs: new Uint16Array(frames * model.config.vocabularySize),
      angleLogits: angles ? new Uint16Array(frames * model.config.angleClasses.length) : null, db: segmentationDbfs(audio.raw) };
    const plans = sharedEncoderWindows(audio.raw.length);
    emitInferenceProgress(callbacks, { phase: 'shared-encoder', model: E2E_GRAPH_PATH, lane, completed: 0, total: plans.length, unit: 'owned windows' });
    const features = prepareAsrChunks(plans.map(plan => audio.raw.subarray(plan.startSample, plan.endSample)));
    try {
      for (const [index, plan] of plans.entries()) {
        const prepared = await features.next();
        if (prepared.done) throw new Error('Feature lookahead omitted an owned encoder window.');
        await runSharedWindow(prepared.value, cached, plan.startSample, plan.keepFrom, plan.keepTo, model);
        emitInferenceProgress(callbacks, { phase: 'shared-encoder', model: E2E_GRAPH_PATH, lane, completed: index + 1, total: plans.length, unit: 'owned windows' });
      }
    } finally { await features.return(); }
    return cached;
  }

  function yieldCpuSlice(): Promise<void> {
    const { promise, resolve } = Promise.withResolvers<void>();
    setTimeout(resolve, 0);
    return promise;
  }

  async function inferVocalGuard10ms(mel: Uint16Array, frames: number, guardDb: Float32Array, lane: string, callbacks?: InferenceCallbacks): Promise<Float32Array> {
    const probs = new Float32Array(frames * 2);
    if (!frames) return probs;
    const session = await getNeuralSession('vocalGuard');
    const runChunk = async (lo: number, hi: number, keepStart: number, keepEnd: number) => {
      const length = hi - lo;
      const buf = new Float32Array(length * 65);
      for (let t = 0; t < length; t++) {
        const src = (lo + t) * 64, dst = t * 65;
        for (let b = 0; b < 64; b++) buf[dst + b] = edgeHalfToFloat(mel[src + b]!);
        buf[dst + 64] = guardDb[lo + t] ?? -100;
      }
      const input = new ort.Tensor('float32', buf, [1, length, 65]);
      let outputs: ort.InferenceSession.ReturnType;
      try { outputs = await session.run({ mel_db: input }, ['logits']); } finally { input.dispose(); }
      try {
        const logits = tensorScores(outputs.logits, length, 2, 'vocalGuard logits');
        if (!(logits instanceof Float32Array)) throw new Error('VocalGuard logits must remain FP32.');
        for (let t = keepStart; t < keepEnd; t++) {
          const base = (t - lo) * 2;
          const lv = logits[base]!, lf = logits[base + 1]!;
          if (!Number.isFinite(lv) || !Number.isFinite(lf)) throw new Error('VocalGuard returned nonfinite logits.');
          probs[t * 2] = 1 / (1 + Math.exp(-lv));
          probs[t * 2 + 1] = 1 / (1 + Math.exp(-lf));
        }
      } finally { for (const output of Object.values(outputs)) output.dispose(); }
    };
    if (frames <= 12000) {
      await runChunk(0, frames, 0, frames);
      emitInferenceProgress(callbacks, { phase: 'learned-rows', model: NEURAL_GRAPHS.vocalGuard, lane, completed: frames, total: frames, unit: 'frames' });
    } else {
      const core = 6000, ctx = 400;
      for (let s = 0; s < frames; s += core) {
        const e = Math.min(frames, s + core);
        await runChunk(Math.max(0, s - ctx), Math.min(frames, e + ctx), s, e);
        emitInferenceProgress(callbacks, { phase: 'learned-rows', model: NEURAL_GRAPHS.vocalGuard, lane, completed: e, total: frames, unit: 'frames' });
      }
    }
    return probs;
  }

  async function extractEdgeMelAndStats(own: SharedLane, sidecar: SegmentationModel, callbacks?: InferenceCallbacks) {
    const reader = createEdgeMelReader(own.raw, sidecar.edge), statistics = createEdgeStatisticsAccumulator(reader.frames);
    const mel = new Uint16Array(reader.frames * 64), batchFrames = 512;
    for (let first = 0; first < reader.frames; first += batchFrames) {
      const count = Math.min(batchFrames, reader.frames - first), values = reader.read(first, count);
      statistics.addMean(values);
      for (let i = 0; i < values.length; i++) mel[first * 64 + i] = float32ToFloat16(values[i]);
      emitInferenceProgress(callbacks, { phase: 'edge-mel', model: 'edge-frontend', lane: own.lane,
        completed: first + count, total: reader.frames, unit: 'frames' });
      await yieldCpuSlice();
    }
    statistics.beginVariance();
    const scratch = new Float32Array(batchFrames * 64);
    for (let first = 0; first < reader.frames; first += batchFrames) {
      const count = Math.min(batchFrames, reader.frames - first) * 64, values = scratch.subarray(0, count);
      for (let i = 0; i < count; i++) values[i] = edgeHalfToFloat(mel[first * 64 + i]);
      statistics.addVariance(values);
      emitInferenceProgress(callbacks, { phase: 'edge-statistics', model: 'edge-frontend', lane: own.lane,
        completed: first + count / 64, total: reader.frames, unit: 'frames' });
      await yieldCpuSlice();
    }
    return { mel, frames: reader.frames, stats: statistics.finish() };
  }

  async function inferLearnedRows(own: SharedLane, peer: SegmentationPeer<Uint16Array> | null, model: E2EModel, callbacks?: InferenceCallbacks): Promise<LearnedRow[]> {
    if (!own.frames) return [];
    const sidecar = await getSegmentationModel(), v3 = sidecar.schema === 'babel-e2e-segmentation-v3';
    const effectivePeer = sidecar.standalone ? null : peer;
    let cachedMel: { mel: Uint16Array; frames: number; stats: ReturnType<ReturnType<typeof createEdgeStatisticsAccumulator>['finish']> } | null = null;
    let ctcAux: Float32Array | null = null;
    let guardProbs: Float32Array | null = null;
    let guardAux: Float32Array | null = null;
    if (v3) {
      cachedMel = await extractEdgeMelAndStats(own, sidecar, callbacks);
      guardProbs = await inferVocalGuard10ms(cachedMel.mel, cachedMel.frames, vocalGuardDbfs(own.raw), own.lane, callbacks);
      ctcAux = extractSegmentationCtcAux(own.logProbs, own.frames, model.config.vocabularySize, model.config.blankId, model.config.tokenizer.squareIds);
      guardAux = poolVocalGuardAux(guardProbs, own.frames);
    }
    const session = await getNeuralSession('segmentation');
    const probabilities = new Float32Array(own.frames * 3);
    for (const chunk of segmentationChunks(own.frames)) {
      const packed = packSegmentationChunk(own.features, effectivePeer?.features ?? null, own.db, effectivePeer?.db ?? null, chunk);
      const aux = v3 ? packSegmentationAuxChunk(ctcAux!, guardAux!, chunk) : null;
      const inputs: Record<string, ort.Tensor> = {
        own_features: new ort.Tensor('float16', packed.own, [1, chunk.frames, SHARED_FEATURE_DIM]),
        other_features: new ort.Tensor('float16', packed.other, [1, chunk.frames, SHARED_FEATURE_DIM]),
        energy: new ort.Tensor('float32', packed.energy, [1, chunk.frames, 6]),
        ...aux ? {
          ctc_aux: new ort.Tensor('float32', aux.ctcAux, [1, chunk.frames, 4]),
          guard_aux: new ort.Tensor('float32', aux.guardAux, [1, chunk.frames, 4])
        } : {},
        valid: new ort.Tensor('bool', packed.mask, [1, chunk.frames])
      };
      let outputs: ort.InferenceSession.ReturnType;
      try { outputs = await session.run(inputs, ['logits']); }
      finally { for (const input of Object.values(inputs)) input.dispose(); }
      try {
        const logits = tensorScores(outputs.logits, chunk.frames, 3, 'segmentation logits');
        if (!(logits instanceof Float32Array)) throw new Error('Segmentation logits must remain FP32.');
        for (let frame = chunk.coreStart; frame < chunk.coreEnd; frame++) for (let channel = 0; channel < 3; channel++) {
          const logit = logits[(frame - chunk.start) * 3 + channel];
          if (!Number.isFinite(logit)) throw new Error('Segmentation head returned nonfinite logits.');
          probabilities[frame * 3 + channel] = 1 / (1 + Math.exp(-logit));
        }
      } finally { for (const output of Object.values(outputs)) output.dispose(); }
      emitInferenceProgress(callbacks, { phase: 'learned-rows', model: NEURAL_GRAPHS.segmentation, lane: own.lane,
        completed: chunk.coreEnd, total: own.frames, unit: 'frames' });
    }
    const candidates = segmentationCandidates(probabilities, own.db, sidecar.decoder);
    if (!candidates.length) return [];
    // Cache the FP16 mel once; statistics and edge requests read it without a second frontend pass.
    const { mel, stats } = cachedMel ?? await extractEdgeMelAndStats(own, sidecar, callbacks);
    const requests = [...segmentationEdgeRequests(candidates)];
    const starts: (number | null)[] = new Array(candidates.length).fill(null), ends = starts.slice();
    const edgeSession = await getNeuralSession('edges');
    const halfWindow = sidecar.decoder.halfWindowFrames, edgeWidth = 2 * halfWindow + 1, edgeChannels = v3 ? 77 : 71;
    for (let first = 0; first < requests.length; first += 64) {
      const batch = requests.slice(first, first + 64);
      const melReader = (frame: number, target: Float32Array) => {
        for (let band = 0; band < 64; band++) target[band] = edgeHalfToFloat(mel[frame * 64 + band]);
      };
      const packed = v3
        ? packEdgeWindowsV3(batch, own.db, effectivePeer?.edgeDb ?? null, probabilities, ctcAux!, guardProbs!, stats, melReader)
        : packEdgeWindows(batch, own.db, effectivePeer?.edgeDb ?? null, stats, melReader);
      const input = new ort.Tensor('float32', packed.data, [batch.length, edgeWidth, edgeChannels]);
      let outputs: ort.InferenceSession.ReturnType;
      try { outputs = await edgeSession.run({ windows: input }, ['logits']); } finally { input.dispose(); }
      try {
        const logits = outputs.logits;
        if (logits?.type !== 'float32' || !(logits.data instanceof Float32Array) || logits.dims.length !== 2 ||
            logits.dims[0] !== batch.length || logits.dims[1] !== edgeWidth || logits.data.some(x => !Number.isFinite(x))) {
          throw new Error('Edge head returned invalid FP32 logits.');
        }
        decodeEdgeLogits(logits.data, packed.valid, batch, halfWindow).forEach((seconds, index) => {
          (batch[index].kind === 0 ? starts : ends)[batch[index].row] = seconds;
        });
      } finally { for (const output of Object.values(outputs)) output.dispose(); }
      emitInferenceProgress(callbacks, { phase: 'learned-edges', model: NEURAL_GRAPHS.edges, lane: own.lane,
        completed: first + batch.length, total: requests.length, unit: 'edges' });
    }
    // The accepted boundary clock is ceil(N/160)*10ms, not the raw duration or CTC frame count.
    return learnedRowSamples(assembleSegmentationRows(candidates, starts, ends, sidecar.decoder.padStartSeconds, sidecar.decoder.padEndSeconds));
  }

  /** One learned row through the LLM text decoder: the row's 16 kHz lane audio (rows over the declared whole-row limit,
   * default 20 s, cut at low-energy points into pieces of at most 18 s) -> ASR features -> encoder audio_embeddings (the
   * declared LLM-only encoder, else the shared graph) -> greedy LFM3 text, pieces joined by one space. The stored text
   * is that text under llmRowText (the "Unnecessary ё" rule; a runaway row becomes the row's CTC text, counted in the
   * execution diagnostic); its literal units are force-aligned on the row's cached CTC window (the same window and
   * clock as a CTC row decode) for unit timing. */
  async function transcribeLlmRow(own: SharedLane, rows: readonly LearnedRow[], segmentIndex: number, decoder: Lfm3Decoder,
    declaration: TextDecoderDeclaration, model: E2EModel, resources: E2ETextResources, callbacks?: InferenceCallbacks): Promise<DecodedLlmChunk | null> {
    const row = rows[segmentIndex]!;
    const window = rowDecodeWindow(row, own.frames, rows[segmentIndex - 1]?.endSample ?? null, rows[segmentIndex + 1]?.startSample ?? null);
    if (!window) return null;
    const encoderKey = declaration.encoder ? 'llmEncoder' as const : 'e2e' as const;
    const encoderModel = declaration.encoder ? await getLlmEncoderModel() : model;
    const wholeRowSamples = declaration.wholeRowMaxSeconds === undefined ? undefined : Math.floor(declaration.wholeRowMaxSeconds * SAMPLE_RATE);
    const samples = own.raw.subarray(row.startSample, row.endSample), texts: string[] = [], pieces: L0LlmChunk['pieces'] = [];
    const speculative = declaration.speculative;
    const draftEncoder = speculative ? await getLfm3DraftEncoder({ ...declaration, speculative }) : null;
    for (const [start, end] of llmRowPieces(samples, row.endSample - row.startSample, SAMPLE_RATE, wholeRowSamples)) {
      activePipelineSignal?.throwIfAborted();
      const piece = llmPieceAudio(samples, start, end), seconds = piece.length / SAMPLE_RATE, total = decoder.maxNewTokens(seconds);
      const embeddings = await runEncoderEmbeddings(await prepareAsrFeatures(piece), decoder.audioTokenCount(piece.length), encoderModel, encoderKey);
      // The piece's greedy CTC text from the lane's cached scores: speculative drafts (lossless; speed only) and, for a
      // decoder that declares ctcHint, the text it reads after the audio.
      let speculation: Lfm3Speculation | undefined, hint: number[] | undefined;
      if (speculative && draftEncoder) {
        const [first, last] = rowFrameSpan({ ...row, startSample: row.startSample + start, endSample: row.startSample + end }, own.frames);
        const ctcText = ctcGreedyText(own.logProbs, model, first, last);
        const drafter = new Lfm3CtcDrafter(ctcText, draftEncoder);
        speculation = { draft: (text, maxTokens) => drafter.draft(text, maxTokens), maxDraftTokens: speculative.maxDraftTokens,
          maxRunTokens: speculative.maxRunTokens };
        if (declaration.ctcHint) hint = draftEncoder.encode(lfm3CtcHintText(declaration.ctcHint.label, ctcText));
      }
      const progress = (completed: number, phaseCompleted = false) => emitInferenceProgress(callbacks, { phase: 'row-llm', model: 'lfm3',
        lane: own.lane, clip: segmentIndex + 1, completed, total, unit: 'generated tokens', phaseCompleted });
      progress(0);
      // The ORT 1.30 decoder shares the GPU admission queue with the JSEP graphs and enhancement.
      const generation = await runExclusiveGpuInference(() => decoder.generate(embeddings, seconds,
        { signal: activePipelineSignal, onToken: token => progress(token.index + 1), speculation, hint }));
      progress(generation.ids.length, true);
      if (pipelineTextDecoder) {
        pipelineTextDecoder.runs++;
        pipelineTextDecoder[generation.stoppedBy === 'stop' ? 'stopped' : 'lengthLimited']++;
        pipelineTextDecoder.generatedTokens += generation.ids.length;
        pipelineTextDecoder.prefillMs += generation.timings.prefillMs;
        pipelineTextDecoder.decodeMs += generation.timings.decodeMs;
        pipelineTextDecoder.decodeRuns += generation.timings.decodeRuns;
        pipelineTextDecoder.draftedTokens += generation.timings.draftedTokens;
        pipelineTextDecoder.acceptedTokens += generation.timings.acceptedTokens;
        if (generation.hintTokens) pipelineTextDecoder.ctcHintRuns++;
        pipelineTextDecoder.graphCapture = decoder.graphCapture;
      }
      if (generation.text) texts.push(generation.text);
      pieces.push({ startSample: row.startSample + start, endSample: row.startSample + end, generatedTokens: generation.ids.length,
        stoppedBy: generation.stoppedBy });
    }
    const text = llmRowText(texts.join(' '), own, row, segmentIndex, window, model, resources, pipelineTextDecoder);
    return llmRowChunk(segmentIndex, window, rowFrameSpan(row, own.frames), own.logProbs, text, pieces, model, resources);
  }

  /** Encode every lane (the learned rows of each lane read its peer's features), then learn each lane's rows. `onLane`
   * runs right after a lane's rows, so row text keeps the original lane-by-lane progress order. One or two lanes: the
   * peer is the other lane. Three or more: only with an explicit `multiPeer` mode (segmentationPeer). */
  async function encodeLanes(tracks: readonly { lane: string; audio: InferenceAudioTrack }[], maxDurationSeconds: number | null,
    model: E2EModel, angles: boolean, callbacks: InferenceCallbacks | undefined,
    onLane: (lane: EncodedLane) => Promise<void>, multiPeer?: MultiPeerMode): Promise<EncodedLane[]> {
    if (tracks.length > MAX_SPEAKER_LANES) throw new SpeakerLaneLimitError(tracks.length);
    // SegmentationHead v1 reads one peer lane: more speakers need an explicit multi-peer mode.
    if (tracks.length > LEARNED_SEGMENTATION_MAX_LANES && !isMultiPeerMode(multiPeer)) throw new LearnedSegmentationLaneLimitError(tracks.length);
    if (tracks.length < 1) throw new Error('Shared learned segmentation requires one or two full speaker lanes on a common origin.');
    // A benchmark batch may run several recordings inside one admitted pipeline.
    // Report only graphs requested by this recording, never a prior clip's edge run.
    requestedGraphs.clear();
    pipelineAudioInputs.length = 0;
    await getSegmentationModel();
    await requireHardwareGpu(0);
    const shared: SharedLane[] = [], encoded: EncodedLane[] = [];
    for (const track of tracks) shared.push(await encodeSharedLane(track.lane, track.audio, maxDurationSeconds, model, angles, callbacks));
    for (let laneIndex = 0; laneIndex < shared.length; laneIndex++) {
      const own = shared[laneIndex];
      activePipelineLane = own.lane;
      const lane = { own, rows: await inferLearnedRows(own, segmentationPeer(shared, laneIndex, own.frames, SHARED_FEATURE_DIM, multiPeer), model, callbacks) };
      encoded.push(lane);
      await onLane(lane);
    }
    return encoded;
  }

  /** Timing words of one lane from its cached CTC scores: the word-LM search of bundles that ship it, otherwise the
   * grammar-constrained best path. No LLM: these words only place timestamps; Draft text is a separate pass. */
  async function timingWordLane(taskId: string, { own, rows }: EncodedLane, model: E2EModel, resources: E2ETextResources,
    bundleIdentity: string, runtimeBuildSha256: string | undefined, callbacks?: InferenceCallbacks): Promise<RecognizedLane> {
    const chunks: DecodedChunk[] = [];
    const decoderModel = model.config.search ? 'ctc-lm' : 'ctc';
    for (const [segmentIndex, row] of rows.entries()) {
      activePipelineSignal?.throwIfAborted();
      const window = rowDecodeWindow(row, own.frames, rows[segmentIndex - 1]?.endSample ?? null, rows[segmentIndex + 1]?.startSample ?? null);
      if (window) {
        emitInferenceProgress(callbacks, { phase: 'row-text-decode', model: decoderModel, lane: own.lane, clip: segmentIndex + 1,
          completed: 0, total: window.frames, unit: 'cached frames' });
        chunks.push(timingRowChunk(own, row, segmentIndex, window, model, resources));
        emitInferenceProgress(callbacks, { phase: 'row-text-decode', model: decoderModel, lane: own.lane, clip: segmentIndex + 1,
          completed: window.frames, total: window.frames, unit: 'cached frames' });
        await yieldCpuSlice();
      }
      emitInferenceProgress(callbacks, { phase: 'row-text', lane: own.lane, completed: segmentIndex + 1, total: rows.length, unit: 'learned rows' });
    }
    return { ...await assembleLane(taskId, own.lane, own.pcmSha256, rows, chunks, model, recordProvenance(bundleIdentity, runtimeBuildSha256),
      own.inputAudio, undefined, model.config.search ? undefined : CTC_CONSTRAINED_DECODE), durationSeconds: own.durationSeconds };
  }

  /** LLM text of one lane's learned rows (Draft text): LFM3 rows (llmRowText), force-aligned on the lane's cached CTC scores. */
  async function llmTextLane(taskId: string, { own, rows }: EncodedLane, decoder: Lfm3Decoder, declaration: TextDecoderDeclaration,
    model: E2EModel, resources: E2ETextResources, bundleIdentity: string, runtimeBuildSha256: string | undefined,
    callbacks?: InferenceCallbacks): Promise<RecognizedLane> {
    activePipelineLane = own.lane;
    const chunks: DecodedLlmChunk[] = [];
    for (const [segmentIndex, row] of rows.entries()) {
      activePipelineSignal?.throwIfAborted();
      let chunk: DecodedLlmChunk | null;
      try { chunk = await transcribeLlmRow(own, rows, segmentIndex, decoder, declaration, model, resources, callbacks); }
      catch (error) {
        if (activePipelineSignal?.aborted) throw error;
        // A failed row must surface: no CTC fallback for errors (only a runaway text is replaced, by llmRowText).
        throw actionableError(`LLM text of row ${segmentIndex + 1}/${rows.length} for speaker "${own.lane}" ` +
          `(${(row.startSample / SAMPLE_RATE).toFixed(2)}–${(row.endSample / SAMPLE_RATE).toFixed(2)} s)`, error);
      }
      if (chunk) chunks.push(chunk);
      emitInferenceProgress(callbacks, { phase: 'row-text', lane: own.lane, completed: segmentIndex + 1, total: rows.length, unit: 'learned rows' });
    }
    return { ...await assembleLane(taskId, own.lane, own.pcmSha256, rows, chunks, model, recordProvenance(bundleIdentity, runtimeBuildSha256),
      own.inputAudio, { decodeConfigSha256: declaration.sha256 }), durationSeconds: own.durationSeconds };
  }

  /** This release's provenance, bound into every record assembled by this build. */
  function recordProvenance(bundleIdentity: string, runtimeBuildSha256: string | undefined): E2ERecordProvenance {
    return { releaseId: INFERENCE_RELEASE.id, bundleIdentity, runtimeBuildSha256, applicationSourceSha256: getLocalApplicationSourceSha256(),
      graphSha256: INFERENCE_RELEASE.e2e.graphSha256,
      ctcDecodeConfigSha256: (INFERENCE_RELEASE.resources as Readonly<Record<string, string>>)[E2E_DECODER_PATH],
      segmentationSha256: INFERENCE_RELEASE.resources[SEGMENTATION_SIDECAR_PATH], frontendSha256: INFERENCE_RELEASE.resources[E2E_FRONTEND_PATH] };
  }

  function startTextDecoderDiagnostic(declaration: TextDecoderDeclaration | null): void {
    pipelineTextDecoder = declaration ? { declaration, runs: 0, stopped: 0, lengthLimited: 0, generatedTokens: 0,
      prefillMs: 0, decodeMs: 0, decodeRuns: 0, draftedTokens: 0, acceptedTokens: 0, graphCapture: false, ctcFallbackRows: 0, ctcHintRuns: 0 } : null;
  }

  function requireBundleIdentity(): string {
    if (!currentBundleIdentity) throw new Error('Models aren’t ready. Download and test them in Gold settings.');
    return currentBundleIdentity;
  }

  /** The model test: every lane through the bundle's text decoder (or `textDecoder`), LLM included. */
  async function recognizeSharedLanes(taskId: string, tracks: readonly { lane: string; audio: InferenceAudioTrack }[],
    maxDurationSeconds: number | null, callbacks?: InferenceCallbacks,
    textDecoder: InferenceTextDecoder = 'bundle'): Promise<RecognizedLanes> {
    const runtimeBuildSha256 = getLocalOrtRuntimeBuildSha256(), bundleIdentity = requireBundleIdentity();
    const { mode, declaration } = await resolveTextDecoder(textDecoder);
    startTextDecoderDiagnostic(mode === 'llm' ? declaration : null);
    const [model, resources] = await Promise.all([getE2EModel(), getTextResources()]);
    const ctcModel = mode === 'ctc' ? { ...model, config: { ...model.config, search: await getE2ESearch() } } : null;
    const decoder = declaration && mode === 'llm' ? await getLfm3Decoder(declaration) : null;
    const recognized: RecognizedLane[] = [];
    await encodeLanes(tracks, maxDurationSeconds, model, Boolean(ctcModel), callbacks, async lane => {
      recognized.push(decoder ? await llmTextLane(taskId, lane, decoder, declaration!, model, resources, bundleIdentity, runtimeBuildSha256, callbacks)
        : await timingWordLane(taskId, lane, ctcModel!, resources, bundleIdentity, runtimeBuildSha256, callbacks));
    });
    return { lanes: recognized, mode, declaration };
  }

  /** Timing words: the word-LM search when the bundle ships it, otherwise the constrained best path. */
  async function timingWordModel(model: E2EModel): Promise<E2EModel> {
    if (!model.angleLogits || !currentBundleFiles.has(E2E_DECODER_PATH) || !currentBundleFiles.has(E2E_LM_PATH)) return model;
    return { ...model, config: { ...model.config, search: await getE2ESearch() } };
  }

  function clearTaskCaches(): void {
    taskCache.clear();
    draftTextCache.clear();
    retainedEncoding = null;
  }

  async function ensureCurrentBundle(): Promise<string> {
    const descriptor = await dependencies.modelFiles.getDescriptor();
    if (!descriptor) throw new Error('Models are missing. Download them in Gold settings.');
    if (descriptor.identity !== currentBundleIdentity) {
      await releaseSession();
      e2eModelPromise = null; llmEncoderModelPromise = null; e2eSearchPromise = null; textDecoderPromise = null; textResourcesPromise = null;
      placementPolicyPromise = null; segmentationModelPromise = null;
      placementDiagnostics.clear();
      reusableModelBytes.clear(); reusableModelByteCount = 0;
      clearTaskCaches();
      currentBundleIdentity = descriptor.identity;
      currentBundleFiles = new Set((descriptor.files ?? []).map(file => file.path));
    }
    currentVerification = descriptor.verification;
    return descriptor.identity;
  }


  function executionDiagnostic(): LocalExecutionDiagnostic {
    if (!adapterDiagnostic || !currentBundleIdentity) throw new Error('The hardware WebGPU execution descriptor is unavailable.');
    const runtimeBuildSha256 = getLocalOrtRuntimeBuildSha256(), applicationSourceSha256 = getLocalApplicationSourceSha256();
    const diagnostics = [...requestedGraphs].map(key => {
      const path = NEURAL_GRAPHS[key], diagnostic = placementDiagnostics.get(path);
      if (!diagnostic || diagnostic.verifiedGpuNodes !== diagnostic.requiredGpuNodes || diagnostic.verifiedRuns < 1 ||
          diagnostic.executedRuns !== diagnostic.verifiedRuns) {
        throw new Error(`Strict neural WebGPU placement has not been proved for ${path}.`);
      }
      return diagnostic;
    });
    const release = INFERENCE_RELEASE.e2e;
    return Object.freeze({ provider: 'webgpu', shaderF16: true, observedNeuralCpuFallback: false,
      model: Object.freeze({ architecture: E2E_ARCHITECTURE, releaseId: INFERENCE_RELEASE.id, checkpointSha256: release.checkpointSha256,
        graphSha256: release.graphSha256, sidecarSha256: release.sidecarSha256,
        frontendSha256: INFERENCE_RELEASE.resources[E2E_FRONTEND_PATH], segmentationSha256: INFERENCE_RELEASE.resources[SEGMENTATION_SIDECAR_PATH] }),
      bundleIdentity: currentBundleIdentity, runtimeBuildSha256, applicationSourceSha256, adapter: adapterDiagnostic, stageTimingsMs: stageProfile?.finish() ?? {},
      ...pipelineTextDecoder ? { textDecoder: Object.freeze({ provider: 'webgpu' as const, runtime: 'onnxruntime-web-1.30' as const,
        declarationSha256: pipelineTextDecoder.declaration.sha256, graph: pipelineTextDecoder.declaration.graph,
        precision: pipelineTextDecoder.declaration.precision, requiredBufferBytes: pipelineTextDecoder.declaration.requiredBufferBytes,
        runs: pipelineTextDecoder.runs, stopped: pipelineTextDecoder.stopped, lengthLimited: pipelineTextDecoder.lengthLimited,
        generatedTokens: pipelineTextDecoder.generatedTokens, prefillMs: pipelineTextDecoder.prefillMs, decodeMs: pipelineTextDecoder.decodeMs,
        decodeRuns: pipelineTextDecoder.decodeRuns, draftedTokens: pipelineTextDecoder.draftedTokens, acceptedTokens: pipelineTextDecoder.acceptedTokens,
        graphCapture: pipelineTextDecoder.graphCapture, ctcFallbackRows: pipelineTextDecoder.ctcFallbackRows,
        ctcHintRuns: pipelineTextDecoder.ctcHintRuns,
        decodeTokensPerSecond: pipelineTextDecoder.decodeMs > 0 ? pipelineTextDecoder.generatedTokens / (pipelineTextDecoder.decodeMs / 1000) : null }) } : {},
      verification: currentVerification ? Object.freeze({ ...currentVerification }) : null,
      audioInputs: Object.freeze([...pipelineAudioInputs]),
      placementAudit: Object.freeze({ method: 'source-nodes-and-webgpu-dispatch-profile', auditScope: 'every-run', subsequentRuns: 'profiled',
        graphOptimizations: 'disabled', hostMetadataAllowed: true, cpuAttemptsPrevented: false, graphs: Object.freeze(diagnostics) }) });
  }

  function modelsSummary(mode: TextDecoderMode, declaration: TextDecoderDeclaration | null, wordLm = true): Record<string, unknown> {
    const release = INFERENCE_RELEASE.e2e;
    const name = mode === 'llm' ? 'GigaAM-v3 shared encoder (CTC alignment) + LFM3-Audio text'
      : wordLm ? 'GigaAM-v3 e2e-tag (CTC text + angle spans)' : 'GigaAM-v3 e2e-tag (CTC timing words, constrained best path)';
    return Object.freeze({
      release: INFERENCE_RELEASE.id,
      e2e: Object.freeze({ name,
        architecture: E2E_ARCHITECTURE, graph: E2E_GRAPH_PATH,
        graphSha256: release.graphSha256, checkpointSha256: release.checkpointSha256, sidecarSha256: release.sidecarSha256,
        runtime: 'onnxruntime-web', executionProviders: Object.freeze(['webgpu']), inputDtype: 'float16', audio: 'original', llm: mode === 'llm',
        ...declaration && mode === 'llm' ? { textDecoder: Object.freeze({ declaration: LFM3_TEXT_DECODER_PATH, sha256: declaration.sha256,
          graph: declaration.graph, precision: declaration.precision, runtime: 'onnxruntime-web-1.30', decoding: 'greedy' }) } : {} }),
      segmentation: Object.freeze({ graphs: requestedGraphs.has('vocalGuard')
          ? [NEURAL_GRAPHS.segmentation, NEURAL_GRAPHS.edges, NEURAL_GRAPHS.vocalGuard]
          : [NEURAL_GRAPHS.segmentation, NEURAL_GRAPHS.edges],
        sidecarSha256: INFERENCE_RELEASE.resources[SEGMENTATION_SIDECAR_PATH], frontendSha256: INFERENCE_RELEASE.resources[E2E_FRONTEND_PATH],
        acousticEncoders: 1, pairedLanes: true, audio: 'original-mono-resample-poly', activityAdmission: false }),
      execution: executionDiagnostic()
    });
  }

  /** Model test (settings sample / chosen clip): the bundle's default text decoder, or `textDecoder` when given. */
   async function transcribe(blob: Blob, options: { maxDurationSeconds?: number | null;
    callbacks?: InferenceCallbacks; signal?: AbortSignal; textDecoder?: InferenceTextDecoder } = {}): Promise<LocalTranscriptResult> {
    return runLocalPipeline(async () => {
      try {
        options.signal?.throwIfAborted();
        activePipelineSignal = options.signal;
        await ensureCurrentBundle();
        const { lanes: [lane] } = await recognizeSharedLanes('local-model-test', [{ lane: 'test', audio: {
          originalBlob: blob
        } }], resolveMaxDurationSeconds(options.maxDurationSeconds), options.callbacks, options.textDecoder);
        options.signal?.throwIfAborted();
        if (!lane.track.tokens.length) throw new Error('No speech heard. Try a clip with speech.');
        // The model test must execute every installed graph, including the LLM text decoder of an LLM bundle.
        if (pipelineTextDecoder && pipelineTextDecoder.runs === 0) throw new Error('The LLM text model did not run on this clip. Try a clip with speech.');
        const model = await getE2EModel();
        return { text: lane.cached.segmentUnits.map((_, segment) => renderLaneSegment(lane.cached, segment, model)).join('\n'),
          durationSeconds: lane.durationSeconds, execution: executionDiagnostic(),
          tokens: lane.track.tokens.map(({ text, startSeconds, endSeconds }) => ({ text, startSeconds, endSeconds })) };
      } catch (error) { throw actionableError('transcription', error); }
      finally { activePipelineSignal = undefined; }
    }, options.callbacks);
  }

  function emitTimingStatus(callbacks: InferenceCallbacks | undefined, status: InferenceQueueStatus): void {
    try { callbacks?.onQueueStatus?.(status); } catch { /* Observational queue UI must not affect inference. */ }
  }

  /** One- and two-lane results carry no peer rule, so their records and cache entries are unchanged. */
  function withPeerRule(models: Record<string, unknown>, multiPeer: MultiPeerMode | undefined): Record<string, unknown> {
    return multiPeer ? Object.freeze({ ...models, multiPeer }) : models;
  }
  function peerRuleField(multiPeer: MultiPeerMode | undefined): { multiPeer?: MultiPeerMode } {
    return multiPeer ? { multiPeer } : {};
  }

  function cacheTask(cache: Map<string, CachedTask>, taskId: string, entry: CachedTask): void {
    cache.delete(taskId); cache.set(taskId, entry);
    if (cache.size > 2) cache.delete(cache.keys().next().value!);
  }

  function timingResponse(taskId: string, recognized: readonly RecognizedLane[], startedAt: number,
    models: Record<string, unknown>): { timing: L0TimingResponse; lanes: Map<string, CachedLane> } {
    const tracks = recognized.map(lane => lane.track), lanes = new Map(recognized.map(lane => [lane.track.lane, lane.cached]));
    return { lanes, timing: { taskId, tracks, models,
      summary: { taskId, trackCount: tracks.length, tokenCount: tracks.reduce((count, track) => count + track.tokens.length, 0),
        latencyMs: Math.round(performance.now() - startedAt), provider: 'browser-local' } } };
  }

  /** Timestamps: encoder, learned rows and CTC timing words only. The LLM never runs here; Draft text is
   * generateDraftText, which reuses this run's retained encoder state. */
   async function generateTiming(taskId: string, getTracks: InferenceTrackSource,
    callbacks?: InferenceCallbacks, signal?: AbortSignal, options: InferenceLaneOptions = {}): Promise<L0TimingResponse> {
    assertOpen();
    const requestId = `browser-local:${taskId}`, queuedAt = performance.now();
    emitTimingStatus(callbacks, { requestId, status: 'preparing' });
    emitInferenceProgress(callbacks, { phase: 'waiting-local-pipeline', completed: 0, total: 1, phaseStartedAtMs: queuedAt });
    return runLocalPipeline(async () => {
      emitInferenceProgress(callbacks, { phase: 'waiting-local-pipeline', completed: 1, total: 1, phaseStartedAtMs: queuedAt });
      const startedAt = performance.now(), identity = await ensureCurrentBundle();
      const prepared = getTracks();
      emitTimingStatus(callbacks, { requestId, status: 'running', position: 0, queuedCount: 0 });
      const runtimeBuildSha256 = getLocalOrtRuntimeBuildSha256(), bundleIdentity = requireBundleIdentity();
      startTextDecoderDiagnostic(null);
      const [model, resources] = await Promise.all([getE2EModel(), getTextResources()]);
      const words = await timingWordModel(model), recognized: RecognizedLane[] = [];
      const encoded = await encodeLanes(prepared, null, model, Boolean(model.angleLogits), callbacks, async lane => {
        recognized.push(await timingWordLane(taskId, lane, words, resources, bundleIdentity, runtimeBuildSha256, callbacks));
      }, options.multiPeer);
      activePipelineLane = undefined;
      const multiPeer = lanePeerRule(prepared.length, options.multiPeer);
      const { timing, lanes } = timingResponse(taskId, recognized, startedAt,
        withPeerRule(modelsSummary('ctc', null, Boolean(words.config.search)), multiPeer));
      cacheTask(taskCache, taskId, { identity, timing, lanes, ...peerRuleField(multiPeer) });
      draftTextCache.delete(taskId);
      retainedEncoding = { taskId, identity, lanes: encoded, ...peerRuleField(multiPeer) };
      emitTimingStatus(callbacks, { requestId, status: 'completed', position: 0, queuedCount: 0 });
      return timing;
    }, callbacks, taskId, signal);
  }

  /** The text model Draft uses: 'llm' needs a draft-text pass, 'ctc' renders the timing words directly. */
   async function resolveDraftTextMode(textDecoder: InferenceTextDecoder = 'bundle'): Promise<TextDecoderMode> {
    beginResourceOperation();
    try {
      await ensureCurrentBundle();
      return (await resolveTextDecoder(textDecoder)).mode;
    } finally { endResourceOperation(); }
  }

  /** LLM Draft text of a task's learned rows. Reuses the timing run's retained encoder state; without it, encodes the
   * task's Original audio again (the same learned rows and row ids). L2 reviewers who never draft never pay for it. */
   async function generateDraftText(taskId: string, getTracks: InferenceTrackSource | null, textDecoder: InferenceTextDecoder = 'bundle',
    callbacks?: InferenceCallbacks, signal?: AbortSignal, options: InferenceLaneOptions = {}): Promise<L0TimingResponse> {
    return runLocalPipeline(async () => {
      const startedAt = performance.now(), identity = await ensureCurrentBundle();
      // A draft text, or retained encoder state, made under another 3+ lane peer rule is not this request's.
      const cached = draftTextCache.get(taskId);
      if (cached?.identity === identity && cached.multiPeer === lanePeerRule(cached.timing.tracks.length, options.multiPeer)) return cached.timing;
      const { mode, declaration } = await resolveTextDecoder(textDecoder);
      if (mode !== 'llm' || !declaration) throw new Error('Draft text uses the timing words when the text model is CTC.');
      const retained = retainedEncoding?.taskId === taskId && retainedEncoding.identity === identity &&
        retainedEncoding.multiPeer === lanePeerRule(retainedEncoding.lanes.length, options.multiPeer) ? retainedEncoding.lanes : null;
      if (!retained && !getTracks) throw new LocalDraftTextUnavailableError(taskId);
      const runtimeBuildSha256 = getLocalOrtRuntimeBuildSha256(), bundleIdentity = requireBundleIdentity();
      startTextDecoderDiagnostic(declaration);
      const [model, resources] = await Promise.all([getE2EModel(), getTextResources()]);
      const decoder = await getLfm3Decoder(declaration), recognized: RecognizedLane[] = [];
      const draftLane = async (lane: EncodedLane) => {
        recognized.push(await llmTextLane(taskId, lane, decoder, declaration, model, resources, bundleIdentity, runtimeBuildSha256, callbacks));
      };
      if (retained) {
        requestedGraphs.clear();
        pipelineAudioInputs.length = 0;
        for (const lane of retained) {
          pipelineAudioInputs.push(Object.freeze({ lane: lane.own.lane, ...lane.own.inputAudio }));
          await draftLane(lane);
        }
      } else {
        await encodeLanes(getTracks!(), null, model, false, callbacks, draftLane, options.multiPeer);
      }
      activePipelineLane = undefined;
      const multiPeer = lanePeerRule(recognized.length, options.multiPeer);
      const { timing, lanes } = timingResponse(taskId, recognized, startedAt, withPeerRule(modelsSummary('llm', declaration), multiPeer));
      cacheTask(draftTextCache, taskId, { identity, timing, lanes, ...peerRuleField(multiPeer) });
      if (retainedEncoding?.taskId === taskId) retainedEncoding = null;
      return timing;
    }, callbacks, taskId, signal);
  }

  function timingMatchesCached(timing: L0TimingResponse, cached: CachedTask): boolean {
    return timing.taskId === cached.timing.taskId && timing.tracks.length === cached.lanes.size &&
      timing.tracks.every(track => cached.lanes.get(track.lane)?.signature === laneSignature(track));
  }

   async function isTimingCurrent(timing: L0TimingResponse): Promise<boolean> {
    beginResourceOperation();
    try { await requireCachedTask(timing.taskId, timing); return true; }
    catch (error) { if (error instanceof LocalTimingUnavailableError) return false; throw error; }
    finally { endResourceOperation(); }
  }

   async function isDraftTextCurrent(draftText: L0TimingResponse): Promise<boolean> {
    beginResourceOperation();
    try { await requireCachedTask(draftText.taskId, draftText, draftTextCache); return true; }
    catch (error) { if (error instanceof LocalTimingUnavailableError) return false; throw error; }
    finally { endResourceOperation(); }
  }

  /**
   * The task's cached timing (or draft text). A supplied record (a volunteer lease, or the host's retained result) is
   * authoritative for its task: when the cache holds a different record for the task, or one of an older bundle, the
   * supplied record is hydrated in its place. Without a supplied record the task must already be cached.
   */
  async function requireCachedTask(taskId: string, timing?: L0TimingResponse, cache = taskCache): Promise<CachedTask> {
    if (timing && timing.taskId !== taskId) throw new LocalTimingUnavailableError(taskId);
    const identity = await ensureCurrentBundle();
    return resolveCachedTask(cache, taskId, identity, timing, async record => hydrateE2ETiming(record, await getE2EModel()));
  }

  async function resolveCachedTask(cache: Map<string, CachedTask>, taskId: string, identity: string,
    timing: L0TimingResponse | undefined, hydrate: (timing: L0TimingResponse) => Promise<Map<string, CachedLane>>): Promise<CachedTask> {
    const cached = cache.get(taskId);
    if (timing && (!cached || cached.identity !== identity || !timingMatchesCached(timing, cached))) {
      const hydrated = { identity, timing, lanes: await hydrate(timing), ...peerRuleField(timingPeerRule(timing)) };
      cacheTask(cache, taskId, hydrated);
      return hydrated;
    }
    if (!cached || cached.identity !== identity) throw new LocalTimingUnavailableError(taskId);
    return cached;
  }

   async function renderSegment(taskId: string, row: E2EDraftRowRequest,
    draftText?: L0TimingResponse | null): Promise<string> {
    beginResourceOperation();
    try {
      // Draft text (LLM rows) when given, otherwise the timing words (CTC text model).
      const cached = await (draftText ? requireCachedTask(taskId, draftText, draftTextCache) : requireCachedTask(taskId));
      const lane = Array.from(cached.lanes.entries()).find(([key]) => key.trim().toLocaleLowerCase() === row.speakerKey.trim().toLocaleLowerCase())?.[1];
      if (!lane) throw new LocalTimingUnavailableError(taskId);
      const text = renderLaneInterval(lane, row.startSeconds, row.endSeconds, await getE2EModel()).text;
      return lane.literal ? text : polishRowText(text);
    } finally { endResourceOperation(); }
  }

   async function renderDraft(timing: L0TimingResponse, preserveRows?: readonly E2EDraftRowRequest[],
    draftText?: L0TimingResponse | null): Promise<L0DraftResponse> {
    beginResourceOperation();
    try {
      const startedAt = performance.now();
      if (draftText) await requireCachedTask(timing.taskId, timing);
      const cached = await (draftText ? requireCachedTask(timing.taskId, draftText, draftTextCache) : requireCachedTask(timing.taskId, timing));
      const { rows, units } = renderTimingRows(cached.timing, cached.lanes, await getE2EModel(), preserveRows);
      if (rows.some(row => row.endSeconds <= row.startSeconds)) throw new Error('Local draft produced a nonpositive-duration learned row.');
      // Rendering decoded units is host work. Preserve the transcription's neural
      // execution evidence even when this renderer is a different browser worker.
      return { rows, summary: { taskId: timing.taskId, trackCount: cached.timing.tracks.length, rowCount: rows.length, wordCount: units,
        latencyMs: Math.round(performance.now() - startedAt), provider: 'browser-local' }, models: cached.timing.models };
    } finally { endResourceOperation(); }
  }

  /** Contract hooks for unit tests and the private browser benchmark (runtime seams; record seams are in core e2e-record). */
   const testing = {
    LocalStageProfile,
    auditSession,
    requireSafeRuntimePath,
    decoderSearchParams,
    cachedArrayBuffer,
    prepareAsrChunks,
    resolveMaxDurationSeconds,
    prepareDraftAudio,
    recordProvenance,
    timingMatchesCached,
    resolveCachedTask,
    draftTextCache,
    tensorScores,
    ensureCurrentBundle,
    getE2EModel,
    resolveTextDecoder
  };
  function dispose(): Promise<void> {
    if (disposing) return disposing;
    disposed = true;
    disposing = localPipelineTail.then(async () => {
      await drainResourceOperations();
      await releaseSession();
      clearTaskCaches();
      reusableModelBytes.clear(); reusableModelByteCount = 0;
      placementDiagnostics.clear(); requestedGraphs.clear(); pipelineAudioInputs.length = 0;
      currentBundleIdentity = null; currentBundleFiles = new Set(); currentVerification = null;
      e2eModelPromise = null; llmEncoderModelPromise = null; e2eSearchPromise = null; textDecoderPromise = null; textResourcesPromise = null;
      placementPolicyPromise = null; segmentationModelPromise = null; pipelineTextDecoder = null;
      gpuPromise = null; gpuDevice = null; adapterDiagnostic = null;
    });
    return disposing;
  }
  return { transcribe, generateTiming, generateDraftText, resolveDraftTextMode, isTimingCurrent, isDraftTextCurrent, renderSegment, renderDraft, dispose, testing };
}
export type InferenceRuntime = ReturnType<typeof createInferenceRuntime>;
