/** Inference contracts shared by hosts: progress, model verification, timing/draft responses and persisted e2e decode
 * records. Extension settings and editor DTOs stay with their extension. */
/** Speaker lanes a task may carry end to end (Babel's native editor sorts 3+ participant recordings into lanes). */
export const MAX_SPEAKER_LANES = 8;

/** Peer rule for three or more speaker lanes (e2e-segmentation segmentationPeer), carried explicitly by requests as
 * `multiPeer`; without it, more than two lanes are refused. 'silent': every lane is timed with no peer, exactly as a
 * lane timed alone. 'loudest' (experimental): the per-frame loudest other lane (loudestSegmentationPeer). */
export type MultiPeerMode = 'silent' | 'loudest';

export function isMultiPeerMode(value: unknown): value is MultiPeerMode {
  return value === 'silent' || value === 'loudest';
}

/** The peer rule a run of `laneCount` lanes uses: the requested mode for three or more lanes, none for one or two (so
 * their cache identities, requests and records are unchanged). Part of every timing/draft-text cache identity. */
export function lanePeerRule(laneCount: number, multiPeer: MultiPeerMode | undefined): MultiPeerMode | undefined {
  return laneCount > 2 ? multiPeer : undefined;
}

/** The peer rule a timing or draft-text response was made with (`models.multiPeer`, recorded for three or more lanes). */
export function timingPeerRule(timing: Pick<L0TimingResponse, 'tracks' | 'models'>): MultiPeerMode | undefined {
  const rule = timing.models?.multiPeer;
  return timing.tracks.length > 2 && isMultiPeerMode(rule) ? rule : undefined;
}

/** A lane's multipart/wire field: `audio:1` … `audio:N`, 1-based in lane order, N ≤ MAX_SPEAKER_LANES. */
export function isSpeakerLaneFieldName(value: unknown): value is `audio:${number}` {
  if (typeof value !== 'string' || !/^audio:[1-9][0-9]*$/.test(value)) return false;
  return Number(value.slice('audio:'.length)) <= MAX_SPEAKER_LANES;
}

export interface LocalModelVerification {
  profile: 'strict-tensor-parity-v1' | 'fp16-semantic-preflight-v1';
  strictNumericPass: boolean;
  validationOnly: boolean;
  productionApproved: boolean;
  evaluatedClips: number;
  strictComparisonPassedClips: number;
  privateVerificationSha256: string;
  applicationDecisionSha256?: string;
  privatePreflightSha256?: string;
  lmBackendPassedClips?: number;
  lmBackendTestedClips?: number;
  lmBackendSemanticExact?: boolean;
  qualityApprovalSha256?: string;
  inferenceClosureSha256?: string;
  approvalMethod?: 'explicit-actual-data-and-native-approval' | 'explicit-owner-test-drive-approval' | 'explicit-owner-reviewed-metrics-approval';
}

export interface LocalInferenceProgress {
  phase: string;
  completed: number;
  total: number;
  lane?: string;
  model?: string;
  unit?: string;
  window?: number;
  batch?: number;
  clip?: number;
  frame?: number;
  /** Actual admitted deployment tier and numerical profile; hardware testing never changes these. */
  validationOnly?: boolean;
  strictNumericPass?: boolean;
  /** Monotonic performance.now() bounds for this phase, through the current observation. */
  phaseStartedAtMs?: number;
  phaseEndedAtMs?: number;
  phaseCompleted?: boolean;
}

export interface L0DraftRow {
  id: string;
  lane: string;
  startSeconds: number;
  endSeconds: number;
  text: string;
}

export interface L0DraftResponse {
  rows: L0DraftRow[];
  summary: Record<string, unknown>;
  models: Record<string, unknown>;
}

export interface L0TimingToken {
  id: string;
  text: string;
  startSeconds: number;
  endSeconds: number;
}

export interface L0TimingSegment {
  id: string;
  startSeconds: number;
  endSeconds: number;
  startSample: number;
  endSample: number;
  sampleRate: number;
}

/** One decoded e2e-tag unit: SKAZ-rendered surface text, chunk-relative CTC frames [startFrame, endFrame) and its
 * per-angle-class mean frame probabilities (float32, 4 decimals). Enough to re-render any span of units. */
export interface L0E2EUnit {
  text: string;
  startFrame: number;
  endFrame: number;
  angleProbs: number[];
}

/** One complete learned-row text decode of cached shared-encoder frames; no acoustic graph replay. */
export interface L0E2EChunk {
  startSample: number;
  endSample: number;
  /** Absolute 640-sample lattice origin; learned edges need not lie on this lattice. */
  frameOriginSample: number;
  frames: number;
  units: L0E2EUnit[];
}

/** Input decoding provenance; only native WAV preserves the exact source sample rate. */
export interface L0AudioInputProvenance {
  decoder: 'native-wav' | 'browser-decoded';
  /** Rate of decoded PCM before our explicit resamplePoly; browser codecs may already have resampled. */
  decodedSampleRate: number;
  exactNativeRate: boolean;
}

/** One unit of an LLM row: its verbatim surface in the row text and its CTC-aligned frames [startFrame, endFrame). */
export interface L0LlmUnit {
  text: string;
  startFrame: number;
  endFrame: number;
}

/** One learned row transcribed by the LLM text decoder, force-aligned on the row's cached CTC frames. */
export interface L0LlmChunk {
  startSample: number;
  endSample: number;
  /** Absolute 640-sample lattice origin of the alignment window. */
  frameOriginSample: number;
  frames: number;
  /** The row's stored text: the decoder output (pieces joined by one space) under llmRowText (the "Unnecessary ё" rule; a
   * runaway row holds the row's CTC text instead); units are re-derived from it by the literal parser. */
  text: string;
  units: L0LlmUnit[];
  /** 'ctc': Viterbi forced alignment of the row's CTC targets; 'uniform': no finite alignment existed, units split the
   * row's own frames evenly. */
  alignment: 'ctc' | 'uniform';
  /** Units aligned on a substitute target (characters outside the CTC alphabet removed, or one blank frame). */
  approximateUnits: number[];
  /** Decoder runs: rows over 20 s are split at low-energy points into pieces of at most 18 s. */
  pieces: Array<{ startSample: number; endSample: number; generatedTokens: number; stoppedBy: 'stop' | 'length' }>;
}

interface L0E2ERecordBase {
  releaseId: string;
  bundleIdentity: string;
  /** Executing guarded ORT backend identity, independent of unchanged model bytes. */
  runtimeBuildSha256?: string;
  applicationSourceSha256?: string;
  graphSha256: string;
  /** SHA-256 of the text decoder configuration: e2e/decoder.json (CTC: sidecar, word LM, search parameters) or
   * e2e/text-decoder.json (LLM: decoder graph, text assets, CTC-target encoder). */
  decodeConfigSha256: string;
  segmentationSha256: string;
  frontendSha256: string;
  inputAudio: L0AudioInputProvenance;
  frameStrideSamples: number;
}

/** Persisted e2e decode of a lane; rows and tokens are derived from it. */
export type L0E2ERecord = L0E2ERecordBase & ({
  /** Reject pre-shared-encoder records even when persisted outside the current bundle. */
  pipeline: 'shared-encoder-learned-rows-v1';
  /** Parallel to learned rows: one complete decode, or no chunk when the row owns no CTC frames. Empty text is retained. */
  segments: Array<{ chunks: L0E2EChunk[] }>;
} | {
  /** LLM row text (rendered exactly as stored), CTC forced alignment for unit timing. */
  pipeline: 'shared-encoder-learned-rows-llm-v1';
  segments: Array<{ chunks: L0LlmChunk[] }>;
});

export interface L0TimingTrack {
  lane: string;
  tokens: L0TimingToken[];
  segments: L0TimingSegment[];
  pcmSha256: string;
  sampleRate: number;
  /** Completed local e2e decode; survives content/offscreen worker restarts with this timing response. */
  e2e?: L0E2ERecord;
}

export interface L0TimingResponse {
  taskId: string;
  tracks: L0TimingTrack[];
  summary: Record<string, unknown>;
  models: Record<string, unknown>;
}
