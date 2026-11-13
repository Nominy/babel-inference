import type { GraphPlacementDiagnostic } from '@nominy/babel-ort-webgpu/placement';
import type { E2E_ARCHITECTURE } from '@nominy/babel-inference-core/e2e-record';
import type { L0AudioInputProvenance, LocalModelVerification } from '@nominy/babel-inference-core/contracts';


export interface LocalTranscriptResult {
  text: string;
  durationSeconds: number;
  readonly execution?: LocalExecutionDiagnostic;
  tokens: Array<{ text: string; startSeconds: number; endSeconds: number }>;
}
export interface LocalAdapterDiagnostic {
  readonly vendor: string;
  readonly architecture: string;
  readonly device: string;
  readonly description: string;
  readonly isFallbackAdapter: false;
  readonly shaderF16: true;
  readonly maxBufferSize: number;
  readonly maxStorageBufferBindingSize: number;
}
export interface LocalGraphPlacementDiagnostic extends GraphPlacementDiagnostic { readonly executedRuns: number }
export interface LocalExecutionDiagnostic {
  readonly provider: 'webgpu';
  readonly verification: LocalModelVerification | null;
  readonly audioInputs: readonly (L0AudioInputProvenance & { lane: string })[];
  readonly shaderF16: true;
  /** Every graph call is audited before any outputs may enter the shared cache or decoder. */
  readonly observedNeuralCpuFallback: false;
  readonly model: {
    readonly architecture: typeof E2E_ARCHITECTURE;
    readonly releaseId: string;
    readonly checkpointSha256: string;
    readonly graphSha256: string;
    readonly sidecarSha256: string;
    readonly frontendSha256: string;
    readonly segmentationSha256: string;
  };
  readonly bundleIdentity: string;
  readonly runtimeBuildSha256?: string;
  readonly applicationSourceSha256?: string;
  readonly adapter: LocalAdapterDiagnostic;
  readonly placementAudit: {
    readonly auditScope: 'every-run';
    readonly subsequentRuns: 'profiled';
    readonly method: 'source-nodes-and-webgpu-dispatch-profile';
    readonly graphOptimizations: 'disabled';
    readonly hostMetadataAllowed: true;
    readonly cpuAttemptsPrevented: false;
    readonly graphs: readonly LocalGraphPlacementDiagnostic[];
  };
  readonly stageTimingsMs: Readonly<Record<string, number>>;
  /** LLM text runs of this pipeline (ORT 1.30 native WebGPU; its kernels are outside the JSEP placement audit). */
  readonly textDecoder?: TextDecoderExecution;
}
/** Greedy LFM3 decoding of one pipeline: every run ended on a stop id or at its length cap. */
export interface TextDecoderExecution {
  readonly provider: 'webgpu';
  readonly runtime: 'onnxruntime-web-1.30';
  readonly declarationSha256: string;
  readonly graph: string;
  readonly precision: string;
  readonly requiredBufferBytes: number;
  readonly runs: number;
  readonly stopped: number;
  readonly lengthLimited: number;
  readonly generatedTokens: number;
  readonly prefillMs: number;
  readonly decodeMs: number;
  /** Decoder runs after prefill (speculative runs verify several draft tokens each). */
  readonly decodeRuns: number;
  /** Speculative decoding: draft tokens verified and accepted (0 without speculation). */
  readonly draftedTokens: number;
  readonly acceptedTokens: number;
  /** Whether decode runs replayed ORT graph captures (false: the adapter refused capture; same graph, uncaptured). */
  readonly graphCapture: boolean;
  /** Rows whose runaway LLM text (a repetition loop) was replaced by the row's CTC text. */
  readonly ctcFallbackRows: number;
  /** Decoder runs whose prompt carried the row's CTC text (bundles declaring `ctcHint`; 0 otherwise). */
  readonly ctcHintRuns: number;
  /** Generated tokens per second of decoding. */
  readonly decodeTokensPerSecond: number | null;
}