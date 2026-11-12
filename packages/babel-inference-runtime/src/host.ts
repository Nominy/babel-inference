import type { LocalInferenceProgress, LocalModelVerification, MultiPeerMode } from '@nominy/babel-inference-core/contracts';

export type InferenceTextDecoder = 'bundle' | 'ctc' | 'llm';
export interface InferenceAudioTrack { readonly originalBlob?: Blob }
export interface PreparedInferenceTrack { readonly lane: string; readonly audio: InferenceAudioTrack }
/** Prepared lazily after pipeline admission; retained encoder state can make audio preparation unnecessary. */
export type InferenceTrackSource = () => readonly PreparedInferenceTrack[];
/** `multiPeer` admits three or more lanes with that peer rule (contracts MultiPeerMode); it changes nothing for one or
 * two lanes. */
export interface InferenceLaneOptions { readonly multiPeer?: MultiPeerMode }
export type InferenceQueueStatus =
  | { requestId: string; status: 'preparing' }
  | { requestId: string; status: 'queued'; position: number; queuedCount: number }
  | { requestId: string; status: 'running'; position: 0; queuedCount: number }
  | { requestId: string; status: 'completed'; position: 0; queuedCount: number };
export interface InferenceCallbacks {
  onQueueStatus?: (status: InferenceQueueStatus) => void;
  onInferenceProgress?: (progress: LocalInferenceProgress) => void;
}
export interface InferenceModelRelease {
  readonly id: string;
  readonly e2e: { readonly checkpointSha256: string; readonly graphSha256: string; readonly sidecarSha256: string };
  readonly graphs: Readonly<Record<string, string>>;
  readonly resources: Readonly<Record<string, string>>;
}
export interface InferenceBundleDescriptor {
  readonly identity: string;
  readonly files: readonly { readonly path: string }[];
  readonly verification: LocalModelVerification | null;
}
export interface InferenceRuntimeDependencies {
  readonly release: InferenceModelRelease;
  readonly modelFiles: {
    getDescriptor(): Promise<InferenceBundleDescriptor | null>;
    getFile(path: string): Promise<Response | null | undefined>;
  };
  readonly getRuntimeBuildSha256: () => string | undefined;
  readonly getApplicationSourceSha256: () => string | undefined;
  readonly getOrtWasmPaths: () => string;
  readonly getLfm3WasmPaths: () => string;
  readonly createAsrFrontendWorker: () => Worker;
}
