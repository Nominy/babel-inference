export interface OrtLfm3RuntimeSnapshot {
  readonly versions: { readonly 'onnxruntime-web-lfm3': '1.30.0' };
  /** Sorted [package-relative label, SHA-256 of exact installed bytes] entries. */
  readonly files: readonly (readonly [label: string, sha256: string])[];
}

/** Node-only inventory of the pinned 1.30 manifest, WebGPU bundle and asyncify loader/WASM pair.
 * The application owns composition with ORT 1.29 and final release identity hashing. */
export function readOrtLfm3RuntimeSnapshot(): Promise<OrtLfm3RuntimeSnapshot>;
