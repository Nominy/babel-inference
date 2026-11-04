export const ORT_LFM3_PACKAGE: 'onnxruntime-web-lfm3';
export const ORT_LFM3_VERSION: '1.30.0';
export const ortLfm3RuntimeAssetNames: readonly ['ort-wasm-simd-threaded.asyncify.mjs', 'ort-wasm-simd-threaded.asyncify.wasm'];
/** Absolute package-owned path to the prebuilt external-WASM WebGPU bundle. */
export const ortLfm3WebGpuEntryPath: string;
/** Exact files to copy, unchanged, into the caller's ORT 1.30 WASM URL directory. */
export const ortLfm3RuntimeAssets: readonly {
  readonly name: typeof ortLfm3RuntimeAssetNames[number];
  readonly sourcePath: string;
}[];
