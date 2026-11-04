import path from 'node:path';
import { fileURLToPath } from 'node:url';

export const ORT_LFM3_PACKAGE = 'onnxruntime-web-lfm3';
export const ORT_LFM3_VERSION = '1.30.0';
export const ortLfm3RuntimeAssetNames = Object.freeze(['ort-wasm-simd-threaded.asyncify.mjs', 'ort-wasm-simd-threaded.asyncify.wasm']);
const ortLfm3PackageRoot = path.resolve(path.dirname(fileURLToPath(import.meta.resolve(`${ORT_LFM3_PACKAGE}/webgpu`))), '..');

/** Prebuilt native-WebGPU bundle selected by the onnxruntime-web-use-extern-wasm build condition. */
export const ortLfm3WebGpuEntryPath = path.join(ortLfm3PackageRoot, 'dist', 'ort.webgpu.min.mjs');

/** Node build metadata only: copy each sourcePath unchanged under name into the caller's WASM URL directory.
 * Resolution is relative to this package, not to the application's ORT dependencies or node_modules layout. */
export const ortLfm3RuntimeAssets = Object.freeze(ortLfm3RuntimeAssetNames.map(name => Object.freeze({
  name, sourcePath: fileURLToPath(import.meta.resolve(`${ORT_LFM3_PACKAGE}/${name}`))
})));
