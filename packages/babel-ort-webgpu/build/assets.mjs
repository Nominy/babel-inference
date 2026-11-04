import { fileURLToPath } from 'node:url';

export const ORT_VERSION = '1.29.0';
export const ortRuntimeAssetNames = Object.freeze(['ort-wasm-simd-threaded.jsep.mjs', 'ort-wasm-simd-threaded.jsep.wasm']);
export function resolveOrtRuntimeAsset(name) {
  if (!ortRuntimeAssetNames.includes(name)) throw new Error(`Unknown ORT 1.29 runtime asset: ${name}`);
  return fileURLToPath(import.meta.resolve(`onnxruntime-web/${name}`));
}
export const ortRuntimeAssets = Object.freeze(ortRuntimeAssetNames.map(name => Object.freeze({ name, sourcePath: resolveOrtRuntimeAsset(name) })));
