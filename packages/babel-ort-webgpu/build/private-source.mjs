import path from 'node:path';
import { fileURLToPath } from 'node:url';

const wasmRoot = path.resolve(path.dirname(fileURLToPath(import.meta.resolve('onnxruntime-web'))), '../lib/wasm');
// Private build-time API for the direct Zip backend and kernel fixtures. Always bundle
// these sources through createOrtJsepBuildOptions so pinned transforms stay active.
export function resolveOrtSource(relative) {
  if (!/^(?:[a-zA-Z0-9_-]+\/)*[a-zA-Z0-9_-]+\.ts$/.test(relative)) {
    throw new Error(`Invalid ORT private source path: ${relative}`);
  }
  return path.join(wasmRoot, relative);
}
