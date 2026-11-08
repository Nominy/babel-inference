import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { ortLfm3WebGpuEntryPath } from './assets.mjs';

// Build-time fix of the prebuilt ORT 1.30 bundle (dist/ort.webgpu.min.mjs), applied by esbuild while bundling; the
// installed bytes stay untouched and the identity inventory records them plus this module.
// wasm-core-impl.ts run(): with enableGraphCapture the IO binding is made on the first run only, but every run
// unregisters its external GPU buffers in `finally`, so a later run that executes kernels (uncaptured gpu_graph_id -1, the
// capture run of another graph id) binds released buffers ("Required member is undefined" in createBindGroup) or
// silently computes into the first run's buffers. The fix keeps the binding (a replay executes no kernels, so
// ORT-allocated outputs must stay bound) but re-binds inputs and pre-allocated outputs on every run:
//   `if (ioBindingState && !inputOutputBound)` -> `... && (!inputOutputBound || enableGraphCapture)` (c, h, l below);
//   the preferred-location bind of a non-pre-allocated output only while `!inputOutputBound`.
// Upstream: https://github.com/microsoft/onnxruntime/pull/33985 — drop this transform once a release contains it.

/** SHA-256 of the exact upstream onnxruntime-web 1.30.0 dist/ort.webgpu.min.mjs this transform was validated on. */
export const ORT_LFM3_WEBGPU_ENTRY_SHA256 = '3dffff71811bc13a3a3d9591c57ca5ee5735b8f5f3eaf789510b02bb040ae3a0';
const GRAPH_CAPTURE_REBIND = Object.freeze([
  { anchor: 'if(c&&!h){let{handle:g,', replacement: 'if(c&&(!h||l)){let{handle:g,' },
  { anchor: ':a._OrtBindOutput(g,p[j],0,et[j])!==0&&S(', replacement: ':h||a._OrtBindOutput(g,p[j],0,et[j])!==0&&S(' }
]);

/** The transformed entry source; throws when the upstream bytes or an anchor differ from the validated ones. */
export function transformOrtLfm3WebGpuEntry(source) {
  if (createHash('sha256').update(source).digest('hex') !== ORT_LFM3_WEBGPU_ENTRY_SHA256) {
    throw new Error('ORT 1.30 dist/ort.webgpu.min.mjs changed. Revalidate the graph-capture rebind transform (babel-lfm3/src/ort-transforms.mjs).');
  }
  return GRAPH_CAPTURE_REBIND.reduce((text, { anchor, replacement }) => {
    if (text.split(anchor).length !== 2) throw new Error(`ORT 1.30 transform anchor not found exactly once: ${anchor}`);
    return text.replace(anchor, replacement);
  }, source);
}

/** esbuild plugin: serves the transformed ORT 1.30 WebGPU entry. Bundles importing `@nominy/babel-lfm3/ort-webgpu`
 * MUST include it (with the onnxruntime-web-use-extern-wasm condition, which selects this entry). */
export function ortLfm3BuildPlugin() {
  const entry = path.resolve(ortLfm3WebGpuEntryPath);
  return { name: 'babel-lfm3-ort-transforms', setup(build) {
    build.onLoad({ filter: /[\\/]ort\.webgpu\.min\.mjs$/ }, async ({ path: filename }) => {
      if (path.resolve(filename) !== entry) return undefined;
      return { loader: 'js', contents: transformOrtLfm3WebGpuEntry(await readFile(filename, 'utf8')) };
    });
  } };
}
