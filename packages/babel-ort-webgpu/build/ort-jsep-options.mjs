import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createHash } from 'node:crypto';
import { assertKernelSource, kernelSourceHashes, transformBinarySource, transformProgramManagerSource, transformBackendProfileSource, transformBackendUploadSource, transformMatMulNBitsSource, transformLayerNormSource } from './ort-kernel-transforms.mjs';
import { ortBuildDefines, readOrtRuntimeSnapshot } from './ort-runtime-identity.mjs';
import { resolveOrtSource } from './private-source.mjs';

// ORT 1.29's default WebGPU bundle uses the native EP, which does not emit
// the public JS dispatch profiler used by the neural-placement acceptance gate.
// Build the shipped JSEP source against its matching shipped .jsep WASM instead.
const ortDist = path.dirname(fileURLToPath(import.meta.resolve('onnxruntime-web')));
const initialRuntimeSnapshot = await readOrtRuntimeSnapshot();
export const ortRuntimeBuildIdentity = initialRuntimeSnapshot.identity;
// Profiling hooks are compiled only into the private external harness.
export function createOrtJsepBuildOptions({ profile = false, baseline = false } = {}) {
  const root = path.resolve(ortDist, '../lib/wasm/jsep');
  const { sha256: _initialSha256, ...manifest } = initialRuntimeSnapshot.identity;
  manifest.transforms = { baseline: Boolean(baseline) };
  const runtimeBuildSha256 = createHash('sha256').update(JSON.stringify(manifest)).digest('hex');
  let wave;
  const sources = new Map();
  function readPinned(filename) {
    if (!sources.has(filename)) sources.set(filename, wave.then(({ pinnedSources }) => {
      const source = pinnedSources.get(filename);
      if (source === undefined) throw new Error(`ORT identity inventory is missing pinned source: ${filename}`);
      assertKernelSource(path.relative(root, filename).replaceAll('\\', '/'), source);
      return source;
    }));
    return sources.get(filename);
  }
  async function loadPinned(filename) {
    const source = await readPinned(filename);
    const relative = path.relative(root, filename).replaceAll('\\', '/');
    if (relative === 'webgpu/program-manager.ts') {
      await Promise.all(Object.keys(kernelSourceHashes).map(name => readPinned(path.resolve(root, name))));
      return { loader: 'ts', contents: transformProgramManagerSource(source, { profile }) };
    }
    if (relative === 'webgpu/ops/binary-op.ts') return { loader: 'ts', contents: transformBinarySource(source, { profile, baseline }) };
    if (relative === 'webgpu/ops/matmulnbits.ts') return { loader: 'ts', contents: transformMatMulNBitsSource(source) };
    if (relative === 'webgpu/ops/layer-norm.ts') return { loader: 'ts', contents: transformLayerNormSource(source) };
    const ordered = transformBackendUploadSource(source);
    return { loader: 'ts', contents: profile ? transformBackendProfileSource(ordered) : ordered };
  }
  // Concurrent entrypoints share verified reads/transforms. A later build or watch rebuild
  // starts a new generation, so edits to pinned inputs cannot hide behind a process-wide memo.
  const pinned = new Map();
  let activeBuilds = 0;
  return {
  plugins: [{ name: 'babel-webgpu-pinned-kernels', setup(build) {
    build.onResolve({ filter: /^@nominy\/babel-ort-webgpu\/private-source\// }, ({ path: specifier }) => ({
      path: resolveOrtSource(specifier.slice('@nominy/babel-ort-webgpu/private-source/'.length))
    }));
    build.onStart(async () => {
      if (activeBuilds++ === 0) {
        sources.clear(); pinned.clear();
        wave = readOrtRuntimeSnapshot({ baseline, profile });
      }
      const snapshot = await wave;
      if (snapshot.identity.sha256 !== runtimeBuildSha256) {
        throw new Error('ORT backend identity changed after build initialization. Restart the build/watch process before compiling this runtime.');
      }
    });
    build.onEnd(() => { activeBuilds--; });
    build.onLoad({ filter: /[\\/]onnxruntime-web[\\/]lib[\\/]wasm[\\/]jsep[\\/](?:webgpu[\\/]program-manager|webgpu[\\/]ops[\\/](?:binary-op|matmulnbits|layer-norm)|backend-webgpu)\.ts$/ }, ({ path: filename }) => {
      if (!pinned.has(filename)) pinned.set(filename, loadPinned(filename));
      return pinned.get(filename);
    });
  } }],
  alias: { 'onnxruntime-web/webgpu': path.resolve(ortDist, '../lib/index.ts') },
  // These guarded Node-only branches are never entered by extension pages.
  external: ['node:os', 'node:fs'],
  define: {
    ...ortBuildDefines,
    __BABEL_ORT_RUNTIME_BUILD_SHA256__: JSON.stringify(runtimeBuildSha256)
  }
  };
}
export const ortJsepBuildOptions = createOrtJsepBuildOptions();
