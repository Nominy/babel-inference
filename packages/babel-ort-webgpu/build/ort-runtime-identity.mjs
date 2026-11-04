import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { readFile, readdir } from 'node:fs/promises';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { kernelSourceHashes } from './ort-kernel-transforms.mjs';
import { ORT_VERSION, ortRuntimeAssetNames, resolveOrtRuntimeAsset } from './assets.mjs';

export const ortBuildDefines = Object.freeze({
  'BUILD_DEFS.DISABLE_WEBGL': 'true',
  'BUILD_DEFS.DISABLE_JSEP': 'false',
  'BUILD_DEFS.DISABLE_WEBGPU': 'true',
  'BUILD_DEFS.DISABLE_WEBNN': 'true',
  'BUILD_DEFS.DISABLE_WASM': 'false',
  'BUILD_DEFS.DISABLE_WASM_PROXY': 'true',
  'BUILD_DEFS.ENABLE_JSPI': 'false',
  'BUILD_DEFS.ENABLE_BUNDLE_WASM_JS': 'false',
  'BUILD_DEFS.IS_ESM': 'false',
  'BUILD_DEFS.ESM_IMPORT_META_URL': 'undefined',
  'BUILD_DEFS.BUNDLE_FILENAME': '""'
});

const digest = bytes => createHash('sha256').update(bytes).digest('hex');
const scriptRoot = fileURLToPath(new URL('./', import.meta.url));
export const ortPackageRoot = path.resolve(path.dirname(fileURLToPath(import.meta.resolve('onnxruntime-web'))), '..');
const requireFromOrt = createRequire(path.join(ortPackageRoot, 'package.json'));
// Resolve from ORT itself: the application's separate common package can be another version.
const commonRoot = path.resolve(path.dirname(requireFromOrt.resolve('onnxruntime-common')), '../..');

async function sourceFiles(directory) {
  const files = [];
  for (const entry of await readdir(directory, { withFileTypes: true })) {
    const file = path.join(directory, entry.name);
    if (entry.isDirectory()) files.push(...await sourceFiles(file));
    else if (/\.(?:ts|js|mjs|json)$/.test(entry.name)) files.push(file);
  }
  return files;
}

/** Backend-only identity, independent of app entries, proof code, receipts and candidate config. */
export async function readOrtRuntimeSnapshot({ baseline = false, profile = false } = {}) {
  const entries = [];
  const pinnedSources = new Map();
  const jsepRoot = path.join(ortPackageRoot, 'lib/wasm/jsep');
  const pinned = new Set(Object.keys(kernelSourceHashes).map(name => path.resolve(jsepRoot, name)));
  const record = async (label, file) => {
    if (file.endsWith('.wasm')) {
      const hash = createHash('sha256');
      for await (const chunk of createReadStream(file)) hash.update(chunk);
      entries.push([label, hash.digest('hex')]);
      return;
    }
    const bytes = await readFile(file);
    entries.push([label, digest(bytes)]);
    if (pinned.has(file)) pinnedSources.set(file, bytes.toString('utf8'));
    return bytes;
  };
  const versions = {};
  for (const [name, root, directories] of [
    ['onnxruntime-web', ortPackageRoot, ['lib']],
    ['onnxruntime-common', commonRoot, ['lib', 'dist/esm']]
  ]) {
    const metadata = JSON.parse(await record(`${name}/package.json`, path.join(root, 'package.json')));
    if (metadata.name !== name || metadata.version !== ORT_VERSION) throw new Error(`Unexpected ORT package resolution: ${name}@${metadata.version}`);
    versions[name] = metadata.version;
    for (const directory of directories) {
      for (const file of await sourceFiles(path.join(root, directory))) {
        await record(`${name}/${path.relative(root, file).replaceAll('\\', '/')}`, file);
      }
    }
  }
  for (const name of ortRuntimeAssetNames) {
    await record(`onnxruntime-web/dist/${name}`, resolveOrtRuntimeAsset(name));
  }
  for (const name of ['ort-runtime-identity.mjs', 'ort-jsep-options.mjs', 'ort-kernel-transforms.mjs', 'assets.mjs', 'private-source.mjs']) {
    await record(`babel-ort-webgpu/build/${name}`, path.join(scriptRoot, name));
  }
  for (const name of ['webgpu-binary-address.ts', 'webgpu-fp32-accumulation.ts', 'kernels.ts', 'runtime.ts', 'local-gpu-placement.ts', 'local-gpu-run-queue.ts', 'profiling.ts']) {
    await record(`babel-ort-webgpu/src/${name}`, path.resolve(scriptRoot, '../src', name));
  }
  await record('babel-ort-webgpu/package.json', path.resolve(scriptRoot, '../package.json'));
  entries.sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0);
  const manifest = { schema: 'babel-ort-runtime-build-v1', versions, defines: ortBuildDefines,
    transforms: { baseline: Boolean(baseline) }, files: entries };
  const identity = Object.freeze({ ...manifest, sha256: digest(JSON.stringify(manifest)) });
  // Profiling observes the primary shader but does not change its computation. Keep its
  // execution mode separately attestable instead of equating instrumented bundle bytes.
  const instrumentation = Object.freeze({ profile: Boolean(profile),
    sha256: digest(JSON.stringify({ schema: 'babel-ort-instrumentation-v1', runtimeBuildSha256: identity.sha256, profile: Boolean(profile) })) });
  return { identity, instrumentation, pinnedSources };
}
