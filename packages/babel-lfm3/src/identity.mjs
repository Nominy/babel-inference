import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ORT_LFM3_PACKAGE, ORT_LFM3_VERSION, ortLfm3RuntimeAssets, ortLfm3WebGpuEntryPath } from './assets.mjs';

const digest = bytes => createHash('sha256').update(bytes).digest('hex');

/** Inventory the exact ORT 1.30 prebuilt bytes and the package's build-resolution code.
 * Stable vendor labels match the former combined inventory. The application composes this with
 * ORT 1.29; neither package evaluates or depends on the other's runtime. */
export async function readOrtLfm3RuntimeSnapshot() {
  const entries = [];
  const record = async (label, file) => {
    if (file.endsWith('.wasm')) {
      const hash = createHash('sha256');
      for await (const chunk of createReadStream(file)) hash.update(chunk);
      entries.push([label, hash.digest('hex')]);
      return;
    }
    const bytes = await readFile(file);
    entries.push([label, digest(bytes)]);
    return bytes;
  };
  const metadata = JSON.parse(await record(`${ORT_LFM3_PACKAGE}/package.json`,
    path.resolve(path.dirname(ortLfm3WebGpuEntryPath), '../package.json')));
  if (metadata.name !== 'onnxruntime-web' || metadata.version !== ORT_LFM3_VERSION) {
    throw new Error(`Unexpected ${ORT_LFM3_PACKAGE} resolution: ${metadata.name}@${metadata.version}`);
  }
  await record(`${ORT_LFM3_PACKAGE}/dist/ort.webgpu.min.mjs`, ortLfm3WebGpuEntryPath);
  for (const { name, sourcePath } of ortLfm3RuntimeAssets) {
    await record(`${ORT_LFM3_PACKAGE}/dist/${name}`, sourcePath);
  }
  // The entry is recorded as installed (upstream bytes); ort-transforms.mjs is how bundles change it.
  for (const name of ['assets.mjs', 'identity.mjs', 'ort-transforms.mjs']) {
    await record(`babel-lfm3/src/${name}`, fileURLToPath(new URL(name, import.meta.url)));
  }
  entries.sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0);
  return { versions: { [ORT_LFM3_PACKAGE]: metadata.version }, files: entries };
}
