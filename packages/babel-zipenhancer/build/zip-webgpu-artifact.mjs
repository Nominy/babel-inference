import { createHash } from 'node:crypto';
import { readFile, readdir, stat, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { kernelSourceHashes } from '@nominy/babel-ort-webgpu/transforms';

const digest = (bytes) => createHash('sha256').update(bytes).digest('hex');
const root = fileURLToPath(new URL('../', import.meta.url));
const uncachedBuildInputs = { sha256: async filename => digest(await readFile(filename)) };
export const zipWebGpuDescriptorPath = path.join(root, 'src/audio-enhancement-webgpu-model.json');
export function resolveZipWebGpuAsset(name) {
  if (!zipWebGpuAssets.includes(name)) throw new Error(`Unknown ZipEnhancer asset: ${name}`);
  return path.join(root, 'models', name);
}
const checkpoint = '3f68797b3936d2abf27e607431bc3b45867849c87ef073b2f770f9b8e42b6c8c';
const graph = '36118dc88e6d8f3ade68f2f5920b600f99df2fcb78664a7871c585177fcf0d1b';
const vocalGuardGraph = '92ea507a51f58f0ab237985de3e58e7773a9cf5aae330b3e769b0589b6ef3d44';
export const zipWebGpuAssets = ['zipenhancer-webgpu.plan.json', 'zipenhancer-webgpu.weights.bin',
  'vocal-guard.onnx', 'vocal-guard-frontend.json', 'zipenhancer.LICENSE', 'zipenhancer.NOTICE'];

const tensorTypes = new Set([1, 6, 7, 9]);
export function assertZipWebGpuFloat32Plan(plan) {
  if (plan.precision !== 'float32' || !Array.isArray(plan.tensors) || !plan.tensors.length ||
      plan.tensors.some(tensor => !tensorTypes.has(tensor.dataType)) ||
      !Array.isArray(plan.nodes) || !plan.nodes.length) {
    throw new Error('Browser ZipEnhancer requires a full-FP32 graph');
  }
  const check = node => {
    const attributes = node.attributes ?? {};
    if ((node.op === 'Cast' && !tensorTypes.has(node.to ?? attributes.to)) ||
        (attributes.outputType !== undefined && attributes.outputType !== 1)) {
      throw new Error('Browser ZipEnhancer requires full-FP32 operators, including fused steps');
    }
    for (const [key, value] of Object.entries(node)) {
      if (['dataType', 'outputType', 'to'].includes(key) && !tensorTypes.has(value)) {
        throw new Error('Browser ZipEnhancer requires full-FP32 types, including fused steps');
      }
      if (Array.isArray(value)) {
        for (const item of value) if (item && typeof item === 'object') check(item);
      } else if (value && typeof value === 'object') check(value);
    }
  };
  for (const node of plan.nodes) check(node);
}

// `inputs` may reuse the digest of an unchanged weights file (development); it is still checked.
export async function prepareZipWebGpuArtifact(inputs = uncachedBuildInputs) {
  const planBytes = await readFile(path.join(root, 'models', zipWebGpuAssets[0]));
  const plan = JSON.parse(planBytes);
  if (plan.schema !== 'babel-zip-webgpu-v1' || plan.checkpointSha256 !== checkpoint || plan.sourceGraphSha256 !== graph ||
      plan.kernelAbi !== 'zip-relative-attention-v1+swoosh-v1' || plan.weights?.file !== zipWebGpuAssets[1] ||
      plan.precision !== 'float32') throw new Error('The browser ZipEnhancer plan is not bound to the verified model/ABI');
  assertZipWebGpuFloat32Plan(plan);
  const weightsPath = path.join(root, 'models', zipWebGpuAssets[1]);
  if ((await stat(weightsPath)).size !== plan.weights.byteLength || await inputs.sha256(weightsPath) !== plan.weights.sha256) throw new Error('Browser ZipEnhancer weight digest/length mismatch');
  const vocalGuardPath = path.join(root, 'models', 'vocal-guard.onnx');
  const vocalGuardFrontendPath = path.join(root, 'models', 'vocal-guard-frontend.json');
  const vocalGuardSha256 = await inputs.sha256(vocalGuardPath);
  if (vocalGuardSha256 !== vocalGuardGraph) throw new Error('Browser ZipEnhancer VocalGuard digest mismatch');
  const vocalGuardFrontendSha256 = await inputs.sha256(vocalGuardFrontendPath);
  const core = path.join(root, 'src');
  const runtimeFiles = (await readdir(core)).filter(name => /^zipenhancer-webgpu.*\.(?:ts|mjs)$/.test(name)).map(name => `src/${name}`);
  if (!runtimeFiles.includes('src/zipenhancer-webgpu.ts') || !runtimeFiles.includes('src/zipenhancer-webgpu-attention.ts')) throw new Error('Browser ZipEnhancer runtime sources are incomplete');
  // Generated descriptors are outputs, never inputs to their own implementation identity.
  const sourceFiles = [...runtimeFiles, 'package.json', 'src/pipeline.ts', 'src/validation.ts',
    'tools/export-zipenhancer-webgpu.py', 'build/zip-webgpu-artifact.mjs'];
  const corePackage = '@nominy/babel-inference-core';
  const coreRoot = fileURLToPath(new URL('../', import.meta.resolve(`${corePackage}/enhancement-dsp`)));
  const coreFiles = ['src/audio-dsp.ts', 'src/enhancement-dsp.ts', 'src/enhancement-worker.ts', 'src/enhancement-worker-client.ts',
    'src/enhancement-worker-protocol.ts', 'src/errors.ts'];
  const ortPackage = '@nominy/babel-ort-webgpu';
  const ortRoot = fileURLToPath(new URL('../', import.meta.resolve(`${ortPackage}/runtime`)));
  const ortFiles = ['package.json', 'build/ort-jsep-options.mjs', 'build/ort-kernel-transforms.mjs',
    'build/ort-runtime-identity.mjs', 'build/private-source.mjs', 'build/assets.mjs',
    'src/webgpu-binary-address.ts', 'src/webgpu-fp32-accumulation.ts', 'src/local-gpu-placement.ts',
    'src/local-gpu-run-queue.ts', 'src/runtime.ts', 'src/kernels.ts', 'src/profiling.ts'];
  const sources = [...sourceFiles.map(name => [`@nominy/babel-zipenhancer/${name}`, path.join(root, name)]),
    ...coreFiles.map(name => [`${corePackage}/${name}`, path.join(coreRoot, name)]),
    ...ortFiles.map(name => [`${ortPackage}/${name}`, path.join(ortRoot, name)])].sort(([left], [right]) => left < right ? -1 : left > right ? 1 : 0);
  const implementation = Object.fromEntries(await Promise.all(sources.map(async ([name, filename]) => [name, digest(await readFile(filename))])));
  const planSha256 = digest(planBytes);
  const vocalGuard = {
    modelPath: 'models/vocal-guard.onnx', frontendPath: 'models/vocal-guard-frontend.json',
    modelSha256: vocalGuardSha256, frontendSha256: vocalGuardFrontendSha256,
    floorDb: -75, collapseDb: -42, guardThresh: 0.62, rescueFloor: 0.22, padFrames: 4, smoothFrames: 17,
  };
  const identity = { schema: 'babel-zip-webgpu-artifact-v1', planSha256, weightsSha256: plan.weights.sha256,
    vocalGuard, kernelAbi: plan.kernelAbi, precision: plan.precision, implementation, vendorSources: kernelSourceHashes };
  const metadata = {
    id: 'zipenhancer-v3-vocal-2026-12-10-r1', sha256: digest(JSON.stringify(identity)),
    checkpointSha256: checkpoint, sourceGraphSha256: graph, planSha256,
    weightsSha256: plan.weights.sha256, weightsByteLength: plan.weights.byteLength,
    planPath: `models/${zipWebGpuAssets[0]}`, weightsPath: `models/${zipWebGpuAssets[1]}`,
    precision: plan.precision, kernelAbi: plan.kernelAbi, sampleRate: 16000,
    fftSize: 400, hopSize: 100, winSize: 400, compressFactor: 0.3,
    chunkSeconds: 4, strideSeconds: 3, inputFrames: 641, vocalGuard, implementation,
  };
  const destination = zipWebGpuDescriptorPath;
  const text = `${JSON.stringify(metadata, null, 2)}\n`;
  let previous;
  try { previous = await readFile(destination, 'utf8'); } catch (error) { if (error.code !== 'ENOENT') throw error; }
  if (previous !== text) await writeFile(destination, text);
  return metadata;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  console.log(JSON.stringify(await prepareZipWebGpuArtifact(), null, 2));
}
