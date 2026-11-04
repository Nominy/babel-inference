/// <reference types="@webgpu/types" />
import { WebGpuBackend, registerOperator } from '../src/zipenhancer-webgpu-backend.mjs';
import { zipNormalization } from '../src/zipenhancer-webgpu-normalization';
import type { ComputeContextLike, TensorViewLike } from '../src/zipenhancer-webgpu-types';

const assert: (condition: unknown, message: string) => asserts condition = (condition, message) => {
  if (!condition) throw new Error(message);
};
const count = (dims: readonly number[]): number => dims.reduce((a, b) => a * b, 1);
class GpuView implements TensorViewLike {
  readonly dataType = 1;
  constructor(readonly data: number, readonly dims: readonly number[]) {}
  getFloat32Array(): Float32Array { throw new Error('Unexpected host activation read'); }
  getBigInt64Array(): BigInt64Array { throw new Error('Unexpected host activation read'); }
  getInt32Array(): Int32Array { throw new Error('Unexpected host activation read'); }
  getUint16Array(): Uint16Array { throw new Error('Unexpected host activation read'); }
  reshape(dims: readonly number[]): TensorViewLike {
    assert(count(dims) === count(this.dims), 'Invalid smoke reshape');
    return new GpuView(this.data, dims);
  }
}
interface SmokeCase {
  name: string;
  dims: readonly [number, number, number, number];
  kind: 'varied' | 'constant' | 'quiet' | 'offset';
  channelScale: boolean;
  channelBias: boolean;
  epsilon: number;
  slopeRank?: 0 | 3 | 4;
}
const cases: readonly SmokeCase[] = [
  { name: 'single-element', dims: [1, 1, 1, 1], kind: 'varied', channelScale: false, channelBias: false, epsilon: 1e-5 },
  { name: 'tiny-channel-broadcast', dims: [2, 3, 1, 3], kind: 'varied', channelScale: true, channelBias: true, epsilon: 1e-5 },
  { name: 'below-workgroup', dims: [1, 5, 3, 85], kind: 'varied', channelScale: true, channelBias: false, epsilon: 1e-3 },
  { name: 'exact-workgroup', dims: [2, 2, 16, 16], kind: 'varied', channelScale: false, channelBias: true, epsilon: 1e-5 },
  { name: 'one-past-workgroup', dims: [1, 3, 1, 257], kind: 'varied', channelScale: true, channelBias: true, epsilon: 1e-5 },
  { name: 'multi-tile-tail', dims: [2, 5, 3, 171], kind: 'varied', channelScale: true, channelBias: true, epsilon: 0 },
  { name: 'constant-channels', dims: [2, 4, 7, 73], kind: 'constant', channelScale: true, channelBias: true, epsilon: 1e-5 },
  { name: 'quiet-small-epsilon', dims: [2, 3, 7, 79], kind: 'quiet', channelScale: false, channelBias: true, epsilon: 1e-12 },
  { name: 'quiet-large-epsilon', dims: [1, 5, 1, 259], kind: 'quiet', channelScale: true, channelBias: false, epsilon: 0.25 },
  { name: 'offset-anchor', dims: [2, 3, 5, 109], kind: 'offset', channelScale: true, channelBias: true, epsilon: 1e-4 },
  { name: 'model-spatial', dims: [1, 2, 136, 257], kind: 'varied', channelScale: true, channelBias: true, epsilon: 1e-5 },
];
const workloads: readonly SmokeCase[] = cases.flatMap(test => [
  test, ...([0, 3, 4] as const).map(slopeRank => ({ ...test, name: `${test.name}-prelu-${slopeRank}`, slopeRank })),
]);

// Independent source-graph reference: materialize each FP32 stage and reduce
// sequentially, deliberately not reusing the GPU's 256-lane reduction tree.
function reference(input: Float32Array, dims: SmokeCase['dims'], epsilon: number,
  scale: Float32Array, bias: Float32Array, slope?: Float32Array): Float32Array {
  const f = Math.fround;
  const spatial = dims[2] * dims[3];
  const shifted = new Float32Array(spatial);
  const centered = new Float32Array(spatial);
  const squared = new Float32Array(spatial);
  const output = new Float32Array(input.length);
  for (let group = 0; group < dims[0] * dims[1]; group++) {
    const base = group * spatial;
    const anchor = input[base];
    for (let i = 0; i < spatial; i++) shifted[i] = f(input[base + i] - anchor);
    let sum = 0;
    for (let i = 0; i < spatial; i++) sum = f(sum + shifted[i]);
    const mean = f(sum / f(spatial));
    for (let i = 0; i < spatial; i++) centered[i] = f(shifted[i] - mean);
    for (let i = 0; i < spatial; i++) squared[i] = f(centered[i] * centered[i]);
    sum = 0;
    for (let i = 0; i < spatial; i++) sum = f(sum + squared[i]);
    const variance = f(sum / f(spatial));
    const stabilized = f(variance + epsilon);
    const denominator = f(Math.sqrt(stabilized));
    const channel = group % dims[1];
    for (let i = 0; i < spatial; i++) {
      const normalized = f(centered[i] / denominator);
      const scaled = f(normalized * scale[scale.length === 1 ? 0 : channel]);
      const affine = f(scaled + bias[bias.length === 1 ? 0 : channel]);
      output[base + i] = slope && !(affine > 0) ? f(affine * slope[slope.length === 1 ? 0 : channel]) : affine;
    }
  }
  return output;
}

export interface NormalizationSmokeProgress {
  phase: 'case-start' | 'case-completed';
  completed: number;
  total: number;
  name: string;
  inPlace: boolean;
  dims: readonly number[];
  maxAbsoluteError?: number;
  programs?: number;
}

// Browser entry: bundle with createOrtJsepBuildOptions(), globalName
// InferenceGpuSmoke, and invoke under the parent's observable bounded runner.
export async function runZipNormalizationSmoke(
  onProgress: (event: NormalizationSmokeProgress) => void = () => {},
): Promise<{ completed: number; total: number; programs: number; profileEvents: number; maxAbsoluteError: number }> {
  const adapter = await navigator.gpu?.requestAdapter();
  assert(adapter, 'WebGPU adapter unavailable');
  const backend = new WebGpuBackend();
  const allocations = new Set<number>();
  const sessionId = 919731;
  const kernelId = 919732;
  let sessionCreated = false;
  let kernelCreated = false;
  let scopeCount = 0;
  let completed = 0;
  let programs = 0;
  let profileEvents = 0;
  let maxAbsoluteError = 0;
  let failure: Error | undefined;
  let closing = false;
  const total = workloads.length * 2;
  const allocate = (dims: readonly number[], values?: Float32Array): GpuView => {
    const data = backend.alloc(count(dims) * 4);
    allocations.add(data);
    if (values) backend.upload(data, new Uint8Array(values.buffer, values.byteOffset, values.byteLength));
    return new GpuView(data, dims);
  };
  try {
    backend.maxDispatchNumber = 128;
    await backend.initialize({ wasm: {}, webgpu: { profiling: { mode: 'default', ondata: event => {
      assert(event.kernelId === kernelId, 'Unexpected profiling kernel');
      assert(event.programName.startsWith('ZipNormalization'), 'Unexpected profiling program');
      assert(Number.isFinite(event.startTime) && event.endTime >= event.startTime, 'Invalid real GPU timestamp');
      profileEvents++;
    } } }, logLevel: 'error', debug: true }, adapter);
    backend.onFailure = error => { failure ??= error; };
    backend.device.addEventListener('uncapturederror', event => { failure ??= new Error(event.error.message); });
    void backend.device.lost.then(info => {
      if (!closing) failure ??= new Error(`GPU device lost: ${info.reason}: ${info.message}`);
    });
    assert(backend.device.limits.maxComputeInvocationsPerWorkgroup >= 256 &&
      backend.device.limits.maxComputeWorkgroupSizeX >= 256 &&
      backend.device.limits.maxComputeWorkgroupStorageSize >= 1024 &&
      backend.device.limits.maxStorageBuffersPerShaderStage >= 8, 'Insufficient normalization GPU limits');
    for (const filter of ['out-of-memory', 'internal', 'validation'] as const) {
      backend.device.pushErrorScope(filter);
      scopeCount++;
    }
    backend.onCreateSession();
    sessionCreated = true;
    backend.onRunStart(sessionId);
    registerOperator('ZipNormalization', zipNormalization);
    backend.createKernel('ZipNormalization', kernelId, {}, 'normalization-real-gpu-smoke');
    kernelCreated = true;
    for (const test of workloads) {
      const [batch, channels, height, width] = test.dims;
      const spatial = height * width;
      const input = new Float32Array(batch * channels * spatial);
      for (let group = 0; group < batch * channels; group++) {
        for (let offset = 0; offset < spatial; offset++) {
          const wave = Math.sin(offset * 0.173 + group * 0.37) * 0.7 + Math.cos(offset * 0.071) * 0.31;
          input[group * spatial + offset] = test.kind === 'constant' ? group * 0.25 - 0.5 :
            test.kind === 'quiet' ? wave * 1e-6 : test.kind === 'offset' ? 16384 + group * 2 + wave :
              wave + group * 0.07;
        }
      }
      const scale = Float32Array.from({ length: test.channelScale ? channels : 1 }, (_, i) =>
        test.channelScale && i % 3 === 2 ? 0 : (i % 2 === 0 ? 1.25 : -0.75));
      const bias = Float32Array.from({ length: test.channelBias ? channels : 1 }, (_, i) => (i - 1) * 0.125);
      const epsilon = new Float32Array([test.epsilon]);
      const slope = test.slopeRank === undefined ? undefined
        : Float32Array.from({ length: test.slopeRank === 0 ? 1 : channels }, (_, i) => [0.25, -0.5, 0][i % 3]);
      const expected = reference(input, test.dims, epsilon[0], scale, bias, slope);
      let outOfPlace: Float32Array | undefined;
      for (const inPlace of [false, true]) {
        onProgress({ phase: 'case-start', completed, total, name: test.name, inPlace, dims: test.dims });
        const x = allocate(test.dims, input);
        const inputs = [x, allocate([], epsilon),
          allocate(test.channelScale ? [1, channels, 1, 1] : [], scale),
          allocate(test.channelBias ? [1, channels, 1, 1] : [], bias)];
        if (slope) inputs.push(allocate(test.slopeRank === 0 ? [] : test.slopeRank === 3 ? [channels, 1, 1] : [1, channels, 1, 1], slope));
        const output = inPlace ? x : allocate(test.dims);
        const names: string[] = [];
        const context: ComputeContextLike = {
          adapterInfo: backend.adapterInfo,
          opKernelContext: kernelId,
          inputs,
          get kernelCustomData() { return backend.currentKernelCustomData; },
          customDataBuffer: new Uint8Array(0),
          outputCount: 1,
          output(index, dims) {
            assert(index === 0 && dims.join(',') === test.dims.join(','), 'Invalid fixed output request');
            return output.data;
          },
          compute(program, mapping) {
            const mappedInputs = mapping?.inputs?.map(value => typeof value === 'number' ? inputs[value] : value) ?? inputs;
            names.push(program.name);
            if (program.name === 'ZipNormalizationAffine') {
              assert(mapping?.outputs?.join(',') === '0', 'Affine did not map the fixed output');
              assert(mappedInputs.some(view => view.data === x.data) !== inPlace, 'Unsafe alias binding or missing input');
            } else {
              assert(mapping?.outputs?.join(',') === '-1', 'Statistics are not backend-owned temporaries');
            }
            programs++;
            return backend.run(program, mappedInputs, mapping?.outputs ?? [],
              (index, dataType, dims) => {
                assert(index === 0 && dataType === 1 && dims.join(',') === test.dims.join(','), 'Invalid program output');
                return output;
              },
              (dataType, dims) => {
                assert(dataType === 1, 'Non-FP32 intermediate');
                // computeKernel owns/frees these mapping[-1] allocations.
                return new GpuView(backend.alloc(count(dims) * 4), dims);
              }, 1);
          },
        };
        const errors: Promise<string | null>[] = [];
        const code = backend.computeKernel(kernelId, context, errors);
        backend.flush();
        const details = (await Promise.all(errors)).filter(Boolean);
        assert(code === 0 && details.length === 0, `Kernel failed: ${code}: ${details.join('; ')}`);
        assert(names.join(',') === 'ZipNormalizationMean,ZipNormalizationVariance,ZipNormalizationAffine', 'Unexpected program stages');
        const actual = new Float32Array(input.length);
        await backend.download(output.data, () => new Uint8Array(actual.buffer));
        await backend.device.queue.onSubmittedWorkDone();
        await backend.drainProfiles();
        if (failure) throw failure;
        let caseError = 0;
        for (let index = 0; index < actual.length; index++) {
          const difference = Math.abs(actual[index] - expected[index]);
          // Independent sequential FP32 sums have a different rounding order.
          const tolerance = 3e-5 + 3e-5 * Math.abs(expected[index]);
          assert(Number.isFinite(actual[index]) && Number.isFinite(expected[index]) && difference <= tolerance,
            `${test.name} ${inPlace ? 'in' : 'out'}-place index ${index}: ${actual[index]} vs ${expected[index]} (error ${difference}, limit ${tolerance})`);
          if (outOfPlace) assert(Object.is(actual[index], outOfPlace[index]), `${test.name} alias mismatch at ${index}`);
          caseError = Math.max(caseError, difference);
        }
        if (!inPlace) outOfPlace = actual;
        maxAbsoluteError = Math.max(maxAbsoluteError, caseError);
        completed++;
        onProgress({ phase: 'case-completed', completed, total, name: test.name, inPlace,
          dims: test.dims, maxAbsoluteError: caseError, programs: names.length });
        for (const id of allocations) backend.free(id);
        allocations.clear();
        backend.gpuDataManager.refreshPendingBuffers();
      }
    }
    while (scopeCount) {
      scopeCount--;
      const error = await backend.device.popErrorScope();
      assert(!error, error?.message ?? 'GPU error scope failed');
    }
    if (failure) throw failure;
    assert(completed === total && programs === total * 3, 'Incomplete normalization smoke');
    if (backend.queryType !== 'none') assert(profileEvents === programs, 'Missing real dispatch timestamps');
    return { completed, total, programs, profileEvents, maxAbsoluteError };
  } finally {
    closing = true;
    try {
      if (backend.device) {
        backend.flush();
        await backend.device.queue.onSubmittedWorkDone();
        await backend.drainProfiles();
      }
    } finally {
      try {
        while (scopeCount) { scopeCount--; await backend.device.popErrorScope(); }
        for (const id of allocations) backend.free(id);
        allocations.clear();
        if (kernelCreated) backend.releaseKernel(kernelId);
        if (sessionCreated) backend.onReleaseSession(sessionId);
        if (backend.gpuDataManager) {
          backend.gpuDataManager.refreshPendingBuffers();
          backend.dispose();
        }
      } finally { backend.device?.destroy(); }
    }
  }
}
