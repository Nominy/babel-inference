/// <reference types="@webgpu/types" />
import { WebGpuBackend, registerOperator } from '../src/zipenhancer-webgpu-backend.mjs';
import { zipPrelu } from '../src/zipenhancer-webgpu-prelu';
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
  slopes: readonly number[];
  channelSlope: boolean;
  rankThreeSlope?: boolean;
  exceptional?: boolean;
}
const cases: readonly SmokeCase[] = [
  { name: 'single-element', dims: [1, 1, 1, 1], slopes: [0.25], channelSlope: false },
  { name: 'below-workgroup', dims: [1, 3, 1, 85], slopes: [0.125, -0.5, 1.75], channelSlope: true },
  { name: 'exact-workgroup-batches', dims: [2, 2, 16, 16], slopes: [-0.75], channelSlope: false },
  { name: 'one-past-workgroup', dims: [1, 1, 1, 257], slopes: [0.1], channelSlope: false },
  { name: 'multi-tile-channel-batch-tail', dims: [2, 5, 3, 171], slopes: [0.25, -0.125, 0.3, 1.25, -1.5], channelSlope: true },
  { name: 'signed-zero-positive-slope', dims: [2, 3, 1, 7], slopes: [0.5], channelSlope: false, exceptional: true },
  { name: 'signed-zero-negative-slope', dims: [2, 3, 1, 7], slopes: [-0.5], channelSlope: false, exceptional: true },
  { name: 'zero-slopes-and-NaN', dims: [2, 3, 1, 259], slopes: [0, -0, NaN], channelSlope: true, exceptional: true },
  { name: 'rank-three-channel-batch-tail', dims: [2, 5, 3, 171], slopes: [0.25, -0.125, 0.3, 1.25, -1.5], channelSlope: true, rankThreeSlope: true },
  { name: 'rank-three-zero-slopes-and-NaN', dims: [2, 3, 1, 259], slopes: [0, -0, NaN], channelSlope: true, rankThreeSlope: true, exceptional: true },
];

export interface PreluSmokeProgress {
  phase: 'case-start' | 'case-completed';
  completed: number;
  total: number;
  name: string;
  inPlace: boolean;
  dims: readonly number[];
  elements?: number;
  programs?: number;
  nanValues?: number;
  negativeZeros?: number;
}

// Bundle with createOrtJsepBuildOptions(), globalName InferenceGpuSmoke.
// Parent owns the finite psmux runner, durable events, cancellation and case checkpoints.
export async function runZipPreluSmoke(
  onProgress: (event: PreluSmokeProgress) => void = () => {},
): Promise<{ completed: number; total: number; programs: number; profileEvents: number; elements: number; nanValues: number; negativeZeros: number }> {
  const adapter = await navigator.gpu?.requestAdapter();
  assert(adapter && !adapter.info.isFallbackAdapter, 'Hardware WebGPU adapter unavailable');
  const backend = new WebGpuBackend();
  const allocations = new Set<number>();
  const sessionId = 919751;
  const kernelId = 919752;
  let sessionCreated = false;
  let kernelCreated = false;
  let scopeCount = 0;
  let completed = 0;
  let programs = 0;
  let profileEvents = 0;
  let elements = 0;
  let nanValues = 0;
  let negativeZeros = 0;
  let failure: Error | undefined;
  let closing = false;
  const total = cases.length * 2;
  const allocate = (dims: readonly number[], values?: Float32Array): GpuView => {
    const data = backend.alloc(count(dims) * 4);
    allocations.add(data);
    if (values) backend.upload(data, new Uint8Array(values.buffer, values.byteOffset, values.byteLength));
    return new GpuView(data, dims);
  };
  try {
    backend.maxDispatchNumber = 128;
    await backend.initialize({ wasm: {}, webgpu: { profiling: { mode: 'default', ondata: event => {
      assert(event.kernelId === kernelId && event.programName === 'ZipPrelu', 'Unexpected real GPU profile');
      assert(Number.isFinite(event.startTime) && event.endTime >= event.startTime, 'Invalid real GPU timestamp');
      profileEvents++;
    } } }, logLevel: 'error', debug: true }, adapter);
    backend.onFailure = error => { failure ??= error; };
    backend.device.addEventListener('uncapturederror', event => { failure ??= new Error(event.error.message); });
    void backend.device.lost.then(info => {
      if (!closing) failure ??= new Error(`GPU device lost: ${info.reason}: ${info.message}`);
    });
    assert(backend.device.limits.maxComputeInvocationsPerWorkgroup >= 256
      && backend.device.limits.maxComputeWorkgroupSizeX >= 256
      && backend.device.limits.maxStorageBuffersPerShaderStage >= 3, 'Insufficient PReLU GPU limits');
    for (const filter of ['out-of-memory', 'internal', 'validation'] as const) {
      backend.device.pushErrorScope(filter);
      scopeCount++;
    }
    backend.onCreateSession();
    sessionCreated = true;
    backend.onRunStart(sessionId);
    registerOperator('ZipPrelu', zipPrelu);
    backend.createKernel('ZipPrelu', kernelId, {}, 'prelu-real-gpu-smoke');
    kernelCreated = true;
    for (const test of cases) {
      const [, channels, height, width] = test.dims;
      const spatial = height * width;
      const special = [0, -0, -1, 1, NaN, -3.5, 2.25];
      const input = Float32Array.from({ length: count(test.dims) }, (_, i) => test.exceptional
        ? special[i % special.length] : Math.sin(i * 0.173 + 0.37) * 3.7 - 0.25);
      const slopes = new Float32Array(test.slopes);
      // Source operations materialize Mul as FP32; Where chooses X only for X > +/-0.
      const expected = Float32Array.from(input, (value, index) => {
        const slope = slopes[test.channelSlope ? Math.floor(index / spatial) % channels : 0];
        const negative = Math.fround(value * slope);
        return value > 0 ? value : negative;
      });
      let outOfPlace: Float32Array | undefined;
      for (const inPlace of [false, true]) {
        onProgress({ phase: 'case-start', completed, total, name: test.name, inPlace, dims: test.dims });
        const x = allocate(test.dims, input);
        const slope = allocate(test.channelSlope ? (test.rankThreeSlope ? [channels, 1, 1] : [1, channels, 1, 1]) : [], slopes);
        const output = inPlace ? x : allocate(test.dims);
        const inputs = [x, slope];
        let casePrograms = 0;
        const context: ComputeContextLike = {
          adapterInfo: backend.adapterInfo, opKernelContext: kernelId, inputs,
          get kernelCustomData() { return backend.currentKernelCustomData; },
          customDataBuffer: new Uint8Array(0), outputCount: 1,
          output(index, dims) {
            assert(index === 0 && dims.join(',') === test.dims.join(','), 'Invalid fixed output request');
            return output.data;
          },
          compute(program, mapping) {
            const mappedInputs = mapping?.inputs?.map(value => typeof value === 'number' ? inputs[value] : value) ?? inputs;
            assert(program.name === 'ZipPrelu' && mapping?.outputs?.join(',') === '0', 'Unexpected PReLU program');
            assert(mappedInputs.length === (inPlace ? 1 : 2)
              && mappedInputs.some(view => view.data === x.data) !== inPlace
              && mappedInputs[mappedInputs.length - 1].data === slope.data, 'Unsafe alias binding or missing input');
            casePrograms++;
            programs++;
            return backend.run(program, mappedInputs, mapping?.outputs ?? [], (index, dataType, dims) => {
              assert(index === 0 && dataType === 1 && dims.join(',') === test.dims.join(','), 'Invalid PReLU output');
              return output;
            }, () => { throw new Error('Unexpected PReLU temporary'); }, 1);
          },
        };
        const errors: Promise<string | null>[] = [];
        const code = backend.computeKernel(kernelId, context, errors);
        backend.flush();
        const details = (await Promise.all(errors)).filter(Boolean);
        assert(code === 0 && details.length === 0, `PReLU kernel failed: ${code}: ${details.join('; ')}`);
        assert(casePrograms === 1, 'PReLU did not execute exactly one real program');
        const actual = new Float32Array(input.length);
        await backend.download(output.data, () => new Uint8Array(actual.buffer));
        await backend.device.queue.onSubmittedWorkDone();
        await backend.drainProfiles();
        if (failure) throw failure;
        let caseNaNs = 0;
        let caseNegativeZeros = 0;
        for (let index = 0; index < actual.length; index++) {
          // Object.is distinguishes +/-0 and accepts NaN classification, not NaN payloads.
          assert(Object.is(actual[index], expected[index]),
            `${test.name} ${inPlace ? 'in' : 'out'}-place index ${index}: ${actual[index]} vs ${expected[index]} (negative-zero ${Object.is(actual[index], -0)} vs ${Object.is(expected[index], -0)})`);
          if (outOfPlace) assert(Object.is(actual[index], outOfPlace[index]), `${test.name} alias mismatch at ${index}`);
          if (Number.isNaN(actual[index])) caseNaNs++;
          if (Object.is(actual[index], -0)) caseNegativeZeros++;
        }
        if (!inPlace) outOfPlace = actual;
        nanValues += caseNaNs;
        negativeZeros += caseNegativeZeros;
        elements += actual.length;
        completed++;
        onProgress({ phase: 'case-completed', completed, total, name: test.name, inPlace,
          dims: test.dims, elements: actual.length, programs: casePrograms, nanValues: caseNaNs, negativeZeros: caseNegativeZeros });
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
    assert(completed === total && programs === total && nanValues > 0 && negativeZeros > 0, 'Incomplete PReLU smoke');
    if (backend.queryType !== 'none') assert(profileEvents === programs, 'Missing real dispatch timestamps');
    return { completed, total, programs, profileEvents, elements, nanValues, negativeZeros };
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
