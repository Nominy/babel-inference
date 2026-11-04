import { WebGpuBackend, registerOperator } from '../src/zipenhancer-webgpu-backend.mjs';
import { zipLinear } from '../src/zipenhancer-webgpu-linear.ts';
import { createZipLinearFusions } from '../src/zipenhancer-webgpu-linear-fusions.ts';

function assert(condition, message) {
  if (!condition) throw new Error(message);
}
const count = dims => dims.reduce((size, dimension) => size * dimension, 1);
class GpuView {
  dataType = 1;
  constructor(data, dims) { this.data = data; this.dims = dims; }
  getFloat32Array() { throw new Error('Unexpected host activation read'); }
  getBigInt64Array() { throw new Error('Unexpected host activation read'); }
  getInt32Array() { throw new Error('Unexpected host activation read'); }
  getUint16Array() { throw new Error('Unexpected host activation read'); }
  reshape(dims) {
    assert(count(dims) === count(this.dims), 'Invalid GPU view reshape');
    return new GpuView(this.data, dims);
  }
}
const cases = [
  { name: 'rank2-vec4', a: [5, 12], n: 16, biasRank: 1 },
  { name: 'rank3-vec4', a: [3, 5, 12], n: 16, biasRank: 3 },
  { name: 'batched-M1-vec4', a: [11, 1, 12], n: 16, biasRank: 2 },
  { name: 'rank2-Ntail', a: [9, 12], n: 11, biasRank: 2 },
  { name: 'rank3-scalarpack', a: [2, 9, 9], n: 16, biasRank: 1 },
  { name: 'batched-M1-scalarpack', a: [13, 1, 9], n: 11, biasRank: 3 },
  { name: 'rank2-packed-tile-tail', a: [35, 12], n: 36, biasRank: 1 },
  { name: 'rank3-packed-tile-tail', a: [2, 33, 12], n: 36, biasRank: 2 },
  { name: 'small-K-packed', a: [3, 4], n: 8, biasRank: 1 },
  { name: 'single-column-scalarpack', a: [3, 8], n: 1, biasRank: 2 },
  { name: 'wide-tile-vec4', a: [33, 64], n: 112, biasRank: 1 },
  { name: 'wide-tile-scalar', a: [2, 17, 65], n: 65, biasRank: 3 },
  { name: 'wide-tile-batched-vector', a: [33, 1, 128], n: 64, biasRank: 2 },
];

function fixture(test, biasFirst) {
  const { a, n, biasRank } = test;
  const k = a[a.length - 1], shape = [...a.slice(0, -1), n];
  const tensors = [
    { name: 'a', dims: a, dataType: 1, slot: 0 },
    { name: 'b', dims: [k, n], dataType: 1, initializer: { offset: 0, byteLength: k * n * 4 } },
    { name: 'bias', dims: [...Array(biasRank - 1).fill(1), n], dataType: 1, initializer: { offset: k * n * 4, byteLength: n * 4 } },
    { name: 'middle', dims: shape, dataType: 1, slot: 1 },
    { name: 'final', dims: shape, dataType: 1, slot: 2 },
  ];
  const nodes = [
    { id: 1, name: 'matmul', kind: 'compute', op: 'MatMul', inputs: ['a', 'b'], outputs: ['middle'], attributes: {}, sources: ['source-matmul'] },
    { id: 2, name: 'add', kind: 'compute', op: 'Add', inputs: biasFirst ? ['bias', 'middle'] : ['middle', 'bias'], outputs: ['final'], attributes: {}, sources: ['source-add'] },
  ];
  return {
    schema: 'babel-zip-webgpu-v1', checkpointSha256: '', sourceGraphSha256: '', precision: 'float32',
    kernelAbi: 'zip-relative-attention-v1+swoosh-v1', weights: { file: 'fixture', sha256: '', byteLength: (k * n + n) * 4 },
    inputs: ['a'], outputs: ['final'], tensors, nodes, slots: [], attentionGroups: [],
    sources: nodes.map(node => ({ name: node.sources[0], op: node.op, placement: 'gpu' })),
    statistics: { sourceNodes: 2, sourceGpuNodes: 2, fusedSourceNodes: 0, gpuGroups: 2, plannedBytes: 0 },
  };
}

// Independent CPU source-graph reference, explicitly materializing FP32 MatMul
// before the bias Add. Native unfused GPU programs are also compared below.
function reference(a, b, bias, k, n) {
  const output = new Float32Array(a.length / k * n);
  for (let row = 0; row < a.length / k; row++) {
    for (let col = 0; col < n; col++) {
      let sum = 0;
      for (let inner = 0; inner < k; inner++) sum = Math.fround(sum + Math.fround(a[row * k + inner] * b[inner * n + col]));
      output[row * n + col] = Math.fround(sum + bias[col]);
    }
  }
  return output;
}

// Browser entry only. Bundle with createOrtJsepBuildOptions(); invoke from the
// parent's finite, detached-psmux runner with progress persisted per callback.
export async function runZipLinearSmoke(onProgress = () => {}) {
  const adapter = await navigator.gpu?.requestAdapter();
  assert(adapter && !adapter.info?.isFallbackAdapter, 'Hardware WebGPU adapter unavailable');
  const backend = new WebGpuBackend();
  const allocations = new Set(), kernels = [];
  const sessionId = 919841;
  const ids = { MatMul: 919842, Add: 919843, ZipLinear: 919844 };
  let sessionCreated = false, scopeCount = 0, closing = false, failure;
  let completed = 0, programs = 0, profileEvents = 0, gpuSourceCoverage = 0;
  let maxAbsoluteError = 0, maxNativeDifference = 0;
  const total = cases.length * 2;
  const allocate = (dims, values) => {
    const data = backend.alloc(count(dims) * 4);
    allocations.add(data);
    if (values) backend.upload(data, new Uint8Array(values.buffer, values.byteOffset, values.byteLength));
    return new GpuView(data, dims);
  };
  try {
    backend.maxDispatchNumber = 128;
    await backend.initialize({ wasm: {}, webgpu: { profiling: { mode: 'default', ondata: event => {
      assert(Object.values(ids).includes(event.kernelId), 'Unexpected GPU profiling kernel');
      if (event.kernelId === ids.ZipLinear) assert(event.programName === 'ZipLinear', 'Wrong fused GPU program');
      assert(Number.isFinite(event.startTime) && event.endTime >= event.startTime, 'Invalid GPU timestamp');
      profileEvents++;
    } } }, logLevel: 'error', debug: true }, adapter);
    backend.onFailure = error => { failure ??= error; };
    backend.device.addEventListener('uncapturederror', event => { failure ??= new Error(event.error.message); });
    void backend.device.lost.then(info => {
      if (!closing) failure ??= new Error(`GPU device lost: ${info.reason}: ${info.message}`);
    });
    for (const filter of ['out-of-memory', 'internal', 'validation']) {
      backend.device.pushErrorScope(filter);
      scopeCount++;
    }
    backend.onCreateSession();
    sessionCreated = true;
    backend.onRunStart(sessionId);
    registerOperator('ZipLinear', zipLinear);
    for (const [op, id] of Object.entries(ids)) {
      backend.createKernel(op, id, {}, `linear-smoke-${op}`);
      kernels.push(id);
    }
    for (const test of cases) for (const biasFirst of [false, true]) {
      onProgress({ phase: 'case-start', completed, total, name: test.name, biasFirst, dims: test.a, n: test.n });
      const plan = fixture(test, biasFirst);
      const schedule = createZipLinearFusions(plan);
      assert(schedule.length === 1 && schedule[0].op === 'ZipLinear', 'Fixture was not fused');
      assert(schedule[0].sources.join(',') === 'source-matmul,source-add' && schedule[0].id === 2, 'Lost source provenance/final identity');
      const k = test.a[test.a.length - 1], n = test.n;
      const a = Float32Array.from({ length: count(test.a) }, (_, i) => Math.sin(i * 0.17) * 0.7 + Math.cos(i * 0.037) * 0.2);
      const b = Float32Array.from({ length: k * n }, (_, i) => Math.cos(i * 0.11) * 0.4 - Math.sin(i * 0.19) * 0.2);
      // Distinct column bias exposes accidental bias[row], including M > N.
      const bias = Float32Array.from({ length: n }, (_, i) => (i - n * 0.5) * 0.03125);
      const expected = reference(a, b, bias, k, n);
      const views = new Map();
      for (const tensor of plan.tensors) views.set(tensor.name, allocate(tensor.dims,
        tensor.name === 'a' ? a : tensor.name === 'b' ? b : tensor.name === 'bias' ? bias : undefined));
      const outputShape = views.get('final').dims;
      const fusedOutput = allocate(outputShape);
      let casePrograms = 0;
      for (const [label, nodes] of [['native', plan.nodes], ['fused', schedule]]) {
        const seen = new Set();
        for (const node of nodes) {
          const inputs = node.inputs.map(name => views.get(name));
          const output = label === 'fused' ? fusedOutput : views.get(node.outputs[0]);
          const kernelId = ids[node.op];
          let nodePrograms = 0;
          const context = {
            adapterInfo: backend.adapterInfo, opKernelContext: kernelId, inputs,
            get kernelCustomData() { return backend.currentKernelCustomData; },
            customDataBuffer: new Uint8Array(0), outputCount: 1,
            output(index, dims) {
              assert(index === 0 && dims.join(',') === outputShape.join(','), 'Invalid fixed output request');
              return output.data;
            },
            compute(program, mapping) {
              const mapped = mapping?.inputs?.map(value => typeof value === 'number' ? inputs[value] : value) ?? inputs;
              assert(!mapped.some(view => view.data === output.data), 'Unsafe GPU input/output alias');
              if (label === 'fused') {
                assert(program.name === 'ZipLinear' && mapped.length === 3, 'Wrong fused backend program');
                assert(mapping?.outputs?.join(',') === '0', 'Wrong fused output mapping');
                if (test.a.length === 3 && test.a[0] > 1 && test.a[1] === 1) {
                  assert(mapped[0].dims.join(',') === `1,${test.a[0]},${k}` && mapped[1].dims.join(',') === `1,${k},${n}`, 'Missing native batched-vector optimization');
                }
              }
              nodePrograms++;
              casePrograms++;
              programs++;
              for (const source of node.sources) seen.add(source);
              return backend.run(program, mapped, mapping?.outputs ?? [0], (index, type, dims) => {
                assert(index === 0 && type === 1 && dims.join(',') === outputShape.join(','), 'Invalid backend output');
                return output;
              }, () => { throw new Error('Unexpected linear temporary'); }, 1);
            },
          };
          const errors = [];
          const code = backend.computeKernel(kernelId, context, errors);
          backend.flush();
          const details = (await Promise.all(errors)).filter(Boolean);
          assert(code === 0 && details.length === 0, `${label} kernel failed: ${code}: ${details.join('; ')}`);
          assert(nodePrograms === 1, 'Each native/fused operation must execute one real program');
        }
        assert(seen.size === 2 && seen.has('source-matmul') && seen.has('source-add'), 'GPU source coverage mismatch');
        if (label === 'fused') gpuSourceCoverage += seen.size;
      }
      const actual = new Float32Array(expected.length), native = new Float32Array(expected.length);
      await backend.download(fusedOutput.data, () => new Uint8Array(actual.buffer));
      await backend.download(views.get('final').data, () => new Uint8Array(native.buffer));
      await backend.device.queue.onSubmittedWorkDone();
      await backend.drainProfiles();
      if (failure) throw failure;
      let caseError = 0, nativeDifference = 0;
      for (let index = 0; index < expected.length; index++) {
        const error = Math.abs(actual[index] - expected[index]);
        const difference = Math.abs(actual[index] - native[index]);
        const tolerance = 2e-5 + 2e-5 * Math.abs(expected[index]);
        assert(Number.isFinite(actual[index]) && Number.isFinite(native[index]) && Number.isFinite(expected[index])
          && error <= tolerance && difference <= tolerance,
        `${test.name} biasFirst=${biasFirst} index=${index}: fused=${actual[index]} native=${native[index]} reference=${expected[index]}`);
        caseError = Math.max(caseError, error);
        nativeDifference = Math.max(nativeDifference, difference);
      }
      assert(casePrograms === 3, 'Expected two native programs and one fused program');
      maxAbsoluteError = Math.max(maxAbsoluteError, caseError);
      maxNativeDifference = Math.max(maxNativeDifference, nativeDifference);
      completed++;
      onProgress({ phase: 'case-completed', completed, total, name: test.name, biasFirst,
        programs: casePrograms, fusedPrograms: 1, gpuSourceCoverage: 2, attentionConsumers: 0,
        maxAbsoluteError: caseError, maxNativeDifference: nativeDifference });
      for (const id of allocations) backend.free(id);
      allocations.clear();
      backend.gpuDataManager.refreshPendingBuffers();
    }
    while (scopeCount) {
      scopeCount--;
      const error = await backend.device.popErrorScope();
      assert(!error, error?.message ?? 'GPU error scope failure');
    }
    if (failure) throw failure;
    assert(completed === total && programs === total * 3 && gpuSourceCoverage === total * 2, 'Incomplete linear smoke');
    if (backend.queryType !== 'none') assert(profileEvents === programs, 'Missing GPU timestamps');
    return { completed, total, programs, fusedPrograms: total, nativePrograms: total * 2,
      gpuSourceCoverage, attentionConsumers: 0, profileEvents, maxAbsoluteError, maxNativeDifference };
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
        for (const id of kernels) backend.releaseKernel(id);
        if (sessionCreated) backend.onReleaseSession(sessionId);
        if (backend.gpuDataManager) {
          backend.gpuDataManager.refreshPendingBuffers();
          backend.dispose();
        }
      } finally { backend.device?.destroy(); }
    }
  }
}
