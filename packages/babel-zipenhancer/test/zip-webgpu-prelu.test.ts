import assert from 'node:assert/strict';
import test from 'node:test';
import { createZipPreluFusions } from '../src/zipenhancer-webgpu-prelu-fusions';
import { zipPrelu } from '../src/zipenhancer-webgpu-prelu';
import type { ZipGpuNode, ZipGpuTensor, ZipWebGpuPlan } from '../src/zipenhancer-webgpu-plan';
import type { ComputeContextLike, ProgramInfoLike, TensorViewLike } from '../src/zipenhancer-webgpu-types';

interface Fixture {
  plan: ZipWebGpuPlan;
  weights: Uint8Array;
  tensors: Map<string, ZipGpuTensor>;
}

function fixture(): Fixture {
  const dims = [2, 3, 5, 7];
  const weights = new Uint8Array(new ArrayBuffer(67), 3, 64);
  const view = new DataView(weights.buffer, weights.byteOffset, weights.byteLength);
  view.setFloat32(0, 0, true);
  for (let i = 0; i < 3; i++) view.setFloat32(4 + i * 4, (i - 1) * 0.25, true);
  const tensors: ZipGpuTensor[] = [
    { name: 'x', dims: [...dims], dataType: 1, slot: 0 },
    { name: 'zero', dims: [], dataType: 1, initializer: { offset: 0, byteLength: 4 } },
    { name: 'slope', dims: [1, 3, 1, 1], dataType: 1, initializer: { offset: 4, byteLength: 12 } },
    { name: 'condition', dims: [...dims], dataType: 9, slot: 1 },
    { name: 'negative', dims: [...dims], dataType: 1, slot: 2 },
    { name: 'final', dims: [...dims], dataType: 1, slot: 3 },
  ];
  const nodes: ZipGpuNode[] = [
    { id: 0, name: 'comparison', kind: 'compute', op: 'Greater', inputs: ['x', 'zero'], outputs: ['condition'], attributes: {}, sources: ['greater-source'] },
    { id: 1, name: 'negative-branch', kind: 'compute', op: 'Mul', inputs: ['x', 'slope'], outputs: ['negative'], attributes: {}, sources: ['mul-source'] },
    { id: 2, name: 'selection', kind: 'compute', op: 'Where', inputs: ['condition', 'x', 'negative'], outputs: ['final'], attributes: {}, sources: ['where-source'] },
  ];
  const plan: ZipWebGpuPlan = {
    schema: 'babel-zip-webgpu-v1', checkpointSha256: '', sourceGraphSha256: '', precision: 'float32',
    kernelAbi: 'zip-relative-attention-v1+swoosh-v1', weights: { file: 'fixture.bin', sha256: '', byteLength: 64 },
    inputs: ['x'], outputs: ['final'], tensors, nodes, slots: [], attentionGroups: [],
    sources: nodes.map(node => ({ name: node.sources[0], op: node.op, placement: 'gpu' })),
    statistics: { sourceNodes: 3, sourceGpuNodes: 3, fusedSourceNodes: 0, gpuGroups: 3, plannedBytes: 0 },
  };
  return { plan, weights, tensors: new Map(tensors.map(tensor => [tensor.name, tensor])) };
}

function freeze(value: unknown): void {
  if (value && typeof value === 'object') {
    Object.freeze(value);
    for (const child of Object.values(value)) freeze(child);
  }
}

test('PReLU consumes an independent schedule and preserves identity, ordered source union and all inputs', () => {
  const { plan, weights } = fixture();
  plan.nodes[0].sources.push('shared');
  plan.nodes[1].sources.unshift('shared');
  const untouched: ZipGpuNode = { id: 10, name: 'normalization', kind: 'compute', op: 'ZipNormalization', inputs: ['other'], outputs: ['next'], attributes: {}, sources: ['normalization-source'] };
  const supplied = [untouched, ...structuredClone(plan.nodes)];
  const before = structuredClone(plan);
  const beforeWeights = weights.slice();
  freeze(plan);
  freeze(supplied);
  const result = createZipPreluFusions(plan, weights, supplied);
  assert.equal(result[0], untouched);
  assert.deepEqual(result[1], {
    id: 2, name: 'selection::prelu', kind: 'compute', op: 'ZipPrelu', inputs: ['x', 'slope'],
    outputs: ['final'], attributes: {}, sources: ['greater-source', 'shared', 'mul-source', 'where-source'],
  });
  assert.deepEqual(plan, before);
  assert.deepEqual(weights, beforeWeights);
  assert.deepEqual(createZipPreluFusions(plan, weights, supplied), result);
});

test('PReLU accepts both signed-zero constants, scalar/channel slopes and physical input/output alias', () => {
  for (const zero of [0, -0]) for (const shape of [[], [3, 1, 1], [1, 3, 1, 1]]) for (const inPlace of [false, true]) {
    const { plan, weights, tensors } = fixture();
    new DataView(weights.buffer, weights.byteOffset, weights.byteLength).setFloat32(0, zero, true);
    tensors.get('slope')!.dims = shape;
    tensors.get('slope')!.initializer!.byteLength = shape.length === 0 ? 4 : 12;
    if (inPlace) tensors.get('final')!.slot = tensors.get('x')!.slot;
    assert.equal(createZipPreluFusions(plan, weights)[0].op, 'ZipPrelu');
  }
});

test('PReLU folds only a private normalization output into its affine stage', () => {
  for (const exposure of ['private', 'consumer', 'alias', 'output']) {
    const { plan, weights } = fixture();
    const normalization: ZipGpuNode = {
      id: 9, name: 'normalized', kind: 'compute', op: 'ZipNormalization',
      inputs: ['raw', 'zero', 'slope', 'slope'], outputs: ['x'], attributes: {}, sources: ['normalization-source'],
    };
    plan.tensors.push({ name: 'raw', dims: [2, 3, 5, 7], dataType: 1, slot: 4 });
    plan.inputs = ['raw'];
    plan.nodes.unshift(normalization);
    if (exposure === 'consumer') plan.nodes.push({
      id: 10, name: 'external', kind: 'compute', op: 'Identity', inputs: ['x'],
      outputs: ['external-value'], attributes: {}, sources: ['external-source'],
    });
    if (exposure === 'alias') plan.tensors.push({ name: 'view', dims: [2, 3, 5, 7], dataType: 1, aliasOf: 'x' });
    if (exposure === 'output') plan.outputs.push('x');
    const result = createZipPreluFusions(plan, weights);
    if (exposure === 'private') {
      assert.equal(result.length, 1);
      assert.equal(result[0].op, 'ZipNormalizationPrelu');
      assert.deepEqual(result[0].inputs, ['raw', 'zero', 'slope', 'slope', 'slope']);
      assert.deepEqual(result[0].sources, ['normalization-source', 'greater-source', 'mul-source', 'where-source']);
      assert.deepEqual(result[0].outputs, ['final']);
    } else {
      assert.equal(result[0], normalization);
      assert.equal(result[1].op, 'ZipPrelu');
    }
  }
});

const refusals: [string, (data: Fixture) => void][] = [
  ['nonzero threshold', ({ weights }) => new DataView(weights.buffer, weights.byteOffset).setFloat32(0, 1, true)],
  ['NaN threshold', ({ weights }) => new DataView(weights.buffer, weights.byteOffset).setFloat32(0, NaN, true)],
  ['vector threshold', ({ tensors }) => { tensors.get('zero')!.dims = [1]; }],
  ['dynamic threshold', ({ tensors }) => { delete tensors.get('zero')!.initializer; }],
  ['dynamic slope', ({ tensors }) => { delete tensors.get('slope')!.initializer; }],
  ['overridable threshold input', ({ plan }) => { plan.inputs.push('zero'); }],
  ['overridable slope input', ({ plan }) => { plan.inputs.push('slope'); }],
  ['rank-three spatial slope', ({ tensors }) => { tensors.get('slope')!.dims = [1, 3, 1]; }],
  ['rank-three wrong channels', ({ tensors }) => { tensors.get('slope')!.dims = [4, 1, 1]; }],
  ['slope offset out of range', ({ tensors }) => { tensors.get('slope')!.initializer!.offset = 60; }],
  ['threshold offset out of range', ({ tensors }) => { tensors.get('zero')!.initializer!.offset = 64; }],
  ['negative threshold offset', ({ tensors }) => { tensors.get('zero')!.initializer!.offset = -1; }],
  ['fractional threshold offset', ({ tensors }) => { tensors.get('zero')!.initializer!.offset = 0.5; }],
  ['truncated slope', ({ tensors }) => { tensors.get('slope')!.initializer!.byteLength = 8; }],
  ['truncated threshold', ({ tensors }) => { tensors.get('zero')!.initializer!.byteLength = 2; }],
  ['rank three X', ({ tensors }) => { tensors.get('x')!.dims = [2, 3, 35]; }],
  ['empty X', ({ tensors }) => { tensors.get('x')!.dims[2] = 0; }],
  ['fractional X', ({ tensors }) => { tensors.get('x')!.dims[2] = 1.5; }],
  ['overflowing X', ({ tensors }) => { tensors.get('x')!.dims = [1, 1, 65536, 65536]; }],
  ['vector slope', ({ tensors }) => { tensors.get('slope')!.dims = [3]; }],
  ['batch-dependent slope', ({ tensors }) => { tensors.get('slope')!.dims = [2, 3, 1, 1]; }],
  ['wrong slope channels', ({ tensors }) => { tensors.get('slope')!.dims = [1, 4, 1, 1]; }],
  ['reversed comparison', ({ plan }) => { plan.nodes[0].inputs.reverse(); }],
  ['reversed multiplication', ({ plan }) => { plan.nodes[1].inputs.reverse(); }],
  ['wrong negative input', ({ plan }) => { plan.nodes[1].inputs[0] = 'zero'; }],
  ['wrong condition', ({ plan }) => { plan.nodes[2].inputs[0] = 'x'; }],
  ['wrong true branch', ({ plan }) => { plan.nodes[2].inputs[1] = 'negative'; }],
  ['wrong false branch', ({ plan }) => { plan.nodes[2].inputs[2] = 'x'; }],
  ['non-boolean condition', ({ tensors }) => { tensors.get('condition')!.dataType = 1; }],
  ['slope/output physical alias', ({ tensors }) => { tensors.get('slope')!.slot = tensors.get('final')!.slot; }],
  ['slope/output logical alias', ({ tensors }) => { tensors.get('final')!.aliasOf = 'slope'; }],
  ['intermediate initializer', ({ tensors }) => { tensors.get('negative')!.initializer = { offset: 0, byteLength: 4 }; }],
  ['intermediate alias', ({ tensors }) => { tensors.get('negative')!.aliasOf = 'x'; }],
  ['condition graph output', ({ plan }) => { plan.outputs.push('condition'); }],
  ['negative graph output', ({ plan }) => { plan.outputs.push('negative'); }],
  ['unused intermediate alias', ({ plan }) => { plan.tensors.push({ name: 'view', dims: [210], dataType: 1, aliasOf: 'negative' }); }],
  ['transitive alias graph output', ({ plan }) => {
    plan.tensors.push({ name: 'view', dims: [210], dataType: 1, aliasOf: 'negative' }, { name: 'view2', dims: [210], dataType: 1, aliasOf: 'view' });
    plan.outputs.push('view2');
  }],
  ['external consumer', ({ plan }) => { plan.nodes.push({ id: 9, name: 'external', kind: 'compute', op: 'Identity', inputs: ['condition'], outputs: ['external-out'], attributes: {}, sources: ['external'] }); }],
  ['external alias consumer', ({ plan }) => { plan.nodes.push({ id: 9, name: 'alias', kind: 'alias', op: 'Alias', inputs: ['negative'], outputs: ['view'], attributes: {}, sources: ['alias'] }); }],
  ['unrelated intervening dispatch', ({ plan }) => { plan.nodes.splice(1, 0, { id: 9, name: 'unrelated', kind: 'compute', op: 'Identity', inputs: ['x'], outputs: ['other'], attributes: {}, sources: ['unrelated'] }); }],
];
for (const name of ['x', 'zero', 'slope', 'negative', 'final']) {
  refusals.push([`non-FP32 ${name}`, ({ tensors }) => { tensors.get(name)!.dataType = 10; }]);
}
for (const name of ['condition', 'negative', 'final']) {
  refusals.push([`wrong ${name} shape`, ({ tensors }) => { tensors.get(name)!.dims = [2, 3, 7, 5]; }]);
}
for (let i = 0; i < 3; i++) {
  refusals.push([`attributes on stage ${i}`, ({ plan }) => { plan.nodes[i].attributes = { custom: true }; }]);
  refusals.push([`extra input on stage ${i}`, ({ plan }) => { plan.nodes[i].inputs.push('x'); }]);
  refusals.push([`extra output on stage ${i}`, ({ plan }) => { plan.nodes[i].outputs.push('extra'); }]);
  refusals.push([`wrong operation on stage ${i}`, ({ plan }) => { plan.nodes[i].op = 'Identity'; }]);
}
for (const [name, change] of refusals) {
  test(`PReLU refuses ${name} without modifying the original schedule`, () => {
    const data = fixture();
    change(data);
    const before = structuredClone(data.plan);
    const expected = data.plan.nodes.filter(node => node.kind === 'compute');
    const actual = createZipPreluFusions(data.plan, data.weights);
    assert.deepEqual(actual, expected);
    assert.ok(actual.every((node, index) => node === expected[index]));
    assert.deepEqual(data.plan, before);
  });
}

test('PReLU preserves schedule-only consumers and continues after a refused candidate', () => {
  const { plan, weights } = fixture();
  const consumer: ZipGpuNode = { id: 9, name: 'new-consumer', kind: 'compute', op: 'OtherFusion', inputs: ['negative'], outputs: ['other'], attributes: {}, sources: ['other'] };
  const schedule = [...plan.nodes, consumer];
  assert.deepEqual(createZipPreluFusions(plan, weights, schedule), schedule);
  const invalid: ZipGpuNode = { ...plan.nodes[0], id: 99, op: 'Identity' };
  assert.equal(createZipPreluFusions(plan, weights, [invalid, ...plan.nodes])[1].op, 'ZipPrelu');
});

function kernelFixture() {
  const noRead = (): never => { throw new Error('Unexpected host activation read'); };
  const tensor = (data: number, dims: readonly number[]): TensorViewLike => ({
    data, dims, dataType: 1, getFloat32Array: noRead, getBigInt64Array: noRead,
    getInt32Array: noRead, getUint16Array: noRead, reshape: noRead,
  });
  const x = tensor(10, [2, 3, 1, 257]);
  const slope = tensor(20, [1, 3, 1, 1]);
  const captures: { program: ProgramInfoLike; mapped: readonly (TensorViewLike | number)[]; outputs: readonly number[] }[] = [];
  const context: ComputeContextLike = {
    adapterInfo: { isArchitecture: () => false, isVendor: () => false }, opKernelContext: 1,
    inputs: [x, slope], kernelCustomData: {}, customDataBuffer: new Uint8Array(), outputCount: 1,
    output: () => 30,
    compute(program, mapping) { captures.push({ program, mapped: mapping?.inputs ?? [], outputs: mapping?.outputs ?? [] }); return []; },
  };
  return { context, captures };
}


test('PReLU kernel rejects invalid contracts and output/slope aliases before dispatch', () => {
  const mutations: ((context: ComputeContextLike) => ComputeContextLike)[] = [
    c => ({ ...c, inputs: c.inputs.slice(0, 1) }), c => ({ ...c, outputCount: 2 }),
    c => ({ ...c, inputs: [{ ...c.inputs[0], dataType: 10 }, c.inputs[1]] }),
    c => ({ ...c, inputs: [c.inputs[0], { ...c.inputs[1], dataType: 10 }] }),
    c => ({ ...c, inputs: [{ ...c.inputs[0], dims: [2, 3, 257] }, c.inputs[1]] }),
    c => ({ ...c, inputs: [{ ...c.inputs[0], dims: [2, 3, 0, 257] }, c.inputs[1]] }),
    c => ({ ...c, inputs: [{ ...c.inputs[0], dims: [1, 1, 65536, 65536] }, c.inputs[1]] }),
    c => ({ ...c, inputs: [c.inputs[0], { ...c.inputs[1], dims: [3] }] }),
    c => ({ ...c, output: () => c.inputs[1].data }),
  ];
  for (const mutate of mutations) {
    const { context, captures } = kernelFixture();
    assert.throws(() => zipPrelu(mutate(context)), /ZipPrelu/);
    assert.equal(captures.length, 0);
  }
});
