import assert from 'node:assert/strict';
import test from 'node:test';
import { createZipLinearFusions } from '../src/zipenhancer-webgpu-linear-fusions';
import type { ZipGpuNode, ZipGpuTensor, ZipWebGpuPlan } from '../src/zipenhancer-webgpu-plan';

interface LinearFixture {
  plan: ZipWebGpuPlan;
  tensors: Map<string, ZipGpuTensor>;
}

function fixture(a = [5, 12], n = 16, biasFirst = false): LinearFixture {
  const output = [...a.slice(0, -1), n];
  const tensors: ZipGpuTensor[] = [
    { name: 'a', dims: [...a], dataType: 1, slot: 0 },
    { name: 'b', dims: [a[a.length - 1], n], dataType: 1, initializer: { offset: 0, byteLength: a[a.length - 1] * n * 4 } },
    { name: 'bias', dims: [n], dataType: 1, initializer: { offset: 4096, byteLength: n * 4 } },
    { name: 'middle', dims: [...output], dataType: 1, slot: 1 },
    { name: 'final', dims: [...output], dataType: 1, slot: 2 },
  ];
  const nodes: ZipGpuNode[] = [
    { id: 7, name: 'product', kind: 'compute', op: 'MatMul', inputs: ['a', 'b'], outputs: ['middle'], attributes: {}, sources: ['product-source'] },
    { id: 11, name: 'affine', kind: 'compute', op: 'Add', inputs: biasFirst ? ['bias', 'middle'] : ['middle', 'bias'], outputs: ['final'], attributes: {}, sources: ['bias-source'] },
  ];
  const plan: ZipWebGpuPlan = {
    schema: 'babel-zip-webgpu-v1', checkpointSha256: '', sourceGraphSha256: '', precision: 'float32',
    kernelAbi: 'zip-relative-attention-v1+swoosh-v1', weights: { file: 'fixture.bin', sha256: '', byteLength: 8192 },
    inputs: ['a'], outputs: ['final'], tensors, nodes, slots: [], attentionGroups: [],
    sources: nodes.map(node => ({ name: node.sources[0], op: node.op, placement: 'gpu' })),
    statistics: { sourceNodes: 2, sourceGpuNodes: 2, fusedSourceNodes: 0, gpuGroups: 2, plannedBytes: 0 },
  };
  return { plan, tensors: new Map(tensors.map(tensor => [tensor.name, tensor])) };
}

test('linear fusion preserves final identity, ordered source union, and frozen source schedule', () => {
  const { plan } = fixture();
  plan.nodes[0].sources.push('shared');
  plan.nodes[1].sources.unshift('shared');
  const schedule = structuredClone(plan.nodes);
  const original = structuredClone(plan);
  const freeze = (value: unknown): void => {
    if (value && typeof value === 'object') {
      Object.freeze(value);
      for (const child of Object.values(value)) freeze(child);
    }
  };
  freeze(plan);
  freeze(schedule);
  const fused = createZipLinearFusions(plan, schedule);
  assert.deepEqual(fused, [{
    id: 11, name: 'affine::linear', kind: 'compute', op: 'ZipLinear', inputs: ['a', 'b', 'bias'],
    outputs: ['final'], attributes: {}, sources: ['product-source', 'shared', 'bias-source'],
  }]);
  assert.deepEqual(plan, original);
  assert.deepEqual(schedule, original.nodes);
  assert.deepEqual(createZipLinearFusions(plan), fused);
});

test('linear accepts rank2/rank3, batched vectors, packed tails, and both Add orderings', () => {
  for (const [a, n] of [
    [[5, 12], 16], [[2, 5, 12], 16], [[11, 1, 12], 16], [[3, 7, 9], 11],
    [[3, 4], 8], [[3, 8], 1], [[1, 8], 36], [[2, 1, 8], 36],
  ] as [number[], number][]) {
    for (const biasFirst of [false, true]) for (let rank = 1; rank <= a.length; rank++) {
      const { plan, tensors } = fixture(a, n, biasFirst);
      tensors.get('bias')!.dims = [...Array<number>(rank - 1).fill(1), n];
      const fused = createZipLinearFusions(plan);
      assert.equal(fused.length, 1, `${a} x ${n}, bias rank ${rank}`);
      assert.equal(fused[0].op, 'ZipLinear');
      assert.deepEqual(fused[0].inputs, ['a', 'b', 'bias']);
    }
  }
});

test('linear preserves existing fused dispatches, graph output aliases, and attention provenance', () => {
  const { plan } = fixture();
  const preceding: ZipGpuNode = {
    id: 2, name: 'normalization', kind: 'compute', op: 'ZipNormalization', inputs: ['norm-x'],
    outputs: ['norm-output'], attributes: {}, sources: ['norm-1', 'norm-2'],
  };
  const attention: ZipGpuNode = {
    id: 15, name: 'attention', kind: 'compute', op: 'ZipRelativeAttention', inputs: ['final'],
    outputs: ['attention-out'], attributes: { heads: 4 }, sources: ['attention-score', 'attention-consumer'],
  };
  plan.nodes.push(attention);
  plan.tensors.push({ name: 'final-view', dataType: 1, dims: [5, 16], aliasOf: 'final' });
  plan.outputs = ['final-view'];
  plan.attentionGroups.push({ id: 'group', projections: { q: 'q', k: 'k', p: 'p', pos: 'pos' },
    scoreSources: ['attention-score'], consumers: [{ node: 'attention', stage: 'self1', heads: 4, output: 'attention-out', sources: ['attention-consumer'] }] });
  const groups = structuredClone(plan.attentionGroups);
  const schedule = [preceding, ...plan.nodes];
  const fused = createZipLinearFusions(plan, schedule);
  assert.equal(fused[0], preceding);
  assert.equal(fused[1].op, 'ZipLinear');
  assert.equal(fused[2], attention);
  assert.deepEqual(plan.attentionGroups, groups);
  assert.deepEqual(new Set(fused.flatMap(node => node.sources)), new Set(schedule.flatMap(node => node.sources)));
});

const refusals: [string, (data: LinearFixture) => void][] = [
  ['A/output slot reuse', ({ tensors }) => { tensors.get('final')!.slot = 0; }],
  ['B/output slot reuse', ({ tensors }) => { tensors.get('b')!.slot = 2; }],
  ['bias/output slot reuse', ({ tensors }) => { tensors.get('bias')!.slot = 2; }],
  ['transitive A alias/output slot reuse', ({ plan, tensors }) => {
    plan.tensors.push({ name: 'a-root', dims: [5, 12], dataType: 1, slot: 2 },
      { name: 'a-view', dims: [5, 12], dataType: 1, aliasOf: 'a-root' });
    delete tensors.get('a')!.slot;
    tensors.get('a')!.aliasOf = 'a-view';
  }],
  ['final aliases A root', ({ tensors }) => { tensors.get('final')!.aliasOf = 'a'; }],
  ['final aliases B root', ({ tensors }) => { tensors.get('final')!.aliasOf = 'b'; }],
  ['final aliases bias root', ({ tensors }) => { tensors.get('final')!.aliasOf = 'bias'; }],
  ['external intermediate consumer', ({ plan }) => plan.nodes.push({ id: 20, name: 'consumer', kind: 'compute', op: 'Relu', inputs: ['middle'], outputs: ['other'], attributes: {}, sources: ['other'] })],
  ['intermediate graph output', ({ plan }) => plan.outputs.push('middle')],
  ['unused intermediate alias', ({ plan }) => plan.tensors.push({ name: 'view', dims: [80], dataType: 1, aliasOf: 'middle' })],
  ['transitive intermediate alias output', ({ plan }) => {
    plan.tensors.push({ name: 'view', dims: [80], dataType: 1, aliasOf: 'middle' }, { name: 'view2', dims: [80], dataType: 1, aliasOf: 'view' });
    plan.outputs.push('view2');
  }],
  ['intermediate alias operation', ({ plan }) => plan.nodes.push({ id: 20, name: 'alias', kind: 'alias', op: 'Alias', inputs: ['middle'], outputs: ['view'], attributes: {}, sources: ['alias'] })],
  ['dynamic B', ({ tensors }) => { delete tensors.get('b')!.initializer; }],
  ['dynamic bias', ({ tensors }) => { delete tensors.get('bias')!.initializer; }],
  ['B rank3', ({ tensors }) => { tensors.get('b')!.dims = [1, 12, 16]; }],
  ['A rank1', ({ tensors }) => { tensors.get('a')!.dims = [12]; }],
  ['A rank4', ({ tensors }) => { tensors.get('a')!.dims = [1, 1, 5, 12]; }],
  ['K mismatch', ({ tensors }) => { tensors.get('b')!.dims[0] = 13; }],
  ['row bias', ({ tensors }) => { tensors.get('bias')!.dims = [5, 1]; }],
  ['matrix bias', ({ tensors }) => { tensors.get('bias')!.dims = [5, 16]; }],
  ['scalar bias', ({ tensors }) => { tensors.get('bias')!.dims = []; }],
  ['excess bias rank', ({ tensors }) => { tensors.get('bias')!.dims = [1, 1, 16]; }],
  ['wrong bias N', ({ tensors }) => { tensors.get('bias')!.dims = [15]; }],
  ['wrong intermediate shape', ({ tensors }) => { tensors.get('middle')!.dims = [1, 5, 16]; }],
  ['wrong final shape', ({ tensors }) => { tensors.get('final')!.dims = [1, 5, 16]; }],
  ['constant intermediate', ({ tensors }) => { tensors.get('middle')!.initializer = { offset: 0, byteLength: 320 }; }],
  ['constant final', ({ tensors }) => { tensors.get('final')!.initializer = { offset: 0, byteLength: 320 }; }],
  ['MatMul attributes', ({ plan }) => { plan.nodes[0].attributes.transposeA = 1; }],
  ['Add attributes', ({ plan }) => { plan.nodes[1].attributes.broadcast = 1; }],
  ['wrong Add input', ({ plan }) => { plan.nodes[1].inputs[0] = 'a'; }],
  ['extra MatMul input', ({ plan }) => { plan.nodes[0].inputs.push('bias'); }],
  ['extra Add input', ({ plan }) => { plan.nodes[1].inputs.push('bias'); }],
  ['extra MatMul output', ({ plan }) => { plan.nodes[0].outputs.push('other'); }],
  ['extra Add output', ({ plan }) => { plan.nodes[1].outputs.push('other'); }],
  ['interposed dispatch', ({ plan }) => plan.nodes.splice(1, 0, { id: 8, name: 'other', kind: 'compute', op: 'Relu', inputs: ['a'], outputs: ['other'], attributes: {}, sources: ['other'] })],
];
for (const name of ['a', 'b', 'bias', 'middle', 'final']) {
  refusals.push([`${name} non-FP32`, ({ tensors }) => { tensors.get(name)!.dataType = 10; }]);
}
for (const dimension of [0, -1, 1.5, Infinity, 0x8000_0000]) {
  refusals.push([`invalid dimension ${dimension}`, ({ tensors }) => { tensors.get('a')!.dims[0] = dimension; }]);
}
for (const [name, mutate] of refusals) {
  test(`linear leaves unsupported schedule unchanged: ${name}`, () => {
    const data = fixture();
    mutate(data);
    const before = structuredClone(data.plan);
    const expected = data.plan.nodes.filter(node => node.kind === 'compute');
    assert.deepEqual(createZipLinearFusions(data.plan), expected);
    assert.deepEqual(data.plan, before);
  });
}

test('linear leaves the native naive branch unchanged', () => {
  const { plan } = fixture([5, 7], 7);
  assert.deepEqual(createZipLinearFusions(plan), plan.nodes);
});

test('linear refuses a schedule that conceals an unrelated original dispatch', () => {
  const { plan } = fixture();
  const schedule = [...plan.nodes];
  plan.nodes.splice(1, 0, { id: 8, name: 'other', kind: 'compute', op: 'Relu', inputs: ['a'], outputs: ['other'], attributes: {}, sources: ['other'] });
  assert.deepEqual(createZipLinearFusions(plan, schedule), schedule);
});

test('linear keeps unsupported prefix and fuses a subsequent independent pair', () => {
  const first = fixture(), second = fixture([2, 1, 12]);
  first.tensors.get('final')!.slot = 0;
  for (const tensor of second.plan.tensors) {
    tensor.name += '-second';
    if (tensor.slot !== undefined) tensor.slot += 10;
  }
  for (const node of second.plan.nodes) {
    node.id += 100;
    node.inputs = node.inputs.map(name => `${name}-second`);
    node.outputs = node.outputs.map(name => `${name}-second`);
    node.sources = node.sources.map(name => `${name}-second`);
  }
  first.plan.tensors.push(...second.plan.tensors);
  first.plan.nodes.push(...second.plan.nodes);
  const result = createZipLinearFusions(first.plan);
  assert.deepEqual(result.map(node => node.op), ['MatMul', 'Add', 'ZipLinear']);
  assert.deepEqual(new Set(result.flatMap(node => node.sources)), new Set(first.plan.nodes.flatMap(node => node.sources)));
});
