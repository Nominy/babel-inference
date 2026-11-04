import assert from 'node:assert/strict';
import test from 'node:test';
import { createZipNormalizationFusions } from '../src/zipenhancer-webgpu-fusions';
import type { ZipGpuNode, ZipGpuTensor, ZipWebGpuPlan } from '../src/zipenhancer-webgpu-plan';

interface FusionFixture {
  plan: ZipWebGpuPlan;
  weights: Uint8Array;
  tensors: Map<string, ZipGpuTensor>;
}

function fixture(dims = [2, 3, 5, 7]): FusionFixture {
  // Nonzero, unaligned byteOffset catches readers that ignore the supplied view.
  const weights = new Uint8Array(new ArrayBuffer(259), 3, 256);
  const view = new DataView(weights.buffer, weights.byteOffset, weights.byteLength);
  const tensors: ZipGpuTensor[] = [{ name: 'x', dims: [...dims], dataType: 1, slot: 0 }];
  let offset = 0;
  for (const [name, values] of [
    ['zero', [0]], ['one', [1]], ['axis2', [2]], ['axis3', [3]], ['axes23', [2, 3]],
  ] as const) {
    values.forEach((value, index) => view.setBigInt64(offset + index * 8, BigInt(value), true));
    tensors.push({ name, dims: [values.length], dataType: 7, initializer: { offset, byteLength: values.length * 8 } });
    offset += 16;
  }
  for (const [name, shape] of [
    ['epsilon', []], ['scale', [1, dims[1], 1, 1]], ['bias', [1, dims[1], 1, 1]],
  ] as [string, number[]][]) {
    const byteLength = shape.reduce((size, dim) => size * dim, 4);
    tensors.push({ name, dims: shape, dataType: 1, initializer: { offset, byteLength } });
    offset += Math.ceil(byteLength / 16) * 16;
  }
  const reduced = [dims[0], dims[1], 1, 1];
  const nodes: ZipGpuNode[] = [];
  const add = (op: string, inputs: string[], output: string, shape: number[], attributes = {}) => {
    const id = nodes.length;
    nodes.push({ id, name: `arbitrary-${id}`, kind: 'compute', op, inputs, outputs: [output], attributes, sources: [`source-${id}`] });
    tensors.push({ name: output, dims: [...shape], dataType: 1, slot: id + 1 });
  };
  add('Slice', ['x', 'zero', 'one', 'axis2', 'one'], 'row', [dims[0], dims[1], 1, dims[3]]);
  add('Slice', ['row', 'zero', 'one', 'axis3', 'one'], 'anchor', reduced);
  add('Sub', ['x', 'anchor'], 'shifted', dims);
  add('ReduceMean', ['shifted'], 'mean', reduced, { axes: [2, 3], keepdims: 1 });
  add('Sub', ['shifted', 'mean'], 'centered', dims);
  add('Mul', ['centered', 'centered'], 'square', dims);
  add('ReduceMean', ['square'], 'variance', reduced, { axes: [2, 3], keepdims: 1 });
  add('Add', ['variance', 'epsilon'], 'stabilized', reduced);
  add('Sqrt', ['stabilized'], 'sqrt', reduced);
  add('Div', ['centered', 'sqrt'], 'divided', dims);
  add('Mul', ['divided', 'scale'], 'scaled', dims);
  add('Add', ['scaled', 'bias'], 'final', dims);
  const plan: ZipWebGpuPlan = {
    schema: 'babel-zip-webgpu-v1', checkpointSha256: '', sourceGraphSha256: '', precision: 'float32',
    kernelAbi: 'zip-relative-attention-v1+swoosh-v1', weights: { file: 'fixture.bin', sha256: '', byteLength: weights.byteLength },
    inputs: ['x'], outputs: ['final'], tensors, nodes, slots: [], attentionGroups: [],
    sources: nodes.map(node => ({ name: node.sources[0], op: node.op, placement: 'gpu' })),
    statistics: { sourceNodes: 12, sourceGpuNodes: 12, fusedSourceNodes: 0, gpuGroups: 12, plannedBytes: 0 },
  };
  return { plan, weights, tensors: new Map(tensors.map(tensor => [tensor.name, tensor])) };
}

test('normalization fusion preserves exact inputs, final identity, provenance, and immutable source plan', () => {
  const { plan, weights } = fixture();
  // Provenance is an ordered union, not a reconstructed model-name list.
  plan.nodes[0].sources.push('shared-source');
  plan.nodes[1].sources.unshift('shared-source');
  const original = structuredClone(plan);
  const originalWeights = weights.slice();
  const freeze = (value: unknown): void => {
    if (value && typeof value === 'object') {
      Object.freeze(value);
      for (const child of Object.values(value)) freeze(child);
    }
  };
  freeze(plan);
  const schedule = createZipNormalizationFusions(plan, weights);
  assert.deepEqual(schedule, [{
    id: 11, name: 'arbitrary-11::normalization', kind: 'compute', op: 'ZipNormalization',
    inputs: ['x', 'epsilon', 'scale', 'bias'], outputs: ['final'], attributes: {},
    sources: [...new Set(original.nodes.flatMap(node => node.sources))],
  }]);
  assert.deepEqual(plan, original);
  assert.deepEqual(weights, originalWeights);
  assert.deepEqual(createZipNormalizationFusions(plan, weights), schedule);
});

test('normalization accepts scalar/channel affine combinations and input axes without changing attention groups', () => {
  for (const scalarScale of [false, true]) for (const scalarBias of [false, true]) {
    const { plan, weights, tensors } = fixture([1, 3, 1, 1]);
    for (const name of [scalarScale ? 'scale' : '', scalarBias ? 'bias' : '']) {
      if (!name) continue;
      tensors.get(name)!.dims = [];
      tensors.get(name)!.initializer!.byteLength = 4;
    }
    for (const index of [3, 6]) {
      plan.nodes[index].inputs.push('axes23');
      plan.nodes[index].attributes = {};
    }
    const attention: ZipGpuNode = {
      id: 20, name: 'attention', kind: 'compute', op: 'ZipRelativeAttention', inputs: ['final'],
      outputs: ['attention-result'], attributes: { heads: 4 }, sources: ['attention-score', 'attention-consumer'],
    };
    const alias: ZipGpuNode = {
      id: 21, name: 'final-view', kind: 'alias', op: 'Alias', inputs: ['final'],
      outputs: ['view'], attributes: {}, sources: ['view-source'],
    };
    plan.nodes.push(attention, alias);
    plan.tensors.push({ name: 'view', dataType: 1, dims: [1, 3, 1, 1], aliasOf: 'final' });
    plan.outputs = ['view'];
    plan.attentionGroups.push({
      id: 'group', projections: { q: 'q', k: 'k', p: 'p', pos: 'pos' }, scoreSources: ['attention-score'],
      consumers: [{ node: 'attention', stage: 'self1', heads: 4, output: 'attention-result', sources: ['attention-consumer'] }],
    });
    const originalGroups = structuredClone(plan.attentionGroups);
    const schedule = createZipNormalizationFusions(plan, weights);
    assert.equal(schedule.length, 2);
    assert.equal(schedule[0].op, 'ZipNormalization');
    assert.equal(schedule[1], attention);
    assert.deepEqual(plan.attentionGroups, originalGroups);
    assert.deepEqual(new Set(schedule.flatMap(node => node.sources)),
      new Set(plan.nodes.filter(node => node.kind === 'compute').flatMap(node => node.sources)));
  }
});

test('normalization permits the original input and final output to reuse an activation slot', () => {
  const { plan, weights, tensors } = fixture();
  tensors.get('final')!.slot = tensors.get('x')!.slot;
  assert.equal(createZipNormalizationFusions(plan, weights)[0].op, 'ZipNormalization');
});

test('normalization refuses dynamic parameters whose original storage may be recycled by the final output', () => {
  for (const name of ['epsilon', 'scale', 'bias']) {
    const { plan, weights, tensors } = fixture();
    delete tensors.get(name)!.initializer;
    tensors.get(name)!.slot = tensors.get('final')!.slot;
    const schedule = createZipNormalizationFusions(plan, weights);
    assert.deepEqual(schedule, plan.nodes);
  }
});

test('normalization keeps independent groups and continues after a refused group', () => {
  const { plan, weights } = fixture();
  const second = fixture().plan;
  for (const tensor of second.tensors) tensor.name += '-second';
  for (const node of second.nodes) {
    node.id += 100;
    node.name += '-second';
    node.inputs = node.inputs.map(name => `${name}-second`);
    node.outputs = node.outputs.map(name => `${name}-second`);
    node.sources = node.sources.map(name => `${name}-second`);
  }
  plan.tensors.push(...second.tensors);
  plan.nodes.push(...second.nodes);
  plan.inputs.push('x-second');
  plan.outputs.push('final-second');
  const both = createZipNormalizationFusions(plan, weights);
  assert.deepEqual(both.map(node => node.op), ['ZipNormalization', 'ZipNormalization']);
  assert.deepEqual(both.map(node => node.outputs), [['final'], ['final-second']]);
  assert.deepEqual(new Set(both.flatMap(node => node.sources)), new Set(plan.nodes.flatMap(node => node.sources)));
  plan.outputs.push('mean');
  const partial = createZipNormalizationFusions(plan, weights);
  assert.equal(partial.length, 13);
  assert.deepEqual(partial.slice(0, 12), plan.nodes.slice(0, 12));
  assert.equal(partial[12].name, 'arbitrary-11-second::normalization');
});

const refusals: [string, (data: FusionFixture) => void][] = [
  ['external compute consumer', ({ plan }) => plan.nodes.push({
    id: 30, name: 'external', kind: 'compute', op: 'Identity', inputs: ['mean'], outputs: ['external-out'], attributes: {}, sources: ['external'],
  })],
  ['external alias consumer', ({ plan }) => {
    plan.nodes.push({ id: 30, name: 'alias', kind: 'alias', op: 'Alias', inputs: ['centered'], outputs: ['alias-out'], attributes: {}, sources: ['alias'] });
    plan.tensors.push({ name: 'alias-out', dims: [2, 3, 5, 7], dataType: 1, aliasOf: 'centered' });
  }],
  ['intermediate graph output', ({ plan }) => plan.outputs.push('square')],
  ['aliased intermediate graph output', ({ plan }) => {
    plan.tensors.push({ name: 'first-view', dims: [2, 3, 1, 1], dataType: 1, aliasOf: 'variance' });
    plan.tensors.push({ name: 'second-view', dims: [6], dataType: 1, aliasOf: 'first-view' });
    plan.outputs.push('second-view');
  }],
  ['consumer through a transitive alias', ({ plan }) => {
    plan.tensors.push({ name: 'first-view', dims: [2, 3, 1, 1], dataType: 1, aliasOf: 'variance' });
    plan.tensors.push({ name: 'second-view', dims: [6], dataType: 1, aliasOf: 'first-view' });
    plan.nodes.push({ id: 30, name: 'external', kind: 'compute', op: 'Identity', inputs: ['second-view'], outputs: ['external-out'], attributes: {}, sources: ['external'] });
  }],
  ['wrong reduction axes', ({ plan }) => { plan.nodes[3].attributes.axes = [1, 3]; }],
  ['wrong second reduction axes', ({ plan }) => { plan.nodes[6].attributes.axes = [2]; }],
  ['non-keeping reduction', ({ plan }) => { plan.nodes[6].attributes.keepdims = 0; }],
  ['wrong initializer reduction axes', ({ plan }) => { plan.nodes[3].inputs.push('axis2'); plan.nodes[3].attributes = {}; }],
  ['wrong first slice axis', ({ plan }) => { plan.nodes[0].inputs[3] = 'axis3'; }],
  ['wrong second slice axis', ({ plan }) => { plan.nodes[1].inputs[3] = 'axis2'; }],
  ['wrong slice start', ({ plan }) => { plan.nodes[0].inputs[1] = 'one'; }],
  ['wrong slice end', ({ plan }) => { plan.nodes[1].inputs[2] = 'axis2'; }],
  ['wrong slice step', ({ plan }) => { plan.nodes[1].inputs[4] = 'axis2'; }],
  ['unsafe int64 slice value', ({ weights, tensors }) => {
    new DataView(weights.buffer, weights.byteOffset, weights.byteLength).setBigInt64(tensors.get('axis2')!.initializer!.offset, 9007199254740993n, true);
  }],
  ['out-of-range initializer', ({ tensors }) => { tensors.get('axis2')!.initializer!.offset = 256; }],
  ['truncated initializer', ({ tensors }) => { tensors.get('one')!.initializer!.byteLength = 4; }],
  ['wrong initializer dtype', ({ tensors }) => { tensors.get('axis3')!.dataType = 6; }],
  ['nonconstant slice metadata', ({ tensors }) => { delete tensors.get('axis3')!.initializer; }],
  ['non-FP32 input', ({ tensors }) => { tensors.get('x')!.dataType = 10; }],
  ['non-FP32 intermediate', ({ tensors }) => { tensors.get('centered')!.dataType = 10; }],
  ['non-FP32 epsilon', ({ tensors }) => { tensors.get('epsilon')!.dataType = 10; }],
  ['non-FP32 scale', ({ tensors }) => { tensors.get('scale')!.dataType = 10; }],
  ['non-FP32 bias', ({ tensors }) => { tensors.get('bias')!.dataType = 10; }],
  ['non-FP32 output', ({ tensors }) => { tensors.get('final')!.dataType = 10; }],
  ['rank mismatch', ({ tensors }) => { tensors.get('x')!.dims = [2, 3, 35]; }],
  ['empty dimension', ({ tensors }) => { tensors.get('x')!.dims[2] = 0; }],
  ['noninteger dimension', ({ tensors }) => { tensors.get('x')!.dims[2] = 1.5; }],
  ['index overflow', ({ tensors }) => { tensors.get('x')!.dims = [1, 1, 65536, 65536]; }],
  ['wrong intermediate shape', ({ tensors }) => { tensors.get('mean')!.dims = [2, 3, 5, 1]; }],
  ['wrong final shape', ({ tensors }) => { tensors.get('final')!.dims = [2, 3, 7, 5]; }],
  ['singleton-vector epsilon', ({ tensors }) => { tensors.get('epsilon')!.dims = [1]; }],
  ['channel epsilon', ({ tensors }) => { tensors.get('epsilon')!.dims = [1, 3, 1, 1]; }],
  ['spatially broadcast scale', ({ tensors }) => { tensors.get('scale')!.dims = [7]; }],
  ['batch-dependent bias', ({ tensors }) => { tensors.get('bias')!.dims = [2, 3, 1, 1]; }],
  ['wrong channel count', ({ tensors }) => { tensors.get('scale')!.dims = [1, 4, 1, 1]; }],
  ['disconnected slice', ({ plan }) => { plan.nodes[1].inputs[0] = 'x'; }],
  ['disconnected shift', ({ plan }) => { plan.nodes[2].inputs[1] = 'epsilon'; }],
  ['disconnected centering', ({ plan }) => { plan.nodes[4].inputs[0] = 'x'; }],
  ['not a self multiply', ({ plan }) => { plan.nodes[5].inputs[1] = 'shifted'; }],
  ['disconnected variance', ({ plan }) => { plan.nodes[6].inputs[0] = 'centered'; }],
  ['disconnected sqrt', ({ plan }) => { plan.nodes[8].inputs[0] = 'variance'; }],
  ['disconnected division', ({ plan }) => { plan.nodes[9].inputs[0] = 'shifted'; }],
  ['disconnected affine', ({ plan }) => { plan.nodes[10].inputs[0] = 'centered'; }],
  ['disconnected final addition', ({ plan }) => { plan.nodes[11].inputs[0] = 'divided'; }],
  ['wrong operation', ({ plan }) => { plan.nodes[8].op = 'Reciprocal'; }],
  ['unexpected arithmetic attributes', ({ plan }) => { plan.nodes[9].attributes = { custom: true }; }],
  ['extra output', ({ plan }) => { plan.nodes[3].outputs.push('extra'); }],
  ['interleaved unrelated dispatch', ({ plan }) => plan.nodes.splice(4, 0, {
    id: 30, name: 'unrelated', kind: 'compute', op: 'Identity', inputs: ['x'], outputs: ['unrelated-out'], attributes: {}, sources: ['unrelated'],
  })],
];

for (const [name, change] of refusals) {
  test(`normalization refuses ${name} without modifying the original schedule`, () => {
    const data = fixture();
    change(data);
    const original = structuredClone(data.plan);
    const expected = data.plan.nodes.filter(node => node.kind === 'compute');
    const schedule = createZipNormalizationFusions(data.plan, data.weights);
    assert.deepEqual(schedule, expected);
    assert.ok(schedule.every((node, index) => node === expected[index]));
    assert.deepEqual(data.plan, original);
  });
}
