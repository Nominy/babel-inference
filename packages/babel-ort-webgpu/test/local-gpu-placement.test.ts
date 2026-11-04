import test from 'node:test';
import assert from 'node:assert/strict';
import {
  GpuRunAudit, largestInitializerBytes, validatePlacementPolicy,
  type PlacementNode, type PlacementPolicy
} from '../src/local-gpu-placement';

const sources = { checkpointSha256: 'a'.repeat(64) };
function node(name: string, opType: string, placement: PlacementNode['placement'], dtype = 'float16'): PlacementNode {
  return { name, opType, placement, reason: 'Fixture tensor dependency proof',
    inputs: [{ name: `${name}/input`, dtype, ancestry: placement === 'host-metadata' ? 'metadata' : 'neural-data' }],
    outputs: [{ name: `${name}/output`, dtype, ancestry: placement === 'host-metadata' ? 'metadata' : 'neural-data' }] };
}
function policy(nodes: PlacementNode[]): PlacementPolicy {
  return { schema: 'babel-e2e-tag-gpu-placement-v1', sources,
    graphs: { e2e: { path: 'e2e/e2e-tag.fp16.onnx', sha256: 'c'.repeat(64), nodes } } };
}
function validate(value: unknown): PlacementPolicy {
  return validatePlacementPolicy(value, ['e2e'], 'babel-e2e-tag-gpu-placement-v1');
}
const dispatch = (kernelName: string, kernelType: string) => ({ version: 1, kernelName, kernelType,
  programName: `${kernelType}/shader`, startTime: 100, endTime: 200 });

test('empty, partial, and metadata-only GPU traces cannot certify learned inference', () => {
  const graph = policy([node('shape', 'Shape', 'host-metadata', 'int64'),
    node('embedding', 'Gather', 'gpu'), node('projection', 'MatMul', 'gpu')]).graphs.e2e;
  const audit = new GpuRunAudit(graph);
  assert.throws(() => audit.finish(1), /2 steps not on GPU/);
  audit.observe(dispatch('shape', 'Shape'));
  assert.throws(() => audit.finish(1), /2 steps not on GPU/);
  audit.observe(dispatch('embedding', 'Gather'));
  assert.throws(() => audit.finish(1), /projection/);
  audit.observe(dispatch('projection', 'MatMul'));
  const result = audit.finish(1);
  assert.equal(result.verifiedGpuNodes, 2);
  assert.equal(result.allowedHostMetadataNodes, 1);
  assert.equal(result.gpuPrograms, 2);
  assert.throws(() => new GpuRunAudit(graph).finish(2), /2 steps not on GPU/);
});

test('delayed timestamp readback must complete before inference is certified', async () => {
  const graph = policy([node('embedding', 'Gather', 'gpu'), node('projection', 'MatMul', 'gpu')]).graphs.e2e;
  const audit = new GpuRunAudit(graph);
  audit.observe(dispatch('embedding', 'Gather'));
  let settled = false;
  const pending = audit.finishAfterDispatches(1).then(result => { settled = true; return result; });
  await Promise.resolve();
  assert.equal(settled, false);
  audit.observe(dispatch('projection', 'MatMul'));
  const result = await pending;
  assert.equal(result.requiredGpuNodes, 2);
  assert.equal(result.verifiedGpuNodes, 2);
  const missing = new GpuRunAudit(graph);
  missing.observe(dispatch('embedding', 'Gather'));
  await assert.rejects(missing.finishAfterDispatches(1, 0), /projection/);
  const invalid = new GpuRunAudit(graph);
  const rejected = assert.rejects(invalid.finishAfterDispatches(1), /Invalid GPU dispatch evidence/);
  invalid.observe(dispatch('embedding', 'MatMul'));
  await rejected;
});

test('renamed nodes, wrong operators, and invalid timestamps fail closed', () => {
  const graph = policy([node('projection', 'MatMul', 'gpu')]).graphs.e2e;
  const renamed = new GpuRunAudit(graph);
  renamed.observe(dispatch('fused_projection', 'MatMul'));
  assert.throws(() => renamed.finish(1), /not on GPU/);
  for (const evidence of [dispatch('projection', 'Add'),
    { ...dispatch('projection', 'MatMul'), startTime: 201 },
    { ...dispatch('projection', 'MatMul'), endTime: Number.NaN }]) {
    const audit = new GpuRunAudit(graph);
    audit.observe(evidence);
    audit.observe(dispatch('projection', 'MatMul'));
    assert.throws(() => audit.finish(1), /Invalid GPU dispatch evidence/);
  }
});

test('dtype and dependency proof distinguish metadata Gather from learned embedding Gather', () => {
  const metadata = node('shape_gather', 'Gather', 'host-metadata', 'int64');
  const embedding = node('embedding', 'Gather', 'gpu');
  const valid = policy([metadata, embedding]);
  assert.equal(validate(valid), valid);
  const forged = policy([metadata, { ...embedding, placement: 'host-metadata' }]);
  assert.throws(() => validate(forged), /Unproven host metadata ancestry/);
  const inputForged = policy([embedding, { ...metadata, inputs: [{ name: 'learned_integer_lookup', dtype: 'int64', ancestry: 'model-initializer' }] }]);
  assert.throws(() => validate(inputForged), /Unproven host metadata ancestry/);
});

test('only storage-preserving aliases bypass neural arithmetic dispatch checks', () => {
  const compute = node('projection', 'MatMul', 'gpu');
  validate(policy([compute, node('reshape', 'Reshape', 'tensor-alias'),
    node('same_type', 'Cast', 'tensor-alias')]));
  assert.throws(() => validate(policy([compute, node('fake_alias', 'Add', 'tensor-alias')])), /Non-alias/);
  const cast = node('precision_change', 'Cast', 'tensor-alias');
  cast.outputs[0].dtype = 'float32';
  assert.throws(() => validate(policy([compute, cast])), /Non-alias/);
});

test('unknown or quantized neural operators and unsupported policy schemas are rejected before session creation', () => {
  assert.throws(() => validate(policy([node('neural', 'UnsupportedNeuralOp', 'gpu')])), /Unsupported WebGPU neural operator/);
  assert.throws(() => validate(policy([node('quantized', 'MatMulNBits', 'gpu')])), /Unsupported WebGPU neural operator/);
  assert.throws(() => validate({ ...policy([node('projection', 'MatMul', 'gpu')]), schema: 'babel-ensemble-gpu-placement-v1' }), /policy schema/);
  const twoGraphs = policy([node('projection', 'MatMul', 'gpu')]);
  assert.throws(() => validate({ ...twoGraphs, graphs: { ...twoGraphs.graphs, extra: twoGraphs.graphs.e2e } }), /missing or unexpected graph/);
});

test('checkpoint and graph hashes are optional informational metadata, not placement admission', () => {
  const original = policy([node('projection', 'MatMul', 'gpu')]);
  for (const sources of [undefined, {}, { checkpointSha256: 'different' }]) {
    for (const sha256 of [undefined, 'different']) {
      const changed = { ...original, sources, graphs: { e2e: { ...original.graphs.e2e, sha256 } } };
      assert.equal(validate(changed), changed);
    }
  }
});

test('the largest statically shaped model initializer bounds the required WebGPU binding size', () => {
  const projection = node('projection', 'MatMul', 'gpu');
  projection.inputs.push({ name: 'weight', dtype: 'float16', ancestry: 'model-initializer', shape: [768, 1024] },
    { name: 'bias', dtype: 'float', ancestry: 'model-initializer', shape: [1024] });
  assert.equal(largestInitializerBytes(policy([projection]).graphs.e2e), 768 * 1024 * 2);
  const dynamic = node('dynamic', 'MatMul', 'gpu');
  dynamic.inputs.push({ name: 'weight', dtype: 'float16', ancestry: 'model-initializer', shape: ['N', 4] });
  assert.throws(() => largestInitializerBytes(policy([dynamic]).graphs.e2e), /static dtype\/shape/);
  assert.throws(() => largestInitializerBytes(policy([node('projection', 'MatMul', 'gpu')]).graphs.e2e), /no model initializers/);
});


test('a run fetching only some outputs must dispatch exactly the GPU nodes those outputs depend on', () => {
  // encoder -> {ctc head -> log_probs, connector -> audio_embeddings}; tensors chain through node outputs.
  const link = (target: PlacementNode, source: PlacementNode) => { target.inputs = [{ ...source.outputs[0]! }]; return target; };
  const encoder = node('encoder', 'MatMul', 'gpu');
  const head = link(node('head', 'MatMul', 'gpu'), encoder), softmax = link(node('log_softmax', 'Softmax', 'gpu'), head);
  const connector = link(node('connector', 'Gemm', 'gpu'), encoder);
  const graph = validate(policy([encoder, head, softmax, connector])).graphs.e2e;
  const lane = new GpuRunAudit(graph, ['log_softmax/output']);
  assert.equal(lane.requiredGpuNodes, 3);
  for (const [name, op] of [['encoder', 'MatMul'], ['head', 'MatMul']] as const) lane.observe(dispatch(name, op));
  assert.throws(() => lane.finish(1), /log_softmax/);
  lane.observe(dispatch('log_softmax', 'Softmax'));
  assert.equal(lane.finish(1).verifiedGpuNodes, 3);
  const row = new GpuRunAudit(graph, ['connector/output']);
  row.observe(dispatch('encoder', 'MatMul')); row.observe(dispatch('connector', 'Gemm'));
  assert.deepEqual([row.finish(1).requiredGpuNodes, row.finish(1).verifiedGpuNodes], [2, 2]);
  // Runs fetching every output (CTC text) keep the whole graph's requirement; unknown outputs fail closed.
  assert.equal(new GpuRunAudit(graph).requiredGpuNodes, 4);
  assert.throws(() => new GpuRunAudit(graph, ['missing/output']), /produces no fetched output missing\/output/);
});
