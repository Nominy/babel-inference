import type { ZipGpuNode, ZipWebGpuPlan } from './zipenhancer-webgpu-plan';

const NORMALIZATION_OPS = [
  'Slice', 'Slice', 'Sub', 'ReduceMean', 'Sub', 'Mul',
  'ReduceMean', 'Add', 'Sqrt', 'Div', 'Mul', 'Add',
] as const;

function sameNumbers(actual: readonly number[], expected: readonly number[]): boolean {
  return actual.length === expected.length && actual.every((value, index) => value === expected[index]);
}

/** Derive dispatch groups only after the caller has validated the unmodified source plan. */
export function createZipNormalizationFusions(plan: ZipWebGpuPlan, weights: Uint8Array): ZipGpuNode[] {
  const nodes = plan.nodes.filter(node => node.kind === 'compute');
  const tensors = new Map(plan.tensors.map(tensor => [tensor.name, tensor]));
  const bytes = new DataView(weights.buffer, weights.byteOffset, weights.byteLength);
  const roots = new Map<string, string>();
  const rootOf = (name: string): string => {
    const known = roots.get(name);
    if (known !== undefined) return known;
    const alias = tensors.get(name)?.aliasOf;
    const root = alias === undefined ? name : rootOf(alias);
    roots.set(name, root);
    return root;
  };
  // Include alias operations, not just dispatches: their views must remain available too.
  const consumers = new Map<string, Set<ZipGpuNode>>();
  for (const node of plan.nodes) {
    for (const input of node.inputs) {
      if (!input) continue;
      const root = rootOf(input);
      let uses = consumers.get(root);
      if (!uses) consumers.set(root, uses = new Set());
      uses.add(node);
    }
  }
  const graphOutputs = new Set(plan.outputs.map(rootOf));

  const floatShape = (name: string, dims: readonly number[]): boolean => {
    const tensor = tensors.get(name);
    return tensor?.dataType === 1 && sameNumbers(tensor.dims, dims);
  };
  const int64Equals = (name: string, values: readonly number[]): boolean => {
    const tensor = tensors.get(name);
    const initializer = tensor?.initializer;
    if (tensor?.dataType !== 7 || !sameNumbers(tensor.dims, [values.length]) || !initializer) return false;
    const { offset, byteLength } = initializer;
    if (!Number.isSafeInteger(offset) || offset < 0 || byteLength !== values.length * 8
      || offset > weights.byteLength - byteLength) return false;
    // Compare as bigint, never round an unsafe int64 through Number. DataView also
    // handles a weights subarray whose byteOffset is not aligned to eight bytes.
    return values.every((value, index) => bytes.getBigInt64(offset + index * 8, true) === BigInt(value));
  };
  const sliceMatches = (node: ZipGpuNode, input: string, axis: number): boolean =>
    node.inputs.length === 5 && node.inputs[0] === input
    && Object.keys(node.attributes).length === 0
    && int64Equals(node.inputs[1], [0]) && int64Equals(node.inputs[2], [1])
    && int64Equals(node.inputs[3], [axis]) && int64Equals(node.inputs[4], [1]);
  const reduceMatches = (node: ZipGpuNode, input: string): boolean => {
    if (node.inputs[0] !== input || (node.attributes.keepdims ?? 1) !== 1
      || Object.keys(node.attributes).some(key => !['axes', 'keepdims', 'noop_with_empty_axes'].includes(key))
      || ![0, 1].includes((node.attributes.noop_with_empty_axes ?? 0) as number)) return false;
    if (node.inputs.length === 2 && node.attributes.axes === undefined) {
      return int64Equals(node.inputs[1], [2, 3]);
    }
    return node.inputs.length === 1 && Array.isArray(node.attributes.axes)
      && sameNumbers(node.attributes.axes, [2, 3]);
  };
  const inputsMatch = (node: ZipGpuNode, inputs: readonly string[]): boolean =>
    Object.keys(node.attributes).length === 0 && node.inputs.length === inputs.length
    && node.inputs.every((input, index) => input === inputs[index]);
  const affineShape = (name: string, channels: number): boolean =>
    floatShape(name, []) || floatShape(name, [1, channels, 1, 1]);

  const schedule: ZipGpuNode[] = [];
  for (let index = 0; index < nodes.length;) {
    // Do not move work across an unrelated dispatch: the validated plan's slot
    // lifetimes describe the original schedule, not a graph-wide rescheduling.
    if (!NORMALIZATION_OPS.every((op, offset) => nodes[index + offset]?.op === op
      && nodes[index + offset].outputs.length === 1)) {
      schedule.push(nodes[index++]);
      continue;
    }
    const group = nodes.slice(index, index + NORMALIZATION_OPS.length);
    const [row, anchor, shifted, mean, centered, square, variance, stabilized, sqrt, divided, scaled, final] = group;
    const x = row.inputs[0];
    const dims = tensors.get(x)?.dims;
    const epsilon = stabilized.inputs[1];
    const scale = scaled.inputs[1];
    const bias = final.inputs[1];
    let matches = dims !== undefined && dims.length === 4
      && dims.every(dim => Number.isSafeInteger(dim) && dim > 0)
      && dims.reduce((size, dim) => size * dim, 1) <= 0xffff_ffff;
    if (matches && dims) {
      const [batch, channels, , width] = dims;
      const reduced = [batch, channels, 1, 1];
      matches = floatShape(x, dims)
        // Dynamic affine/epsilon storage can expire before the original final Add
        // and share its slot. Keep those schedules unfused instead of extending
        // their live ranges into the fused affine dispatch.
        && [epsilon, scale, bias].every(name => tensors.get(name)?.initializer !== undefined)
        && group.every(node => {
          const tensor = tensors.get(node.outputs[0]);
          return tensor !== undefined && tensor.initializer === undefined && tensor.aliasOf === undefined;
        })
        && sliceMatches(row, x, 2) && floatShape(row.outputs[0], [batch, channels, 1, width])
        && sliceMatches(anchor, row.outputs[0], 3) && floatShape(anchor.outputs[0], reduced)
        && inputsMatch(shifted, [x, anchor.outputs[0]]) && floatShape(shifted.outputs[0], dims)
        && reduceMatches(mean, shifted.outputs[0]) && floatShape(mean.outputs[0], reduced)
        && inputsMatch(centered, [shifted.outputs[0], mean.outputs[0]]) && floatShape(centered.outputs[0], dims)
        && inputsMatch(square, [centered.outputs[0], centered.outputs[0]]) && floatShape(square.outputs[0], dims)
        && reduceMatches(variance, square.outputs[0]) && floatShape(variance.outputs[0], reduced)
        && inputsMatch(stabilized, [variance.outputs[0], epsilon]) && floatShape(epsilon, [])
        && floatShape(stabilized.outputs[0], reduced)
        && inputsMatch(sqrt, [stabilized.outputs[0]]) && floatShape(sqrt.outputs[0], reduced)
        && inputsMatch(divided, [centered.outputs[0], sqrt.outputs[0]]) && floatShape(divided.outputs[0], dims)
        && inputsMatch(scaled, [divided.outputs[0], scale]) && affineShape(scale, channels)
        && floatShape(scaled.outputs[0], dims)
        && inputsMatch(final, [scaled.outputs[0], bias]) && affineShape(bias, channels)
        && floatShape(final.outputs[0], dims);
    }
    if (matches) {
      const members = new Set(group);
      const intermediates = new Set(group.slice(0, -1).map(node => rootOf(node.outputs[0])));
      matches = [x, epsilon, scale, bias].every(name => !intermediates.has(rootOf(name)))
        && [...intermediates].every(name => !graphOutputs.has(name)
          && [...(consumers.get(name) ?? [])].every(consumer => members.has(consumer)));
    }
    if (!matches) {
      schedule.push(nodes[index++]);
      continue;
    }
    schedule.push({
      id: final.id,
      name: `${final.name}::normalization`,
      kind: 'compute',
      op: 'ZipNormalization',
      inputs: [x, epsilon, scale, bias],
      outputs: [...final.outputs],
      attributes: {},
      sources: [...new Set(group.flatMap(node => node.sources))],
    });
    index += group.length;
  }
  return schedule;
}
