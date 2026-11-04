import type { ZipGpuNode, ZipWebGpuPlan } from './zipenhancer-webgpu-plan';

/** Consume a validated compute schedule without changing its source plan or storage lifetimes. */
export function createZipPreluFusions(
  plan: ZipWebGpuPlan,
  weights: Uint8Array,
  schedule: readonly ZipGpuNode[] = plan.nodes.filter(node => node.kind === 'compute'),
): ZipGpuNode[] {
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
  const consumers = new Map<string, Set<number>>();
  const written = new Set<string>();
  for (const node of [...plan.nodes, ...schedule]) {
    for (const input of node.inputs) {
      const root = rootOf(input);
      let uses = consumers.get(root);
      if (!uses) consumers.set(root, uses = new Set());
      uses.add(node.id);
    }
    for (const output of node.outputs) written.add(rootOf(output));
  }
  const graphOutputs = new Set(plan.outputs.map(rootOf));
  const graphInputs = new Set(plan.inputs.map(rootOf));
  const aliased = new Set(plan.tensors.filter(tensor => tensor.aliasOf !== undefined).map(tensor => rootOf(tensor.name)));
  const shapeIs = (name: string, dims: readonly number[], dataType = 1): boolean => {
    const tensor = tensors.get(name);
    return tensor?.dataType === dataType && tensor.dims.length === dims.length
      && tensor.dims.every((value, index) => value === dims[index]);
  };
  const immutableFloat = (name: string): boolean => {
    const tensor = tensors.get(name);
    const init = tensor?.initializer;
    if (!tensor || tensor.dataType !== 1 || tensor.aliasOf !== undefined || !init
      || written.has(rootOf(name)) || graphInputs.has(rootOf(name))) return false;
    const elements = tensor.dims.reduce((size, dim) => size * dim, 1);
    return Number.isSafeInteger(init.offset) && init.offset >= 0 && init.byteLength === elements * 4
      && init.offset <= weights.byteLength - init.byteLength;
  };
  const inputsAre = (node: ZipGpuNode, inputs: readonly string[]): boolean =>
    node.inputs.length === inputs.length && node.inputs.every((input, index) => input === inputs[index]);
  const result: ZipGpuNode[] = [];
  for (let index = 0; index < schedule.length;) {
    const group = schedule.slice(index, index + 3);
    if (!['Greater', 'Mul', 'Where'].every((op, offset) => group[offset]?.op === op
      && group[offset].kind === 'compute' && group[offset].outputs.length === 1
      && Object.keys(group[offset].attributes).length === 0)) {
      result.push(schedule[index++]);
      continue;
    }
    const [greater, mul, where] = group;
    const x = greater.inputs[0];
    const zero = greater.inputs[1];
    const slope = mul.inputs[1];
    const dims = tensors.get(x)?.dims;
    let matches = dims !== undefined && dims.length === 4
      && dims.every(dim => Number.isSafeInteger(dim) && dim > 0)
      && dims.reduce((size, dim) => size * dim, 1) <= 0xffff_ffff;
    if (matches && dims) {
      matches = shapeIs(x, dims) && inputsAre(greater, [x, zero])
        && shapeIs(zero, []) && immutableFloat(zero)
        && bytes.getFloat32(tensors.get(zero)!.initializer!.offset, true) === 0
        && inputsAre(mul, [x, slope]) && immutableFloat(slope)
        && (shapeIs(slope, []) || shapeIs(slope, [dims[1], 1, 1]) || shapeIs(slope, [1, dims[1], 1, 1]))
        && inputsAre(where, [greater.outputs[0], x, mul.outputs[0]])
        && shapeIs(greater.outputs[0], dims, 9) && shapeIs(mul.outputs[0], dims)
        && shapeIs(where.outputs[0], dims)
        && group.every(node => {
          const tensor = tensors.get(node.outputs[0]);
          return tensor !== undefined && tensor.initializer === undefined && tensor.aliasOf === undefined;
        });
    }
    if (matches) {
      const intermediateRoots = new Set([rootOf(greater.outputs[0]), rootOf(mul.outputs[0])]);
      const members = new Set(group.map(node => node.id));
      const final = tensors.get(where.outputs[0])!;
      const slopeTensor = tensors.get(slope)!;
      matches = [x, zero, slope, where.outputs[0]].every(name => !intermediateRoots.has(rootOf(name)))
        && [...intermediateRoots].every(root => !graphOutputs.has(root) && !aliased.has(root)
          && [...(consumers.get(root) ?? [])].every(id => members.has(id)))
        && rootOf(where.outputs[0]) !== rootOf(slope)
        && (final.slot === undefined || slopeTensor.slot === undefined || final.slot !== slopeTensor.slot);
    }
    if (!matches) {
      result.push(schedule[index++]);
      continue;
    }
    const normalized = result[result.length - 1];
    if (normalized?.op === 'ZipNormalization' && normalized.inputs.length === 4
      && normalized.outputs.length === 1 && normalized.outputs[0] === x
      && !graphOutputs.has(rootOf(x)) && !aliased.has(rootOf(x))
      && [...(consumers.get(rootOf(x)) ?? [])].every(id => group.some(node => node.id === id))) {
      // The normalized value is private to this activation. Keep it in the final
      // affine dispatch instead of materializing and reading it back on the GPU.
      result.pop();
      result.push({
        id: where.id, name: `${normalized.name}::prelu`, kind: 'compute', op: 'ZipNormalizationPrelu',
        inputs: [...normalized.inputs, slope], outputs: [...where.outputs], attributes: {},
        sources: [...new Set([...normalized.sources, ...group.flatMap(node => node.sources)])],
      });
    } else {
      result.push({
        id: where.id, name: `${where.name}::prelu`, kind: 'compute', op: 'ZipPrelu',
        inputs: [x, slope], outputs: [...where.outputs], attributes: {},
        sources: [...new Set(group.flatMap(node => node.sources))],
      });
    }
    index += 3;
  }
  return result;
}
