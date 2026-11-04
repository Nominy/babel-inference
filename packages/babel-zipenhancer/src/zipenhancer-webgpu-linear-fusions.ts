import type { ZipGpuNode, ZipWebGpuPlan } from './zipenhancer-webgpu-plan';

const positiveShape = (dims: readonly number[]): boolean =>
  dims.every(dimension => Number.isSafeInteger(dimension) && dimension > 0 && dimension <= 0x7fff_ffff)
  && dims.reduce((size, dimension) => size * dimension, 1) <= 0x7fff_ffff;

/** Consume an already validated, optionally normalization-fused compute schedule. */
export function createZipLinearFusions(
  plan: ZipWebGpuPlan,
  schedule: readonly ZipGpuNode[] = plan.nodes.filter(node => node.kind === 'compute'),
): ZipGpuNode[] {
  const tensors = new Map(plan.tensors.map(tensor => [tensor.name, tensor]));
  const roots = new Map<string, string>();
  const rootOf = (name: string): string => {
    const cached = roots.get(name);
    if (cached !== undefined) return cached;
    const alias = tensors.get(name)?.aliasOf;
    const root = alias === undefined ? name : rootOf(alias);
    roots.set(name, root);
    return root;
  };
  const storageAliases = (a: string, b: string): boolean => {
    const ar = rootOf(a), br = rootOf(b);
    const slot = tensors.get(ar)?.slot;
    return ar === br || (slot !== undefined && slot === tensors.get(br)?.slot);
  };
  const consumers = new Map<string, Set<number>>();
  for (const node of [...plan.nodes, ...schedule]) {
    for (const input of node.inputs) {
      if (!input) continue;
      const root = rootOf(input);
      let uses = consumers.get(root);
      if (!uses) consumers.set(root, uses = new Set());
      uses.add(node.id);
    }
  }
  const graphOutputs = new Set(plan.outputs.map(rootOf));
  const aliasRoots = new Set(plan.tensors.filter(tensor => tensor.aliasOf !== undefined).map(tensor => rootOf(tensor.name)));
  const originalOrder = new Map(plan.nodes.filter(node => node.kind === 'compute').map((node, index) => [node.id, index]));
  const result: ZipGpuNode[] = [];
  for (let index = 0; index < schedule.length;) {
    const matmul = schedule[index], add = schedule[index + 1];
    if (matmul.kind !== 'compute' || matmul.op !== 'MatMul' || matmul.inputs.length !== 2 || matmul.outputs.length !== 1
      || !add || add.kind !== 'compute' || add.op !== 'Add' || add.inputs.length !== 2 || add.outputs.length !== 1
      || Object.keys(matmul.attributes).length !== 0 || Object.keys(add.attributes).length !== 0
      || originalOrder.get(matmul.id) === undefined || originalOrder.get(add.id) !== originalOrder.get(matmul.id)! + 1) {
      result.push(schedule[index++]);
      continue;
    }
    const intermediate = matmul.outputs[0];
    const biasName = add.inputs[0] === intermediate ? add.inputs[1] : add.inputs[1] === intermediate ? add.inputs[0] : '';
    const [a, b] = matmul.inputs.map(name => tensors.get(name));
    const bias = tensors.get(biasName), middle = tensors.get(intermediate), output = tensors.get(add.outputs[0]);
    let matches = a !== undefined && b !== undefined && bias !== undefined && middle !== undefined && output !== undefined;
    if (matches && a && b && bias && middle && output) {
      const k = a.dims[a.dims.length - 1], n = b.dims[1];
      const expected = [...a.dims.slice(0, -1), n];
      matches = [a, b, bias, middle, output].every(tensor => tensor.dataType === 1 && positiveShape(tensor.dims))
        && (a.dims.length === 2 || a.dims.length === 3) && b.dims.length === 2 && b.dims[0] === k
        && (n >= 8 || k >= 8)
        && b.initializer !== undefined && b.aliasOf === undefined
        && bias.initializer !== undefined && bias.aliasOf === undefined
        && bias.dims.length >= 1 && bias.dims.length <= expected.length
        && bias.dims[bias.dims.length - 1] === n && bias.dims.slice(0, -1).every(dimension => dimension === 1)
        && [middle, output].every(tensor => tensor.dims.length === expected.length
          && tensor.dims.every((dimension, axis) => dimension === expected[axis]))
        && middle.initializer === undefined && middle.aliasOf === undefined
        && output.initializer === undefined && output.aliasOf === undefined
        && !graphOutputs.has(rootOf(intermediate)) && !aliasRoots.has(rootOf(intermediate))
        && [...(consumers.get(rootOf(intermediate)) ?? [])].every(id => id === add.id)
        && [...matmul.inputs, biasName].every(name => !storageAliases(add.outputs[0], name));
    }
    if (!matches) {
      result.push(schedule[index++]);
      continue;
    }
    result.push({
      id: add.id, name: `${add.name}::linear`, kind: 'compute', op: 'ZipLinear',
      inputs: [...matmul.inputs, biasName], outputs: [...add.outputs], attributes: {},
      sources: [...new Set([...matmul.sources, ...add.sources])],
    });
    index += 2;
  }
  return result;
}
