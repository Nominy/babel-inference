// ORT 1.29's public WebGPU profiler reports dispatched GPU programs, not CPU kernels.
// Source node names and disabled graph optimizations make missing neural dispatches
// a rejection, rather than an unobservable/accepted CPU fallback.
export interface PlacementTensor { name: string; dtype: string; ancestry: string; shape?: Array<number | string | null> | null }
export interface PlacementNode {
  name: string;
  opType: string;
  placement: 'gpu' | 'host-metadata' | 'tensor-alias' | 'constant';
  inputs: PlacementTensor[];
  outputs: PlacementTensor[];
  reason: string;
}
export interface PlacementGraph { path: string; sha256?: string; nodes: PlacementNode[] }
export interface PlacementPolicy {
  schema: 'babel-e2e-tag-gpu-placement-v1';
  sources?: Record<string, string>;
  graphs: Record<string, PlacementGraph>;
}
export interface GpuDispatch {
  version: number;
  kernelName: string;
  kernelType: string;
  programName: string;
  startTime: number;
  endTime: number;
}
export interface GraphPlacementDiagnostic {
  readonly path: string;
  readonly sha256?: string;
  readonly verifiedRuns: number;
  readonly requiredGpuNodes: number;
  readonly verifiedGpuNodes: number;
  readonly gpuPrograms: number;
  readonly allowedHostMetadataNodes: number;
  readonly storageAliasNodes: number;
  readonly constantNodes: number;
}
/** Mathematical session choices only; output residency and profiling remain per-run. */
export const LOCAL_NEURAL_SESSION_POLICY = Object.freeze({
  executionProviders: Object.freeze([Object.freeze({ name: 'webgpu' as const, preferredLayout: 'NCHW' as const })]),
  graphOptimizationLevel: 'disabled' as const
});

// Deliberately conservative preflight for this model family, pinned to ORT 1.29
// lib/wasm/jsep/webgpu/op-resolve-rules.ts. Unknown compute operators fail closed.
const GPU_OPS: Record<string, true> = {
  Abs: true, Add: true, ArgMax: true, ArgMin: true, AveragePool: true, BatchNormalization: true, Cast: true,
  Ceil: true, Clip: true, Concat: true, Conv: true, ConvTranspose: true, Cos: true, Div: true, Einsum: true,
  Elu: true, Equal: true, Erf: true, Exp: true, Expand: true, Floor: true, Gather: true, GatherElements: true,
  GatherND: true, Gelu: true, Gemm: true, GlobalAveragePool: true, GlobalMaxPool: true, Greater: true,
  GreaterOrEqual: true, InstanceNormalization: true, LayerNormalization: true, LeakyRelu: true,
  Less: true, LessOrEqual: true, Log: true, MatMul: true, MaxPool: true, Mul: true, Neg: true, Not: true, Pad: true,
  Pow: true, Range: true, Reciprocal: true, ReduceMin: true, ReduceMean: true, ReduceMax: true,
  ReduceSum: true, ReduceProd: true, ReduceL1: true, ReduceL2: true, ReduceLogSum: true,
  ReduceLogSumExp: true, ReduceSumSquare: true, Relu: true, Resize: true, Sigmoid: true, Sin: true,
  Slice: true, Split: true, Sqrt: true, Softmax: true, Sub: true, Tan: true, Tanh: true, Tile: true, Transpose: true, Where: true
};
const ALIAS_OPS: Record<string, true> = { Identity: true, Reshape: true, Flatten: true, Squeeze: true, Unsqueeze: true };
const DTYPE_BYTES: Record<string, number> = {
  bool: 1, int8: 1, uint8: 1, float16: 2, bfloat16: 2, int16: 2, uint16: 2,
  float: 4, float32: 4, int32: 4, uint32: 4, double: 8, int64: 8, uint64: 8
};

export function validatePlacementPolicy(value: unknown,
  graphNames: readonly string[], schema: PlacementPolicy['schema']): PlacementPolicy {
  const policy = value as PlacementPolicy | null;
  if (!policy || policy.schema !== schema) {
    throw new Error('Unsupported GPU placement policy schema.');
  }
  if (!policy.graphs || Object.keys(policy.graphs).length !== graphNames.length) {
    throw new Error('GPU placement policy has a missing or unexpected graph.');
  }
  for (const key of graphNames) {
    const graph = policy.graphs?.[key];
    if (!graph || typeof graph.path !== 'string' ||
      !Array.isArray(graph.nodes) || !graph.nodes.length) throw new Error(`Invalid ${key} GPU placement graph.`);
    const names = new Set<string>();
    let required = 0;
    for (const node of graph.nodes) {
      if (!node || typeof node.name !== 'string' || !node.name || names.has(node.name) ||
        typeof node.opType !== 'string' || !Array.isArray(node.inputs) || !Array.isArray(node.outputs) ||
        !node.outputs.length || typeof node.reason !== 'string' || !node.reason ||
        [...node.inputs, ...node.outputs].some((tensor) => !tensor || typeof tensor.name !== 'string' ||
          !tensor.name || typeof tensor.dtype !== 'string' || typeof tensor.ancestry !== 'string')) {
        throw new Error(`Invalid or duplicate placement node in ${graph.path}.`);
      }
      names.add(node.name);
      if (node.placement === 'gpu') {
        if (!Object.hasOwn(GPU_OPS, node.opType)) {
          throw new Error(`Unsupported WebGPU neural operator ${node.opType} (${node.name}); no CPU fallback.`);
        }
        if (node.outputs.some((tensor) => tensor.dtype === 'unknown')) throw new Error(`Unproven tensor dtype at ${node.name}.`);
        required += 1;
      } else if (node.placement === 'tensor-alias') {
        const sameTypeCast = node.opType === 'Cast' && node.inputs.length === 1 && node.outputs.length === 1 &&
          node.inputs[0].dtype !== 'unknown' && node.inputs[0].dtype === node.outputs[0].dtype;
        if (!Object.hasOwn(ALIAS_OPS, node.opType) && !sameTypeCast) throw new Error(`Non-alias operator ${node.name} cannot bypass the GPU compute audit.`);
      } else if (node.placement === 'constant') {
        if (node.opType !== 'Constant') throw new Error(`Nonconstant operator ${node.name} cannot bypass the GPU compute audit.`);
      } else if (node.placement === 'host-metadata') {
        if (node.outputs.some((tensor) => tensor.ancestry !== 'metadata') ||
          !['Shape', 'Size'].includes(node.opType) && node.inputs.some((tensor) => !['metadata', 'constant'].includes(tensor.ancestry))) {
          throw new Error(`Unproven host metadata ancestry at ${node.name}; neural tensor values require GPU dispatch.`);
        }
      } else {
        throw new Error(`Unrecognized placement at ${node.name}.`);
      }
    }
    if (!required) throw new Error(`${graph.path} has no required neural GPU dispatches.`);
    placementPlan(graph);
    for (const node of graph.nodes) {
      for (const tensor of [...node.inputs, ...node.outputs]) Object.freeze(tensor);
      Object.freeze(node.inputs); Object.freeze(node.outputs); Object.freeze(node);
    }
    Object.freeze(graph.nodes); Object.freeze(graph);
  }
  return policy;
}

/** Largest single model weight a WebGPU device must bind, from the policy's statically shaped initializers. */
export function largestInitializerBytes(graph: PlacementGraph): number {
  let largest = 0;
  for (const node of graph.nodes) {
    for (const tensor of node.inputs) {
      if (tensor.ancestry !== 'model-initializer') continue;
      const width = DTYPE_BYTES[tensor.dtype];
      if (!width || !Array.isArray(tensor.shape) || tensor.shape.some(dim => !Number.isSafeInteger(dim) || (dim as number) < 0)) {
        throw new Error(`Placement policy lacks a static dtype/shape for initializer ${tensor.name}.`);
      }
      largest = Math.max(largest, (tensor.shape as number[]).reduce((product, dim) => product * dim, width));
    }
  }
  if (!largest) throw new Error(`${graph.path} declares no model initializers.`);
  return largest;
}


interface PlacementPlan {
  readonly required: ReadonlyMap<string, PlacementNode>;
  readonly allowedHostMetadataNodes: number;
  readonly storageAliasNodes: number;
  readonly constantNodes: number;
}
// Validated graphs are immutable; derive their audit metadata once, not per dispatch audit.
const placementPlans = new WeakMap<PlacementGraph, PlacementPlan>();
function placementPlan(graph: PlacementGraph): PlacementPlan {
  let plan = placementPlans.get(graph);
  if (!plan) {
    const count = (placement: PlacementNode['placement']) => graph.nodes.filter((node) => node.placement === placement).length;
    plan = Object.freeze({ required: new Map(graph.nodes.filter((node) => node.placement === 'gpu').map((node) => [node.name, node])),
      allowedHostMetadataNodes: count('host-metadata'), storageAliasNodes: count('tensor-alias'), constantNodes: count('constant') });
    placementPlans.set(graph, plan);
  }
  return plan;
}
// Runs that fetch only some graph outputs need only the GPU nodes those outputs depend on: ORT executes the nodes
// required for the requested fetches. Each fetch set's required subset is derived once per validated graph.
const fetchPlans = new WeakMap<PlacementGraph, Map<string, ReadonlyMap<string, PlacementNode>>>();
function requiredForFetches(graph: PlacementGraph, fetches: readonly string[]): ReadonlyMap<string, PlacementNode> {
  const key = JSON.stringify([...fetches].sort());
  let plans = fetchPlans.get(graph);
  if (!plans) { plans = new Map(); fetchPlans.set(graph, plans); }
  let required = plans.get(key);
  if (!required) {
    const producer = new Map<string, PlacementNode>();
    for (const node of graph.nodes) for (const tensor of node.outputs) producer.set(tensor.name, node);
    const missing = fetches.filter(name => !producer.has(name));
    if (missing.length) throw new Error(`${graph.path} placement policy produces no fetched output ${missing.join(', ')}.`);
    const visited = new Set<PlacementNode>(), pending = fetches.map(name => producer.get(name)!);
    while (pending.length) {
      const node = pending.pop()!;
      if (visited.has(node)) continue;
      visited.add(node);
      for (const tensor of node.inputs) { const parent = producer.get(tensor.name); if (parent && !visited.has(parent)) pending.push(parent); }
    }
    required = new Map(graph.nodes.filter(node => node.placement === 'gpu' && visited.has(node)).map(node => [node.name, node]));
    plans.set(key, required);
  }
  return required;
}

export class GpuRunAudit {
  private readonly plan: PlacementPlan;
  private readonly required: ReadonlyMap<string, PlacementNode>;
  private readonly observed = new Set<string>();
  private programs = 0;
  private error: Error | null = null;
  private notifyDispatch: (() => void) | null = null;

  /** `fetches`: the run's requested outputs when they are a strict subset of the session outputs; every GPU node an
   * output depends on must still dispatch. Runs fetching every output keep the whole graph's required set. */
  constructor(private readonly graph: PlacementGraph, fetches?: readonly string[]) {
    this.plan = placementPlan(graph);
    this.required = fetches ? requiredForFetches(graph, fetches) : this.plan.required;
  }

  get verifiedGpuNodes(): number { return this.observed.size; }
  get requiredGpuNodes(): number { return this.required.size; }

  observe(data: GpuDispatch): void {
    const node = this.required.get(data.kernelName);
    if (!node) return;
    if (data.version !== 1 || data.kernelType !== node.opType || !data.programName ||
      !Number.isSafeInteger(data.startTime) || !Number.isSafeInteger(data.endTime) ||
      data.endTime < data.startTime) {
      this.error = new Error(`Invalid GPU dispatch evidence for ${node.name}.`);
      this.notifyDispatch?.();
      return;
    }
    this.observed.add(node.name);
    this.programs += 1;
    this.notifyDispatch?.();
  }

  async finishAfterDispatches(verifiedRuns: number, timeoutMs = 5000): Promise<GraphPlacementDiagnostic> {
    // ORT submits timestamp-buffer mapAsync callbacks separately from queue completion.
    // Keep this run's observer installed until every required dispatch is read back.
    if (!this.error && this.observed.size !== this.required.size) {
      const { promise, resolve } = Promise.withResolvers<void>();
      const timeout = setTimeout(resolve, timeoutMs);
      this.notifyDispatch = () => {
        if (this.error || this.observed.size === this.required.size) resolve();
      };
      try { await promise; }
      finally { clearTimeout(timeout); this.notifyDispatch = null; }
    }
    return this.finish(verifiedRuns);
  }

  finish(verifiedRuns: number): GraphPlacementDiagnostic {
    if (this.error) throw this.error;
    const missing = [...this.required.keys()].filter((name) => !this.observed.has(name));
    if (missing.length) throw new Error(`This GPU couldn’t fully run local models. Use Remote GPU instead. (${this.graph.path}: ${missing.length} steps not on GPU: ${missing.slice(0, 8).join(', ')})`);
    return Object.freeze({ path: this.graph.path, sha256: this.graph.sha256, verifiedRuns,
      requiredGpuNodes: this.required.size, verifiedGpuNodes: this.observed.size, gpuPrograms: this.programs,
      allowedHostMetadataNodes: this.plan.allowedHostMetadataNodes,
      storageAliasNodes: this.plan.storageAliasNodes, constantNodes: this.plan.constantNodes });
  }
}
