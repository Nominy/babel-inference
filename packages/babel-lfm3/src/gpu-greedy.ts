/// <reference types="@webgpu/types" />

const WORKGROUP_SIZE = 256;
const MAX_WORKGROUPS = 256;
const NO_TOKEN = 0xffffffff;
/** Per-row token slot: storage binding offsets must be 256-byte aligned. */
const TOKEN_STRIDE = 256;

// Compare the stored IEEE-754 words, not shader floats: implementations may flush
// subnormals or canonicalize NaNs. ±0 compare equal, every NaN beats every number,
// and the lowest unsuppressed index breaks all ties (including different NaNs).
const SHADER = /* wgsl */ `
struct Candidate { bits: u32, index: u32 }
@group(0) @binding(0) var<storage, read> logits: array<u32>;
@group(0) @binding(1) var<storage, read> suppressed: array<u32>;
@group(0) @binding(2) var<storage, read_write> partials: array<Candidate>;
@group(0) @binding(3) var<storage, read_write> token: u32;
var<workgroup> candidates: array<Candidate, ${WORKGROUP_SIZE}>;

fn ordered_key(bits: u32) -> u32 {
  if ((bits & 0x7fffffffu) == 0u) { return 0x80000000u; }
  if ((bits & 0x80000000u) != 0u) { return ~bits; }
  return bits ^ 0x80000000u;
}

fn better(a: Candidate, b: Candidate) -> Candidate {
  if (a.index == 0xffffffffu) { return b; }
  if (b.index == 0xffffffffu) { return a; }
  let a_nan = (a.bits & 0x7fffffffu) > 0x7f800000u;
  let b_nan = (b.bits & 0x7fffffffu) > 0x7f800000u;
  if (a_nan != b_nan) {
    if (b_nan) { return b; }
    return a;
  }
  if (!a_nan) {
    let a_key = ordered_key(a.bits);
    let b_key = ordered_key(b.bits);
    if (a_key > b_key) { return a; }
    if (b_key > a_key) { return b; }
  }
  if (b.index < a.index) { return b; }
  return a;
}

fn reduce(lane: u32, candidate: Candidate) {
  candidates[lane] = candidate;
  workgroupBarrier();
  for (var stride = ${WORKGROUP_SIZE / 2}u; stride > 0u; stride = stride / 2u) {
    if (lane < stride) {
      candidates[lane] = better(candidates[lane], candidates[lane + stride]);
    }
    workgroupBarrier();
  }
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn reduce_logits(@builtin(global_invocation_id) global_id: vec3<u32>,
                 @builtin(local_invocation_index) lane: u32,
                 @builtin(workgroup_id) group: vec3<u32>,
                 @builtin(num_workgroups) groups: vec3<u32>) {
  var candidate = Candidate(0u, 0xffffffffu);
  for (var index = global_id.x; index < arrayLength(&logits); index += groups.x * ${WORKGROUP_SIZE}u) {
    if (suppressed[index] == 0u) {
      candidate = better(candidate, Candidate(logits[index], index));
    }
  }
  reduce(lane, candidate);
  if (lane == 0u) { partials[group.x] = candidates[0]; }
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn reduce_partials(@builtin(local_invocation_index) lane: u32) {
  var candidate = Candidate(0u, 0xffffffffu);
  if (lane < arrayLength(&partials)) { candidate = partials[lane]; }
  reduce(lane, candidate);
  if (lane == 0u) { token = candidates[0].index; }
}
`;

interface ReductionBuffers {
  readonly width: number;
  readonly rows: number;
  readonly groups: number;
  readonly suppressed: GPUBuffer;
  readonly partials: GPUBuffer;
  readonly token: GPUBuffer;
  readonly readback: GPUBuffer;
}

/** Decoder-owned scratch; calls must be serialized, just like decoder generation. */
export class Lfm3GpuGreedy {
  #buffers: ReductionBuffers | null = null;
  #disposed = false;

  private constructor(
    private readonly device: GPUDevice,
    private readonly layout: GPUBindGroupLayout,
    private readonly first: GPUComputePipeline,
    private readonly second: GPUComputePipeline
  ) {}

  static async create(device: GPUDevice): Promise<Lfm3GpuGreedy> {
    const layout = device.createBindGroupLayout({
      label: 'LFM3 greedy layout',
      entries: [0, 1, 2, 3].map(binding => ({ binding, visibility: GPUShaderStage.COMPUTE,
        buffer: { type: binding < 2 ? 'read-only-storage' as const : 'storage' as const } }))
    });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
    const module = device.createShaderModule({ label: 'LFM3 exact greedy', code: SHADER });
    const [first, second] = await Promise.all([
      device.createComputePipelineAsync({ label: 'LFM3 greedy logits', layout: pipelineLayout,
        compute: { module, entryPoint: 'reduce_logits' } }),
      device.createComputePipelineAsync({ label: 'LFM3 greedy partials', layout: pipelineLayout,
        compute: { module, entryPoint: 'reduce_partials' } })
    ]);
    return new Lfm3GpuGreedy(device, layout, first, second);
  }

  #allocate(suppress: Uint8Array, rows: number): ReductionBuffers {
    const buffers: GPUBuffer[] = [];
    const create = (descriptor: GPUBufferDescriptor) => {
      const buffer = this.device.createBuffer(descriptor);
      buffers.push(buffer);
      return buffer;
    };
    try {
      const groups = Math.min(MAX_WORKGROUPS, Math.ceil(suppress.length / WORKGROUP_SIZE));
      const suppressed = create({ label: 'LFM3 greedy suppression', size: suppress.length * 4,
        usage: GPUBufferUsage.STORAGE, mappedAtCreation: true });
      new Uint32Array(suppressed.getMappedRange()).set(suppress);
      suppressed.unmap();
      const partials = create({ label: 'LFM3 greedy partials', size: groups * 8, usage: GPUBufferUsage.STORAGE });
      const token = create({ label: 'LFM3 greedy tokens', size: rows * TOKEN_STRIDE, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
      const readback = create({ label: 'LFM3 greedy readback', size: rows * TOKEN_STRIDE, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      return { width: suppress.length, rows, groups, suppressed, partials, token, readback };
    } catch (error) {
      for (const buffer of buffers) buffer.destroy();
      throw error;
    }
  }

  async select(logits: GPUBuffer, suppress: Uint8Array): Promise<number> {
    return (await this.selectRows(logits, 1, suppress))[0]!;
  }

  /** Greedy token of each of `rows` consecutive logits rows ([rows, width] float32, row-major), starting at row
   * `firstRow` of `logits`, in one submission. */
  async selectRows(logits: GPUBuffer, rows: number, suppress: Uint8Array, firstRow = 0): Promise<Uint32Array> {
    if (this.#disposed) throw new Error('The LFM3 GPU greedy reducer was released.');
    if (this.#buffers && this.#buffers.width !== suppress.length) throw new Error('LFM3 logits width changed between runs.');
    if (suppress.length === 0) throw new Error('LFM3 logits have no selectable token.');
    if (!Number.isSafeInteger(rows) || rows < 1) throw new RangeError('LFM3 greedy selection needs at least one logits row.');
    if (!Number.isSafeInteger(firstRow) || firstRow < 0) throw new RangeError('LFM3 greedy selection needs a non-negative first row.');
    const rowBytes = suppress.length * 4;
    if ((rows > 1 || firstRow > 0) && rowBytes % TOKEN_STRIDE !== 0) throw new Error('LFM3 logits rows are not 256-byte aligned for multi-row selection.');
    if (this.#buffers && this.#buffers.rows < rows) this.#destroyBuffers();
    const device = this.device;
    // Invalid GPU commands must reject, not leave a zero/stale token in readback.
    // Pop synchronously after submission so these scopes never span another ORT run.
    device.pushErrorScope('out-of-memory');
    device.pushErrorScope('validation');
    let submissionError: unknown;
    device.pushErrorScope('internal');
    try {
      const buffers = this.#buffers ??= this.#allocate(suppress, rows);
      const encoder = device.createCommandEncoder({ label: 'LFM3 greedy selection' });
      const pass = encoder.beginComputePass();
      // Dispatches of one pass run in order, so every row may reuse the partials buffer.
      for (let row = 0; row < rows; row++) {
        pass.setBindGroup(0, device.createBindGroup({ layout: this.layout, entries: [
          { binding: 0, resource: { buffer: logits, offset: (firstRow + row) * rowBytes, size: rowBytes } },
          { binding: 1, resource: { buffer: buffers.suppressed } },
          { binding: 2, resource: { buffer: buffers.partials } },
          { binding: 3, resource: { buffer: buffers.token, offset: row * TOKEN_STRIDE, size: 4 } }
        ] }));
        pass.setPipeline(this.first);
        pass.dispatchWorkgroups(buffers.groups);
        pass.setPipeline(this.second);
        pass.dispatchWorkgroups(1);
      }
      pass.end();
      encoder.copyBufferToBuffer(buffers.token, 0, buffers.readback, 0, rows * TOKEN_STRIDE);
      device.queue.submit([encoder.finish()]);
    } catch (error) {
      submissionError = error;
    }
    const internal = device.popErrorScope();
    const validation = device.popErrorScope();
    const allocation = device.popErrorScope();
    const readback = this.#buffers?.readback;
    const selected = new Uint32Array(rows);
    try {
      const [, internalError, validationError, allocationError] = await Promise.all([
        submissionError === undefined && readback ? readback.mapAsync(GPUMapMode.READ, 0, rows * TOKEN_STRIDE) : Promise.resolve(),
        internal, validation, allocation
      ]);
      if (submissionError !== undefined) throw submissionError;
      const gpuError = internalError ?? validationError ?? allocationError;
      if (gpuError) throw new Error(`LFM3 GPU greedy selection failed: ${gpuError.message}`);
      const words = new Uint32Array(readback!.getMappedRange(0, rows * TOKEN_STRIDE));
      for (let row = 0; row < rows; row++) selected[row] = words[row * (TOKEN_STRIDE / 4)]!;
    } catch (error) {
      this.#destroyBuffers();
      throw error;
    } finally {
      if (readback?.mapState === 'mapped') readback.unmap();
    }
    if (selected.includes(NO_TOKEN)) throw new Error('LFM3 logits have no selectable token.');
    return selected;
  }

  #destroyBuffers(): void {
    if (!this.#buffers) return;
    const { suppressed, partials, token, readback } = this.#buffers;
    readback.destroy();
    token.destroy();
    partials.destroy();
    suppressed.destroy();
    this.#buffers = null;
  }

  dispose(): void {
    this.#disposed = true;
    this.#destroyBuffers();
  }
}
