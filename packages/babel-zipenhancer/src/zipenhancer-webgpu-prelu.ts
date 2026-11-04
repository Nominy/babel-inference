import type { ComputeContextLike, ProgramInfoLike } from './zipenhancer-webgpu-types';

const LANES = 256;
const KERNEL_ABI = 'zip-prelu-fp32-v1';

/** Exactly Greater(X, 0), Mul(X, slope), Where(condition, X, negative). */
export function zipPrelu(context: ComputeContextLike): void {
  if (context.inputs.length !== 2 || context.outputCount !== 1) {
    throw new Error('ZipPrelu requires X, slope and one output.');
  }
  const [x, slope] = context.inputs;
  if (x.dataType !== 1 || slope.dataType !== 1) {
    throw new Error('ZipPrelu supports only float32 storage.');
  }
  if (x.dims.length !== 4 || x.dims.some(dim => !Number.isSafeInteger(dim) || dim <= 0)) {
    throw new Error('ZipPrelu X must have positive static NCHW dimensions.');
  }
  const [batch, channels, height, width] = x.dims;
  const spatial = height * width;
  const elements = batch * channels * spatial;
  if (!Number.isSafeInteger(elements) || elements > 0xffff_ffff) {
    throw new Error('ZipPrelu tensor offsets exceed WGSL u32 addressing.');
  }
  if (slope.dims.length !== 0
    && !(slope.dims.length === 3 && slope.dims[0] === channels && slope.dims[1] === 1 && slope.dims[2] === 1)
    && !(slope.dims.length === 4 && slope.dims[0] === 1 && slope.dims[1] === channels
      && slope.dims[2] === 1 && slope.dims[3] === 1)) {
    throw new Error('ZipPrelu slope must be a scalar, [C,1,1] or [1,C,1,1].');
  }
  const output = context.output(0, x.dims);
  if (slope.data === output) throw new Error('ZipPrelu output must not alias slope storage.');
  const inPlace = x.data === output;
  const inputs = inPlace ? [slope] : [x, slope];
  const first = inPlace ? 0 : 1;
  const groups = Math.ceil(elements / LANES);
  const program: ProgramInfoLike = {
    name: 'ZipPrelu',
    shaderCache: {
      hint: `${KERNEL_ABI};${x.dims.join(',')};${slope.dims.length};${Number(inPlace)}`,
      inputDependencies: inputs.map(() => 'type'),
    },
    getRunData: () => ({
      outputs: [{ dims: x.dims, dataType: 1 }],
      dispatchGroup: { x: groups },
    }),
    getShaderSource: helper => `
${inPlace ? '' : '@group(0) @binding(0) var<storage, read> x: array<f32>;'}
@group(0) @binding(${first}) var<storage, read> slope: array<f32>;
@group(0) @binding(${first + 1}) var<storage, read_write> output: array<f32>;
${helper.mainStart(LANES)}
  if (workgroup_index >= ${groups}u) { return; }
  let index = workgroup_index * ${LANES}u + local_id.x;
  if (index >= ${elements}u) { return; }
  let value = ${inPlace ? 'output' : 'x'}[index];
  let negative = value * slope[${slope.dims.length === 0 ? '0u' : `(index / ${spatial}u) % ${channels}u`}];
  output[index] = select(negative, value, value > 0.0);
}`,
  };
  // An aliased X/output has only one read_write binding. Each lane reads its
  // own original element before writing; no lane reads another lane's result.
  context.compute(program, { inputs, outputs: [0] });
}
