import type { ComputeContextLike, ProgramInfoLike } from './zipenhancer-webgpu-types';

const LANES = 256;
const KERNEL_ABI = 'zip-normalization-fp32-v1';

/**
 * The source graph subtracts the first spatial value before its two means.
 * Preserve that arithmetic (including sqrt then division, not inverseSqrt).
 * Only the reduction tree changes; waveform admission remains required.
 * Three real backend programs retain normal dispatch auditing and temporary
 * lifetime handling. Scratch is 3*N*C floats; reduction workgroups use 1 KiB.
 */
export function zipNormalization(context: ComputeContextLike): void {
  const inputs = context.inputs;
  if ((inputs.length !== 4 && inputs.length !== 5) || context.outputCount !== 1) {
    throw new Error('ZipNormalization requires X, epsilon, scale, bias, optional PRelu slope and one output.');
  }
  const [x, epsilon, scale, bias, slope] = inputs;
  if (inputs.some(input => input.dataType !== 1)) {
    throw new Error('ZipNormalization supports only float32 storage.');
  }
  if (x.dims.length !== 4 || x.dims.some(dimension => !Number.isSafeInteger(dimension) || dimension <= 0)) {
    throw new Error('ZipNormalization X must have positive static NCHW dimensions.');
  }
  const [batch, channels, height, width] = x.dims;
  const spatial = height * width;
  const groups = batch * channels;
  const elements = groups * spatial;
  if (!Number.isSafeInteger(elements) || elements > 0xffffffff) {
    throw new Error('ZipNormalization tensor offsets exceed WGSL u32 addressing.');
  }
  if (epsilon.dims.length !== 0) {
    throw new Error('ZipNormalization epsilon must be a scalar.');
  }
  for (const [name, input] of [['scale', scale], ['bias', bias]] as const) {
    if (input.dims.length !== 0 && (input.dims.length !== 4 || input.dims[0] !== 1 ||
      input.dims[1] !== channels || input.dims[2] !== 1 || input.dims[3] !== 1)) {
      throw new Error(`ZipNormalization ${name} must be a scalar or [1,C,1,1].`);
    }
  }
  if (slope && slope.dims.length !== 0
    && !(slope.dims.length === 3 && slope.dims[0] === channels && slope.dims[1] === 1 && slope.dims[2] === 1)
    && !(slope.dims.length === 4 && slope.dims[0] === 1 && slope.dims[1] === channels && slope.dims[2] === 1 && slope.dims[3] === 1)) {
    throw new Error('ZipNormalization PRelu slope must be a scalar, [C,1,1] or [1,C,1,1].');
  }
  const inPlace = x.data === context.output(0, x.dims);
  const key = `${KERNEL_ABI};${x.dims.join(',')}`;
  const statisticsDims = [batch, channels, 2];
  const channelDims = [batch, channels, 1, 1];
  const tiles = Math.ceil(spatial / LANES);
  const reduction = `
  partial[tid] = sum;
  workgroupBarrier();
  for (var stride = ${LANES / 2}u; stride > 0u; stride /= 2u) {
    if (tid < stride) { partial[tid] = partial[tid] + partial[tid + stride]; }
    workgroupBarrier();
  }`;
  const meanProgram: ProgramInfoLike = {
    name: 'ZipNormalizationMean',
    shaderCache: { hint: key, inputDependencies: ['type'] },
    getRunData: () => ({
      outputs: [{ dims: statisticsDims, dataType: 1 }],
      dispatchGroup: { x: groups },
    }),
    getShaderSource: helper => `
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> statistics: array<vec2<f32>>;
var<workgroup> partial: array<f32, ${LANES}>;
${helper.mainStart(LANES)}
  if (workgroup_index >= ${groups}u) { return; }
  let tid = local_id.x;
  let base = workgroup_index * ${spatial}u;
  let anchor = x[base];
  var sum = 0.0;
  for (var tile = 0u; tile < ${tiles}u; tile++) {
    let offset = tile * ${LANES}u + tid;
    if (offset < ${spatial}u) {
      let shifted = x[base + offset] - anchor;
      sum = sum + shifted;
    }
  }
  ${reduction}
  if (tid == 0u) {
    let mean = partial[0] / f32(${spatial}u);
    statistics[workgroup_index] = vec2<f32>(anchor, mean);
  }
}`,
  };
  const statistics = context.compute(meanProgram, { inputs: [x], outputs: [-1] })[0];
  const varianceProgram: ProgramInfoLike = {
    name: 'ZipNormalizationVariance',
    shaderCache: { hint: key, inputDependencies: ['type', 'type'] },
    getRunData: () => ({
      outputs: [{ dims: channelDims, dataType: 1 }],
      dispatchGroup: { x: groups },
    }),
    getShaderSource: helper => `
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> statistics: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> variance: array<f32>;
var<workgroup> partial: array<f32, ${LANES}>;
${helper.mainStart(LANES)}
  if (workgroup_index >= ${groups}u) { return; }
  let tid = local_id.x;
  let base = workgroup_index * ${spatial}u;
  let anchor = statistics[workgroup_index].x;
  let mean = statistics[workgroup_index].y;
  var sum = 0.0;
  for (var tile = 0u; tile < ${tiles}u; tile++) {
    let offset = tile * ${LANES}u + tid;
    if (offset < ${spatial}u) {
      let shifted = x[base + offset] - anchor;
      let centered = shifted - mean;
      let squared = centered * centered;
      sum = sum + squared;
    }
  }
  ${reduction}
  if (tid == 0u) { variance[workgroup_index] = partial[0] / f32(${spatial}u); }
}`,
  };
  const variance = context.compute(varianceProgram, { inputs: [x, statistics], outputs: [-1] })[0];
  // A slot may alias X and the final output. Binding it twice (read-only and
  // read_write) is invalid WebGPU usage. The alias variant binds it only as
  // the output and reads its own element before writing. No lane ever reads
  // another lane's element: in particular, the anchor is already in scratch.
  const affineInputs = inPlace ? [statistics, variance, epsilon, scale, bias] : [x, statistics, variance, epsilon, scale, bias];
  if (slope) affineInputs.push(slope);
  const first = inPlace ? 0 : 1;
  const affineProgram: ProgramInfoLike = {
    name: 'ZipNormalizationAffine',
    shaderCache: {
      hint: `${key};${scale.dims.length};${bias.dims.length};${Number(inPlace)};${slope?.dims.length ?? -1}`,
      inputDependencies: affineInputs.map(() => 'type'),
    },
    getRunData: () => ({
      outputs: [{ dims: x.dims, dataType: 1 }],
      dispatchGroup: { x: Math.ceil(elements / LANES) },
    }),
    getShaderSource: helper => `
${inPlace ? '' : '@group(0) @binding(0) var<storage, read> x: array<f32>;'}
@group(0) @binding(${first}) var<storage, read> statistics: array<vec2<f32>>;
@group(0) @binding(${first + 1}) var<storage, read> variance: array<f32>;
@group(0) @binding(${first + 2}) var<storage, read> epsilon: array<f32>;
@group(0) @binding(${first + 3}) var<storage, read> scale: array<f32>;
@group(0) @binding(${first + 4}) var<storage, read> bias: array<f32>;
${slope ? `@group(0) @binding(${first + 5}) var<storage, read> slope: array<f32>;` : ''}
@group(0) @binding(${first + 5 + Number(Boolean(slope))}) var<storage, read_write> output: array<f32>;
${helper.mainStart(LANES)}
  // Check workgroup_index before forming a u32 element offset: backend
  // dispatch normalization can pad the flattened grid at large sizes.
  if (workgroup_index >= ${Math.ceil(elements / LANES)}u) { return; }
  let index = workgroup_index * ${LANES}u + local_id.x;
  if (index >= ${elements}u) { return; }
  let group = index / ${spatial}u;
  let channel = group % ${channels}u;
  let shifted = ${inPlace ? 'output' : 'x'}[index] - statistics[group].x;
  let centered = shifted - statistics[group].y;
  let stabilized = variance[group] + epsilon[0];
  let denominator = sqrt(stabilized);
  let normalized = centered / denominator;
  let scaled = normalized * scale[${scale.dims.length === 0 ? '0u' : 'channel'}];
  let affine = scaled + bias[${bias.dims.length === 0 ? '0u' : 'channel'}];
  output[index] = ${slope ? `select(affine * slope[${slope.dims.length === 0 ? '0u' : 'channel'}], affine, affine > 0.0)` : 'affine'};
}`,
  };
  context.compute(affineProgram, { inputs: affineInputs, outputs: [0] });
}
