import { createMatmulProgramInfo } from './zipenhancer-webgpu-linear-native.mjs';
import type { ComputeContextLike } from './zipenhancer-webgpu-types';

/** The native packed MatMul, with its existing column-bias epilogue enabled. */
export function zipLinear(context: ComputeContextLike): void {
  if (context.inputs.length !== 3 || context.outputCount !== 1) {
    throw new Error('ZipLinear requires A, B, column bias and one output.');
  }
  const [a, b, bias] = context.inputs;
  if (context.inputs.some(input => input.dataType !== 1 || input.dims.some(dimension =>
    !Number.isSafeInteger(dimension) || dimension <= 0 || dimension > 0x7fff_ffff)
    || input.dims.reduce((size, dimension) => size * dimension, 1) > 0x7fff_ffff)) {
    throw new Error('ZipLinear requires positive static FP32 tensors within signed shader addressing.');
  }
  if ((a.dims.length !== 2 && a.dims.length !== 3) || b.dims.length !== 2) {
    throw new Error('ZipLinear requires rank-2/3 A and rank-2 B.');
  }
  const k = a.dims[a.dims.length - 1], n = b.dims[1];
  const outputShape = [...a.dims.slice(0, -1), n];
  if (b.dims[0] !== k || (n < 8 && k < 8)
    || outputShape.reduce((size, dimension) => size * dimension, 1) > 0x7fff_ffff
    || bias.dims.length < 1 || bias.dims.length > outputShape.length
    || bias.dims[bias.dims.length - 1] !== n || bias.dims.slice(0, -1).some(dimension => dimension !== 1)) {
    throw new Error('ZipLinear requires a packed MatMul with matching K and a broadcast column vector bias.');
  }
  const output = context.output(0, outputShape);
  if (context.inputs.some(input => input.data === output)) {
    throw new Error('ZipLinear output must not alias an input buffer.');
  }
  const batch = a.dims.length === 3 ? a.dims[0] : 1;
  const m = a.dims[a.dims.length - 2];
  // Match pinned matmul.ts's batched vec-mat optimization, including the
  // physical output shape override while retaining the logical graph shape.
  const batchedVector = batch > 1 && m === 1;
  const inputs = batchedVector
    ? [a.reshape([1, batch, k]), b.reshape([1, k, n]), bias]
    : context.inputs;
  const program = createMatmulProgramInfo(inputs, { activation: '' }, outputShape,
    batchedVector ? [1, batch, n] : undefined, true);
  // Distinct program identity, but exactly the native packed shader and cache
  // dependencies. `true` above is essential: the default uses bias[row].
  program.name = 'ZipLinear';
  context.compute(program, { inputs, outputs: [0] });
}
