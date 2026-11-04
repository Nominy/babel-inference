import type { ProgramInfoLike, TensorViewLike } from './zipenhancer-webgpu-types';

// Keep application typechecking outside the private vendor TypeScript graph.
export function createMatmulProgramInfo(
  inputs: readonly TensorViewLike[],
  activation: { activation: '' },
  outputShape: readonly number[],
  reshapedOutputShape?: readonly number[],
  isChannelsLast?: boolean,
): ProgramInfoLike;
