/// <reference types="@webgpu/types" />

// Structural observation contract emitted by transformBackendProfileSource.
// Consumers need no upstream private declarations or physical node_modules paths.
export interface KernelCaptureTensor {
  dims: readonly number[];
  dataType: number;
}
export interface KernelCaptureContext {
  backend: {
    device: GPUDevice;
    endComputePass(): void;
    getCommandEncoder(): GPUCommandEncoder;
  };
  artifact: { programInfo: { name: string }; code: string; baselineCode: string };
  key: string;
  inputDatas: { buffer: GPUBuffer }[];
  outputDatas: { buffer: GPUBuffer }[];
  inputTensorViews: readonly KernelCaptureTensor[];
  outputTensorViews: readonly KernelCaptureTensor[];
  programUniforms?: readonly { type: number; data: number | readonly number[] }[];
  packedUniforms?: ArrayBuffer;
  dispatchGroup: [number, number, number];
  kernelId: number;
}
