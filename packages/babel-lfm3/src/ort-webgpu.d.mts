// The web alias's types.d.ts declares ambient onnxruntime-web/* modules, not alias modules.
// Resolve the exact matching common types through an explicit package dependency instead:
// no physical node_modules layout, shorthand-any declaration, or collision with ORT 1.29.
// This is a type-only bridge; ort-webgpu.mjs loads the actual prebuilt WebGPU implementation.
export * from 'onnxruntime-common-lfm3';
