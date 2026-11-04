import * as ort from '@nominy/babel-ort-webgpu/runtime';
import { LOCAL_NEURAL_SESSION_POLICY } from '@nominy/babel-ort-webgpu/placement';
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = '/dist/vendor/ort/';
ort.env.trace = false;
ort.env.wasm.trace = false;
let adapterDiagnostic;
async function admitHardware() {
  if (adapterDiagnostic) return;
  const adapter = ort.env.webgpu.adapter ?? await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance', forceFallbackAdapter: false });
  if (!adapter || (adapter.info.isFallbackAdapter ?? adapter.isFallbackAdapter) !== false || !adapter.features.has('shader-f16') || !adapter.features.has('timestamp-query')) throw new Error('Normalization proof requires hardware WebGPU, shader-f16 and timestamp-query');
  ort.env.webgpu.adapter = adapter;
  const info = adapter.info;
  adapterDiagnostic = { vendor: info.vendor, architecture: info.architecture, device: info.device, description: info.description, isFallbackAdapter: false, shaderF16: true, maxBufferSize: adapter.limits.maxBufferSize, maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize };
}
function half(bits) {
  const sign = bits & 32768 ? -1 : 1, exponent = (bits >> 10) & 31, mantissa = bits & 1023;
  return exponent === 0 ? sign * mantissa * 2 ** -24 : exponent === 31 ? (mantissa ? NaN : sign * Infinity) : sign * (1024 + mantissa) * 2 ** (exponent - 25);
}
globalThis.runNormProbe = async spec => {
  await admitHardware();
  const session = await ort.InferenceSession.create('/fixtures/' + spec.id + '.onnx', { ...LOCAL_NEURAL_SESSION_POLICY });
  const bytes = await (await fetch('/fixtures/' + spec.id + '.bin')).arrayBuffer();
  const values = spec.dtype === 'float16' ? new Uint16Array(bytes) : new Float32Array(bytes);
  const input = new ort.Tensor(spec.dtype, values, spec.shape);
  const profile = Promise.withResolvers(), seen = [];
  ort.env.webgpu.profiling = { mode: 'default', ondata: data => {
    seen.push(data.programName);
    if (data.programName === 'LayerNormalization') profile.resolve();
  } };
  let timer;
  try {
    const result = await session.run({ x: input }, ['y']);
    try {
      await Promise.race([profile.promise, new Promise((_, reject) => { timer = setTimeout(() => reject(Error('No actual GPU LayerNormalization dispatch observed')), 3000); })]);
      const data = result.y.data, rawHalf = spec.dtype === 'float16' && data instanceof Uint16Array;
      return { values: Array.from(data, encoded => { const value = rawHalf ? half(encoded) : encoded; return Number.isFinite(value) ? value : String(value); }), programs: seen, adapter: adapterDiagnostic };
    } finally { for (const tensor of Object.values(result)) tensor.dispose(); }
  } finally {
    clearTimeout(timer); input.dispose();
    ort.env.webgpu.profiling = { mode: 'off' };
    await session.release();
  }
};
