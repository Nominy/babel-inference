// Browser side of scripts/test-webgpu-kernel-stress.mjs: one single-operator ONNX graph per case on the PATCHED
// ORT 1.29 JSEP WebGPU kernels (bundled with createOrtJsepBuildOptions, the shipped transforms), with the shipped
// session policy (WebGPU EP, NCHW, graph optimizations disabled). Inputs/outputs move over HTTP as raw bytes.
import * as ort from '@nominy/babel-ort-webgpu/runtime';

ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = '/ort/';
ort.env.trace = false;
const SESSION = { executionProviders: [{ name: 'webgpu', preferredLayout: 'NCHW' }], graphOptimizationLevel: 'disabled' };
const ARRAYS = { float32: Float32Array, float16: Uint16Array, uint8: Uint8Array };

async function bytes(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return response.arrayBuffer();
}

globalThis.kernelAdapter = async () => {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter');
  const { vendor, architecture, device, description } = adapter.info ?? {};
  return { vendor, architecture, device, description, isFallbackAdapter: adapter.info?.isFallbackAdapter ?? adapter.isFallbackAdapter ?? null,
    features: [...adapter.features].sort() };
};

/** Run case `id` `runs` times (posting the first run's output bytes). Returns the GPU programs one run dispatched and,
 * per run, the summed GPU time of its dispatches (ms; ORT's timestamp-query profiling). */
globalThis.kernelCase = async (id, spec, runs = 1) => {
  const session = await ort.InferenceSession.create(new Uint8Array(await bytes(`/case/${id}/model`)), SESSION);
  const feeds = {}, events = [];
  try {
    for (const input of spec.inputs) {
      feeds[input.name] = new ort.Tensor(input.dtype, new ARRAYS[input.dtype](await bytes(`/case/${id}/input/${input.name}`)), input.dims);
    }
    ort.env.webgpu.profiling = { mode: 'default', ondata: data => events.push(data) };
    for (let run = 0; run < runs; run++) {
      const result = await session.run(feeds, ['y']);
      try {
        if (run === 0) {
          const data = result.y.data;
          const response = await fetch(`/case/${id}/output`, { method: 'POST', body: new Uint8Array(data.buffer, data.byteOffset, data.byteLength) });
          if (!response.ok) throw new Error(`output upload: HTTP ${response.status}`);
        }
      } finally { for (const tensor of Object.values(result)) tensor.dispose(); }
    }
    // Timestamp readback is asynchronous: wait until every run reported the same dispatch count (at most 3 s).
    for (let waited = 0; waited < 3000 && (!events.length || events.length % runs); waited += 10) await new Promise(resolve => setTimeout(resolve, 10));
    await new Promise(resolve => setTimeout(resolve, 20));
    const perRun = events.length / runs;
    if (!Number.isInteger(perRun) || !perRun) throw new Error(`profiling reported ${events.length} dispatches for ${runs} runs`);
    const timings = Array.from({ length: runs }, (_, run) => events.slice(run * perRun, (run + 1) * perRun)
      .reduce((sum, event) => sum + Number(event.endTime - event.startTime) / 1e6, 0));
    return { programs: events.slice(0, perRun).map(event => event.programName), timings };
  } finally {
    ort.env.webgpu.profiling = { mode: 'off' };
    for (const tensor of Object.values(feeds)) tensor.dispose();
    await session.release();
  }
};
