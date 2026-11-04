import { ProgramManager } from '@nominy/babel-ort-webgpu/private-source/jsep/webgpu/program-manager.ts';

// Browser entry: bundle with createOrtJsepBuildOptions(), then invoke this export
// from the parent's observable browser runner. Rejects on every mismatch.
export async function runZipBindGroupSmoke(onProgress = () => {}) {
  const assert = (condition, message) => { if (!condition) throw new Error(message); };
  const adapter = await navigator.gpu?.requestAdapter();
  assert(adapter, 'WebGPU adapter unavailable');
  const device = await adapter.requestDevice();
  const buffers = [];
  const makeBuffer = (usage) => {
    const buffer = device.createBuffer({ size: 16, usage });
    buffers.push(buffer);
    return buffer;
  };
  let encoder, pass;
  const backend = {
    device, currentKernelId: 1, pendingDispatchNumber: 0,
    maxDispatchNumber: 128, queryType: 'none', sessionStatus: 'default',
    getComputePassEncoder() {
      encoder ??= device.createCommandEncoder();
      return pass ??= encoder.beginComputePass();
    },
    writeTimestamp() {},
    endComputePass() { pass?.end(); pass = undefined; },
    flush() {
      this.endComputePass();
      if (encoder) device.queue.submit([encoder.finish()]);
      encoder = undefined;
      this.pendingDispatchNumber = 0;
    },
  };
  const manager = new ProgramManager(backend);
  manager.enableZipBindGroupCache();
  device.pushErrorScope('validation');
  let scopeOpen = true;
  try {
    const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const a = makeBuffer(storage), b = makeBuffer(storage), out = makeBuffer(storage), otherOut = makeBuffer(storage);
    const uniform = makeBuffer(GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const readback = makeBuffer(GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    const pipeline = (uniforms = false, add = 1) => device.createComputePipeline({
      layout: 'auto', compute: {
        module: device.createShaderModule({ code: `
          @group(0) @binding(0) var<storage, read> input: array<f32>;
          @group(0) @binding(1) var<storage, read_write> output: array<f32>;
          ${uniforms ? '@group(0) @binding(2) var<uniform> delta: vec4<f32>;' : ''}
          @compute @workgroup_size(4) fn main(@builtin(local_invocation_index) i: u32) {
            output[i] = input[i] + ${uniforms ? 'delta.x' : `${add}.0`};
          }` }),
        entryPoint: 'main',
      },
    });
    const artifact = { programInfo: { name: 'bind-cache-real-gpu' }, computePipeline: pipeline() };
    const data = (buffer) => ({ id: 1, buffer });
    let completed = 0;
    async function run(input, output, value, delta, binding, split = false) {
      device.queue.writeBuffer(input, 0, new Float32Array([value, value + 1, value + 2, value + 3]));
      manager.run(artifact, split ? [] : [data(input)], split ? [data(input), data(output)] : [data(output)], [1, 1, 1], binding);
      backend.flush();
      const copy = device.createCommandEncoder();
      copy.copyBufferToBuffer(output, 0, readback, 0, 16);
      device.queue.submit([copy.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      try {
        const actual = new Float32Array(readback.getMappedRange());
        for (let i = 0; i < 4; i++) assert(actual[i] === value + i + delta, `dispatch ${completed + 1}, lane ${i}: ${actual[i]}`);
      } finally { readback.unmap(); }
      completed++;
      onProgress({ phase: 'gpu-dispatch-readback', completed, total: 10, hits: manager.zipBindGroupCache.hits, created: manager.zipBindGroupCache.created });
    }
    await run(a, out, 1, 1); // miss
    await run(a, out, 5, 1); // hit, changed contents prove this is not output caching
    await run(b, out, 9, 1); // input identity miss
    await run(b, otherOut, 13, 1); // output identity miss
    await run(b, otherOut, 17, 1, undefined, true); // boundary miss, same flattened buffers
    await run(b, otherOut, 21, 1, undefined, true); // hit
    artifact.computePipeline = pipeline(false, 2);
    await run(b, otherOut, 25, 2, undefined, true); // pipeline identity miss
    artifact.computePipeline = pipeline(true);
    device.queue.writeBuffer(uniform, 0, new Float32Array([3, 0, 0, 0]));
    await run(a, out, 29, 3, { buffer: uniform });
    device.queue.writeBuffer(uniform, 0, new Float32Array([4, 0, 0, 0]));
    await run(a, out, 33, 4, { buffer: uniform }); // uniform fallback must create again
    artifact.computePipeline = pipeline(false, 5);
    await run(a, out, 37, 5);
    const cache = manager.zipBindGroupCache;
    assert(cache.hits === 2, `Unexpected hits: ${cache.hits}`);
    assert(cache.created === 8, `Unexpected creations: ${cache.created}`);
    assert(cache.entries === 1, `Unbounded last tuple count: ${cache.entries}`);
    const error = await device.popErrorScope();
    scopeOpen = false;
    assert(!error, error?.message);
    const result = { completed, total: 10, hits: cache.hits, created: cache.created, entries: cache.entries };
    manager.clearZipBindGroupCache();
    assert(cache.kernels.size === 0 && cache.entries === 0, 'Cache references survived cleanup');
    return result;
  } finally {
    manager.clearZipBindGroupCache();
    if (scopeOpen) await device.popErrorScope();
    for (const buffer of buffers) buffer.destroy();
    device.destroy();
  }
}
