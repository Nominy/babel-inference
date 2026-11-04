/// <reference types="@webgpu/types" />
import { createZipWebGpuEngine, type ZipWebGpuEngine } from '@nominy/babel-zipenhancer/runtime';
import { enhanceZipSamplesInWorker } from '@nominy/babel-zipenhancer/pipeline';
import { decodeEnhancementWav } from '@nominy/babel-inference-core/enhancement-dsp';

interface Receipt {
  identity: string; run: number; totalMs: number; setupMs: number;
  comparison: { relativeRmse: number; maxAbsError: number };
  frameCount: number; sampleRate: number; totalChunks: number; sha256: string;
}
interface Options { identity: string; completedRuns: Receipt[] }
const host = globalThis as typeof globalThis & {
  runAutoresearchZip?: (options: Options) => Promise<Receipt[] | { stopped: boolean }>;
};
const report = (value: object) => console.log(`ZIP_PROGRESS ${JSON.stringify(value)}`);
const sha256 = async (bytes: Uint8Array<ArrayBuffer>) => Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)), x => x.toString(16).padStart(2, '0')).join('');
async function load(route: string) {
  const response = await fetch(route);
  if (!response.ok) throw new Error(`Local asset unavailable: ${route}`);
  return response;
}
async function save(name: string, bytes: Uint8Array<ArrayBuffer>) {
  for (let offset = 0; offset < bytes.length; offset += 4 * 1024 * 1024) {
    const end = Math.min(bytes.length, offset + 4 * 1024 * 1024);
    const response = await fetch(`/result/${name}?offset=${offset}&total=${bytes.length}`, { method: 'POST', body: bytes.subarray(offset, end) });
    if (!response.ok) throw new Error(`Artifact save failed: ${name}`);
    const ack = await response.json();
    if (ack.nextOffset !== end || ack.total !== bytes.length || ack.complete !== (end === bytes.length)) throw new Error('Artifact acknowledgement mismatch');
  }
}
function compare(reference: Float32Array, actual: Float32Array) {
  if (reference.length !== actual.length) throw new Error('Reference frame count mismatch');
  let error = 0, energy = 0, maxAbsError = 0;
  for (let i = 0; i < reference.length; i++) {
    if (!Number.isFinite(actual[i]) || !Number.isFinite(reference[i])) throw new Error('Nonfinite PCM');
    const delta = actual[i] - reference[i];
    error += delta * delta; energy += reference[i] * reference[i];
    maxAbsError = Math.max(maxAbsError, Math.abs(delta));
  }
  const relativeRmse = Math.sqrt(error / Math.max(energy, 1e-24));
  // Frozen baseline tolerance: float32 WebGPU arithmetic may vary slightly by driver.
  if (!(energy > 0) || relativeRmse > 0.001 || maxAbsError > 0.001) throw new Error(`Baseline regression: relativeRmse=${relativeRmse}, maxAbsError=${maxAbsError}`);
  return { relativeRmse, maxAbsError };
}
host.runAutoresearchZip = async ({ identity, completedRuns }: Options) => {
  const controller = new AbortController();
  let controlError: Error | undefined;
  const checkStop = async () => {
    try { if ((await (await load('/control')).json()).stop) controller.abort(); }
    catch (error) { controlError = error as Error; controller.abort(); }
  };
  await checkStop();
  controller.signal.throwIfAborted();
  const timer = setInterval(() => void checkStop(), 250);
  let engine: ZipWebGpuEngine | undefined;
  try {
    report({ phase: 'model-load' });
    const plan = await (await load('/plan')).json();
    const weights = new Uint8Array(await (await load('/weights')).arrayBuffer());
    const sourceBytes = await (await load('/audio')).arrayBuffer();
    const reference = decodeEnhancementWav(await (await load('/reference')).arrayBuffer());
    const setupStart = performance.now();
    engine = await createZipWebGpuEngine(plan, weights, { capture: false });
    const setupMs = performance.now() - setupStart;
    const adapter = await navigator.gpu.requestAdapter();
    report({ phase: 'hardware', adapter: adapter ? {
      vendor: adapter.info.vendor, architecture: adapter.info.architecture,
      device: adapter.info.device, description: adapter.info.description,
    } : null, hardwareConcurrency: navigator.hardwareConcurrency });
    const results = [...completedRuns];
    // Every fresh engine, including resume, is warmed before admitting measured work.
    for (const run of [-1, ...Array.from({ length: 3 - results.length }, (_, i) => results.length + i)]) {
      await checkStop(); controller.signal.throwIfAborted();
      report({ phase: run < 0 ? 'warmup' : 'run-start', run, completed: results.length, total: 3 });
      const start = performance.now();
      const source = decodeEnhancementWav(sourceBytes);
      const sourceFrameCount = source.samples.length;
      const output = await enhanceZipSamplesInWorker(source.samples, source.sampleRate,
        (magnitude, phase) => engine!.infer(magnitude, phase), {
          signal: controller.signal,
          createWorker: () => new Worker('/dsp-worker.js'),
          onChunksReady: total => report({ phase: 'enhancing', run, completed: 0, total }),
          onChunkCompleted: (completed, total) => {
            const elapsedMs = performance.now() - start;
            report({ phase: 'enhancing', run, completed, total, elapsedMs,
              throughput: completed / (elapsedMs / 1000), etaSeconds: (total - completed) * elapsedMs / completed / 1000 });
          },
          onEncoding: total => report({ phase: 'encoding', run, completed: total, total }),
        });
      const totalMs = performance.now() - start;
      const actual = decodeEnhancementWav(output.bytes.buffer);
      if (actual.sampleRate !== reference.sampleRate || actual.sampleRate !== source.sampleRate ||
          actual.samples.length !== sourceFrameCount || actual.samples.length !== output.frameCount) throw new Error('Output source/reference clock mismatch');
      const comparison = compare(reference.samples, actual.samples);
      const receipt = { identity, run, totalMs, setupMs, comparison, frameCount: output.frameCount,
        sampleRate: output.sampleRate, totalChunks: output.totalChunks, sha256: await sha256(output.bytes) };
      const name = `run-${run < 0 ? 3 : run}`;
      await save(`${name}-speaker-1.wav`, output.bytes);
      await save(`${name}.json`, new TextEncoder().encode(JSON.stringify(receipt, null, 2)));
      if (run >= 0) results.push(receipt);
      report({ phase: 'run-complete', run, completed: results.length, total: 3, totalMs });
    }
    return results;
  } catch (error) {
    if (controlError) throw controlError;
    if (controller.signal.aborted) return { stopped: true };
    throw error;
  } finally {
    clearInterval(timer);
    await engine?.dispose();
  }
};
