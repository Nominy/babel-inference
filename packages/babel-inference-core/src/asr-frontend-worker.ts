// Dedicated-worker script of the ASR frontend: importing it installs the worker's message handler on its global scope.
import { createLogMelFloat16Task, type AsrFrontendCoefficients } from './asr-frontend';
import type { AsrFrontendRequest, AsrFrontendResponse } from './asr-frontend-protocol';

// Eight complete frames are the cancellation boundary. Yielding never changes arithmetic order.
const FRAMES_PER_SLICE = 8;
const scope = globalThis as unknown as {
  onmessage: ((event: MessageEvent<AsrFrontendRequest>) => void) | null;
  postMessage(message: AsrFrontendResponse, transfer?: Transferable[]): void;
};
let active: { id: number; cancelled: boolean } | null = null;
let coefficients: AsrFrontendCoefficients | null = null;

const yieldChannel = new MessageChannel();
let resumeSlice: (() => void) | null = null;
yieldChannel.port1.onmessage = () => {
  const resume = resumeSlice;
  resumeSlice = null;
  resume?.();
};
async function extract(request: Extract<AsrFrontendRequest, { type: 'extract' }>): Promise<void> {
  if (active) {
    scope.postMessage({ type: 'error', id: request.id, message: 'ASR frontend worker already has an active chunk.' });
    return;
  }
  const job = { id: request.id, cancelled: false };
  active = job;
  const started = performance.now();
  let lastProgress = started;
  try {
    if (!coefficients) throw new Error('Release ASR frontend coefficients are not configured.');
    const task = createLogMelFloat16Task(request.samples, coefficients);
    scope.postMessage({ type: 'progress', id: job.id, completed: 0, total: task.frames, elapsedMs: performance.now() - started });
    while (task.completed < task.frames) {
      if (job.cancelled) {
        scope.postMessage({ type: 'cancelled', id: job.id });
        return;
      }
      task.advance(FRAMES_PER_SLICE);
      const now = performance.now();
      if (now - lastProgress >= 100 || task.completed === task.frames) {
        scope.postMessage({ type: 'progress', id: job.id, completed: task.completed, total: task.frames, elapsedMs: now - started });
        lastProgress = now;
      }
      // Receive cancel messages and release the worker event loop between bounded CPU slices.
      const nextSlice = Promise.withResolvers<void>();
      resumeSlice = nextSlice.resolve;
      yieldChannel.port2.postMessage(null);
      await nextSlice.promise;
    }
    if (job.cancelled) scope.postMessage({ type: 'cancelled', id: job.id });
    else scope.postMessage({ type: 'result', id: job.id, data: task.data, frames: task.frames }, [task.data.buffer]);
  } catch (error) {
    scope.postMessage({ type: 'error', id: job.id, message: error instanceof Error ? error.message : String(error) });
  } finally {
    if (active === job) active = null;
  }
}

scope.onmessage = event => {
  const request = event.data;
  if (request.type === 'configure') {
    if (active) throw new Error('Cannot change frontend coefficients during extraction.');
    coefficients = request.coefficients;
    return;
  }
  if (request.type === 'cancel') {
    if (active?.id === request.id) active.cancelled = true;
    return;
  }
  void extract(request);
};
