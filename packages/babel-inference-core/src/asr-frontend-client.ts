import { ASR_MEL_BINS, featureFrameCount, type AsrFrontendCoefficients, type AsrFrontendFeatures, type AsrFrontendProgress } from './asr-frontend';
import type { AsrFrontendRequest, AsrFrontendResponse } from './asr-frontend-protocol';

export interface AsrFrontendOptions {
  signal?: AbortSignal;
  onProgress?: (progress: AsrFrontendProgress) => void;
}
interface PendingExtraction {
  id: number;
  frames: number;
  resolve: (features: AsrFrontendFeatures) => void;
  reject: (error: Error) => void;
  options: AsrFrontendOptions;
  abort: () => void;
}

/** One active chunk, no queue. The runtime may prepare exactly one next chunk during its GPU run. `createWorker` starts
 * the host's packaged `asr-frontend-worker` script; it runs lazily on the first extraction and again after a failure. */
export class LocalAsrFrontendClient {
  private worker: Worker | null = null;
  private pending: PendingExtraction | null = null;
  private nextId = 1;
  private disposed = false;

  constructor(private readonly coefficients: AsrFrontendCoefficients, private readonly createWorker: () => Worker) {}

  async extract(samples: Float32Array, options: AsrFrontendOptions = {}): Promise<AsrFrontendFeatures> {
    if (this.disposed) throw new Error('ASR frontend client has been disposed.');
    if (options.signal?.aborted) throw new DOMException('ASR frontend extraction was cancelled.', 'AbortError');
    if (this.pending) throw new Error('ASR frontend allows only one in-flight chunk; await it before admitting another.');
    const frames = featureFrameCount(samples.length);
    if (!frames) throw new Error(`Decoded audio has ${samples.length} samples; GigaAM needs at least 320 samples (20 ms).`);
    const worker = this.ensureWorker();
    const { promise, resolve, reject } = Promise.withResolvers<AsrFrontendFeatures>();
    const id = this.nextId++;
    const abort = () => this.cancel('ASR frontend extraction was cancelled.');
    this.pending = { id, frames, resolve, reject, options, abort };
    options.signal?.addEventListener('abort', abort, { once: true });
    try {
      // subarray() is not ownership: callers retain full-lane/source audio and PCM hash caches.
      // Transfer only this one necessary chunk-sized copy, never their backing buffer.
      const owned = new Float32Array(samples.length);
      owned.set(samples);
      const request: AsrFrontendRequest = { type: 'extract', id, samples: owned };
      worker.postMessage(request, [owned.buffer]);
    } catch (error) {
      this.fail(error instanceof Error ? error : new Error(String(error)));
    }
    return promise;
  }

  /** Hard cancellation is immediate; no audio/result checkpoint is reusable until a chunk completes. */
  cancel(reason = 'ASR frontend extraction was cancelled.'): void {
    this.fail(new DOMException(reason, 'AbortError'));
  }

  /** Runtime/device teardown rejects lookahead and terminates its worker, including CPU work. */
  dispose(): void {
    this.disposed = true;
    this.cancel('ASR frontend runtime was disposed.');
  }

  private ensureWorker(): Worker {
    if (this.worker) return this.worker;
    const worker = this.createWorker();
    worker.postMessage({ type: 'configure', coefficients: this.coefficients } satisfies AsrFrontendRequest);
    this.worker = worker;
    worker.onmessage = (event: MessageEvent<AsrFrontendResponse>) => {
      if (worker !== this.worker) return;
      const message = event.data, pending = this.pending;
      if (!pending || message.id !== pending.id) return;
      switch (message.type) {
        case 'progress':
          try { pending.options.onProgress?.({ completed: message.completed, total: message.total, elapsedMs: message.elapsedMs }); }
          catch { /* Progress is observational. */ }
          break;
        case 'result':
          if (!(message.data instanceof Uint16Array) || message.frames !== pending.frames ||
              message.data.length !== ASR_MEL_BINS * pending.frames) {
            this.fail(new Error('ASR frontend worker returned an invalid feature shape.'));
            return;
          }
          this.takePending()?.resolve({ data: message.data, frames: message.frames });
          break;
        case 'cancelled':
          this.takePending()?.reject(new DOMException('ASR frontend extraction was cancelled.', 'AbortError'));
          break;
        case 'error':
          this.fail(new Error(`ASR frontend worker failed: ${message.message}`));
          break;
      }
    };
    worker.onerror = event => {
      if (worker === this.worker) this.fail(new Error(`ASR frontend worker failed: ${event.message || 'worker error'}`));
    };
    worker.onmessageerror = () => {
      if (worker === this.worker) this.fail(new Error('ASR frontend worker response could not be decoded.'));
    };
    return worker;
  }

  private takePending(): PendingExtraction | null {
    const pending = this.pending;
    this.pending = null;
    pending?.options.signal?.removeEventListener('abort', pending.abort);
    return pending;
  }

  private fail(error: Error): void {
    const pending = this.takePending(), worker = this.worker;
    this.worker = null;
    if (worker) {
      worker.onmessage = null; worker.onerror = null; worker.onmessageerror = null;
      worker.terminate();
    }
    pending?.reject(error);
  }
}
