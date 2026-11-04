import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { LocalAsrFrontendClient } from '../src/asr-frontend-client';
import { createLogMelFloat16Task, extractLogMelFloat16, extractLogMelFeatures, parseAsrFrontend, type AsrFrontendCoefficients } from '../src/asr-frontend';
import { float32ToFloat16 } from '../src/audio-dsp';
import type { AsrFrontendRequest, AsrFrontendResponse } from '../src/asr-frontend-protocol';
const frontend = JSON.parse(readFileSync(new URL('./fixtures/e2e/asr-frontend.json', import.meta.url), 'utf8'));
const coefficients = parseAsrFrontend(frontend);

class FrontendWorkerDouble {
  onmessage: ((event: MessageEvent<AsrFrontendResponse>) => void) | null = null;
  onerror: ((event: ErrorEvent) => void) | null = null;
  onmessageerror: (() => void) | null = null;
  request: Extract<AsrFrontendRequest, { type: 'extract' }> | null = null;
  terminated = false;
  transferredBuffer: ArrayBuffer | null = null;
  coefficients: AsrFrontendCoefficients | null = null;
  postMessage(message: AsrFrontendRequest, transfer: Transferable[] = []): void {
    this.transferredBuffer = transfer[0] as ArrayBuffer;
    const received = structuredClone(message, { transfer });
    if (received.type === 'extract') this.request = received;
    if (received.type === 'configure') this.coefficients = received.coefficients;
  }
  terminate(): void { this.terminated = true; }
  emit(message: AsrFrontendResponse): void {
    this.onmessage?.({ data: message } as MessageEvent<AsrFrontendResponse>);
  }
  complete(): void {
    assert.ok(this.request);
    assert.ok(this.coefficients);
    this.emit({ type: 'result', id: this.request.id, ...extractLogMelFloat16(this.request.samples, this.coefficients) });
  }
}

function clientFixture() {
  const workers: FrontendWorkerDouble[] = [];
  const client = new LocalAsrFrontendClient(coefficients, () => {
    const worker = new FrontendWorkerDouble();
    workers.push(worker);
    return worker as unknown as Worker;
  });
  return { client, workers };
}

test('bounded frame slices preserve every FP16 feature and completed-frame progress', () => {
  let state = 0x24793621;
  for (const length of [320, 321, 479, 480, 640, 1999, 16000]) {
    const samples = new Float32Array(length);
    for (let index = 0; index < length; index++) {
      state = Math.imul(state, 1664525) + 1013904223 | 0;
      samples[index] = state / 0x80000000;
    }
    const expected = extractLogMelFloat16(samples, coefficients), task = createLogMelFloat16Task(samples, coefficients);
    assert.equal(task.completed, 0);
    let completed = 0;
    while (completed < task.frames) {
      task.advance(8);
      completed = Math.min(task.frames, completed + 8);
      assert.equal(task.completed, completed);
    }
    assert.deepEqual(task.data, expected.data);
    const float32 = extractLogMelFeatures(samples, coefficients);
    assert.deepEqual(expected.data, Uint16Array.from(float32.data, float32ToFloat16));
  }
});

test('frontend transfers a private exact-sized chunk and never detaches retained audio', async () => {
  const { client, workers } = clientFixture();
  const retained = new Float32Array(2000);
  retained[120] = 0.25;
  const chunk = retained.subarray(100, 740), original = retained.slice();
  const progress: number[] = [];
  const result = client.extract(chunk, { onProgress: value => progress.push(value.completed) });
  const worker = workers[0];
  assert.equal(worker.transferredBuffer?.byteLength, 0);
  assert.equal(worker.request?.samples.buffer.byteLength, chunk.byteLength);
  assert.deepEqual(worker.request?.samples, chunk);
  assert.deepEqual(retained, original);
  worker.emit({ type: 'progress', id: worker.request!.id, completed: 1, total: 3, elapsedMs: 2 });
  worker.complete();
  assert.deepEqual(await result, extractLogMelFloat16(chunk, coefficients));
  assert.deepEqual(progress, [1]);
  assert.deepEqual(retained, original);
  client.dispose();
});

test('frontend rejects a second queued chunk and abort terminates active work before reuse', async () => {
  const { client, workers } = clientFixture(), controller = new AbortController();
  const pending = client.extract(new Float32Array(640), { signal: controller.signal });
  await assert.rejects(client.extract(new Float32Array(640)), /only one in-flight chunk/);
  const rejected = assert.rejects(pending, { name: 'AbortError' });
  controller.abort();
  await rejected;
  assert.equal(workers[0].terminated, true);
  const resumed = client.extract(new Float32Array(640));
  assert.equal(workers.length, 2);
  workers[1].complete();
  assert.equal((await resumed).frames, 3);
  client.dispose();
  await assert.rejects(client.extract(new Float32Array(640)), /disposed/);
});

test('runtime disposal rejects unfinished lookahead and prevents stale result delivery', async () => {
  const { client, workers } = clientFixture();
  const pending = client.extract(new Float32Array(640));
  const rejected = assert.rejects(pending, { name: 'AbortError' });
  client.dispose();
  await rejected;
  assert.equal(workers[0].terminated, true);
  assert.equal(workers[0].onmessage, null);
});

test('worker failures and malformed result shapes reject and release the active slot', async () => {
  const { client, workers } = clientFixture();
  const first = client.extract(new Float32Array(640));
  const firstRejected = assert.rejects(first, /invalid feature shape/);
  workers[0].emit({ type: 'result', id: workers[0].request!.id, frames: 1, data: new Uint16Array(64) });
  await firstRejected;
  assert.equal(workers[0].terminated, true);
  const second = client.extract(new Float32Array(640));
  const secondRejected = assert.rejects(second, /test crash/);
  workers[1].onerror?.({ message: 'test crash' } as ErrorEvent);
  await secondRejected;
  assert.equal(workers[1].terminated, true);
  client.dispose();
});

test('frontend uses exact FP32 buffers and exported Python goldens independent of checkpoint metadata', () => {
  for (const golden of frontend.goldens) {
    const result = extractLogMelFeatures(Float32Array.from(golden.samples), coefficients);
    assert.equal(result.frames, golden.features.length);
    for (let frame = 0; frame < result.frames; frame++) for (let band = 0; band < 64; band++) {
      const actual = result.data[band * result.frames + frame], expected = golden.features[frame][band];
      assert.ok(Math.abs(actual - expected) < 2e-4, `${frame}/${band}: ${actual} != ${expected}`);
    }
  }
  assert.deepEqual(parseAsrFrontend({ ...frontend, checkpointSha256: 'other' }), coefficients);
  const withoutCheckpoint = { ...frontend };
  delete withoutCheckpoint.checkpointSha256;
  assert.deepEqual(parseAsrFrontend(withoutCheckpoint), coefficients);
  assert.throws(() => parseAsrFrontend({ ...frontend, center: true }), /coefficients or geometry/);
  assert.throws(() => parseAsrFrontend({ ...frontend, hann: frontend.hann.slice(1) }), /coefficients or geometry/);
  assert.throws(() => parseAsrFrontend({ ...frontend, hann: frontend.hann.map((value: number, index: number) =>
    index === 0 ? Number.NaN : value) }), /coefficients or geometry/);
});
