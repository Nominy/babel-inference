/// <reference types="@webgpu/types" />
import { Lfm3GpuGreedy } from '../src/gpu-greedy.js';
import { lfm3GreedyToken } from '../src/helpers.js';
import { lfm3GreedyEdgeCases, lfm3GreedyRandomCases } from './gpu-greedy-cases.js';

export interface Lfm3GpuSmokeProgress {
  readonly name: string;
  readonly completed: number;
  readonly total: number;
  readonly selections: number;
}

function equal(actual: number, expected: number, name: string): void {
  if (actual !== expected) throw new Error(`${name}: GPU selected ${actual}, expected ${expected}.`);
}

async function rejects(operation: () => Promise<unknown>, name: string, message?: string): Promise<void> {
  try {
    await operation();
  } catch (error) {
    if (message !== undefined && (!(error instanceof Error) || error.message !== message)) throw error;
    return;
  }
  throw new Error(`${name}: expected rejection.`);
}

/**
 * Finite browser smoke, run by the parent's observable psmux harness. Supply a real
 * device (native ORT 1.30's env.webgpu.device after session.create is preferred).
 * Each completion callback is awaited, allowing durable receipts/stop between cases.
 */
export async function runLfm3GpuGreedySmoke(device: GPUDevice,
  onCase?: (progress: Lfm3GpuSmokeProgress) => void | Promise<void>
): Promise<{ cases: number; selections: number }> {
  const cases = [
    ...lfm3GreedyEdgeCases(),
    ...lfm3GreedyRandomCases().map(item => ({ ...item,
      expected: lfm3GreedyToken(new Float32Array(item.bits.buffer, item.bits.byteOffset, item.bits.length), item.suppress) }))
  ];
  const total = cases.length + 4;
  let completed = 0, selections = 0;
  const done = async (name: string) => {
    completed++;
    await onCase?.({ name, completed, total, selections });
  };
  const select = (reducer: Lfm3GpuGreedy, buffer: GPUBuffer, suppress: Uint8Array) => {
    selections++;
    return reducer.select(buffer, suppress);
  };
  for (const { name, bits, suppress, expected } of cases) {
    const reducer = await Lfm3GpuGreedy.create(device);
    let buffer: GPUBuffer | undefined;
    try {
      buffer = device.createBuffer({ label: name, size: Math.max(4, bits.byteLength),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      if (bits.length) device.queue.writeBuffer(buffer, 0, bits);
      // Repeating also exercises unmapping/reusing the same small readback buffer.
      for (let repetition = 0; repetition < 2; repetition++) {
        if (expected === null) {
          await rejects(() => select(reducer, buffer!, suppress), name, 'LFM3 logits have no selectable token.');
        } else {
          equal(await select(reducer, buffer, suppress), expected, name);
        }
      }
    } finally {
      buffer?.destroy();
      reducer.dispose();
    }
    await done(name);
  }

  const width = 1025, suppress = new Uint8Array(width);
  const reducer = await Lfm3GpuGreedy.create(device);
  const buffers: GPUBuffer[] = [];
  const makeBuffer = (words: Uint32Array<ArrayBuffer>) => {
    const buffer = device.createBuffer({ size: words.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    buffers.push(buffer);
    device.queue.writeBuffer(buffer, 0, words);
    return buffer;
  };
  try {
    // An ORT allocation may be larger than tensor.size. Padding NaNs must never
    // enter the reduction; each new logits allocation must get its own binding.
    const firstWords = new Uint32Array(width + 4).fill(0xff800000);
    firstWords.fill(0x7fc00000, width);
    firstWords[100] = 0x40a00000;
    const secondWords = new Uint32Array(width).fill(0xff800000);
    secondWords[900] = 0x40c00000;
    const first = makeBuffer(firstWords), second = makeBuffer(secondWords);
    equal(await select(reducer, first, suppress), 100, 'first logits buffer');
    equal(await select(reducer, second, suppress), 900, 'changed logits buffer');
    firstWords[100] = 0xff800000;
    firstWords[700] = 0x40e00000;
    device.queue.writeBuffer(first, 0, firstWords);
    equal(await select(reducer, first, suppress), 700, 'updated original logits buffer');
    await done('changing buffers, contents and padded allocation');

    await rejects(() => select(reducer, second, new Uint8Array(width + 1)), 'width change',
      'LFM3 logits width changed between runs.');
    equal(await select(reducer, second, suppress), 900, 'reuse after width error');
    await done('width change rejects without damaging reusable buffers');

    const undersized = makeBuffer(new Uint32Array(1));
    await rejects(() => select(reducer, undersized, suppress), 'GPU validation error must propagate');
    equal(await select(reducer, second, suppress), 900, 'reuse after GPU validation error');
    await done('GPU failure rejects and releases failed scratch buffers');

    reducer.dispose();
    await rejects(() => select(reducer, second, suppress), 'disposed reducer',
      'The LFM3 GPU greedy reducer was released.');
    await done('release rejects subsequent selection');
  } finally {
    for (const buffer of buffers) buffer.destroy();
    reducer.dispose();
  }
  return { cases: completed, selections };
}
