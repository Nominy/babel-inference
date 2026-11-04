import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { assembleSegmentationRows, originalSegmentationAudio, packSegmentationChunk, refineSegmentationRows,
  segmentationCandidates, segmentationChunks, segmentationDbfs, segmentationEnergy, SEGMENTATION_DB_FLOOR,
  type SegmentationRow } from '../src/e2e-segmentation';
import { createEdgeMelReader, createEdgeStatisticsAccumulator, decodeEdgeLogits, packEdgeWindows,
  segmentationEdgeRequests } from '../src/e2e-edge-frontend';

const golden = JSON.parse(readFileSync(new URL('./fixtures/local-e2e-segmentation-golden.json', import.meta.url), 'utf8')) as {
  candidates: { name: string; probs: number[]; db: number[]; rows: SegmentationRow[] }[];
  assembly: { name: string; candidates: SegmentationRow[]; starts: (number | null)[]; ends: (number | null)[]; rows: SegmentationRow[] }[];
  energy: { own: number[]; other: number[] | null; count: number; start: number; expected: number[] }[];
};
const edges = JSON.parse(readFileSync(new URL('./fixtures/local-e2e-edge-windows-golden.json', import.meta.url), 'utf8')) as {
  decode: { centre: number; frames: number; logits: number[]; expected: number }[];
  window: { mel: number[]; mean: number[]; std: number[]; own: number[]; other: number[];
    selected: { edge: number; position: number; values: number[] }[] };
};

for (const item of golden.candidates) test(`actual Python constrained candidates: ${item.name}`, () => {
  assert.deepEqual(segmentationCandidates(new Float32Array(item.probs), new Float32Array(item.db)), item.rows);
});
for (const item of golden.assembly) test(`actual Python final rows: ${item.name}`, () => {
  assert.deepEqual(assembleSegmentationRows(item.candidates, item.starts, item.ends), item.rows);
});
test('actual Python energy6, missing peer and mismatched tails', () => {
  for (const item of golden.energy) assert.deepEqual(Array.from(segmentationEnergy(new Float32Array(item.own),
    item.other && new Float32Array(item.other), item.count, item.start)), item.expected);
});
test('original channel mean, partial 10ms RMS and no conditioning', () => {
  const audio = originalSegmentationAudio([new Float32Array([1, -1]), new Float32Array([0, 1])], 16000);
  assert.deepEqual(Array.from(audio), [.5, 0]);
  const samples = new Float32Array(161); samples[160] = .5;
  const db = segmentationDbfs(samples);
  assert.equal(db[0], Math.fround(SEGMENTATION_DB_FLOOR));
  assert.ok(Math.abs(db[1] - 20 * Math.log10(.5)) < 1e-6);
  assert.equal(segmentationDbfs(new Float32Array()).length, 0);
  assert.throws(() => originalSegmentationAudio([new Float32Array(2), new Float32Array(1)], 16000));
});
test('paired encoder alignment keeps own masks when peer is absent or shorter', () => {
  const chunk = { coreStart: 1, coreEnd: 3, start: 1, end: 3, frames: 4 };
  const own = new Float32Array([1, 2, 3, 4, 5, 6]), peer = new Float32Array([7, 8, 9, 10]);
  const packed = packSegmentationChunk(own, peer, new Float32Array(12).fill(-20), null, chunk, 2);
  assert.deepEqual(Array.from(packed.own), [3, 4, 5, 6, 0, 0, 0, 0]);
  assert.deepEqual(Array.from(packed.other), [9, 10, 0, 0, 0, 0, 0, 0]);
  assert.deepEqual(Array.from(packed.mask), [1, 1, 0, 0]);
  assert.deepEqual(Array.from(packed.energy.subarray(12)), Array(12).fill(0));
  assert.ok(packSegmentationChunk(own, null, new Float32Array(12), null, chunk, 2).other.every(x => x === 0));
  assert.throws(() => packSegmentationChunk(own, new Float32Array(3), new Float32Array(), null, chunk, 2));
  const plans = [...segmentationChunks(1501)];
  assert.deepEqual(plans.map(p => [p.coreStart, p.coreEnd]), [[0, 750], [750, 1500], [1500, 1501]]);
  assert.equal(plans[2].end, 1501);
});
test('refinement nearest ties select first onset; no learned row is RMS-gated', () => {
  const db = new Float32Array(50).fill(-90); db.fill(-20, 10, 15); db.fill(-20, 30, 40);
  assert.equal(refineSegmentationRows([[.2, .45]], db)[0][0], .1);
  assert.deepEqual(segmentationCandidates(new Float32Array(Array.from({ length: 18 }, (_, i) => i % 3 === 0 ? .9 : 0)), new Float32Array(21).fill(-90)), [[0, .24]]);
});
test('actual Python windows preserve cache quantization, missing peer and zero probability channels', () => {
  const item = edges.window, mel = new Float32Array(item.mel);
  const packed = packEdgeWindows([{ row: 0, kind: 0, centre: 0 }, { row: 0, kind: 1, centre: 3 }],
    new Float32Array(item.own), new Float32Array(item.other), { mean: new Float32Array(item.mean), std: new Float32Array(item.std) },
    (frame, target) => target.set(mel.subarray(frame * 64, (frame + 1) * 64)));
  for (const selected of item.selected) {
    const at = (selected.edge * 61 + selected.position) * 71;
    assert.deepEqual(Array.from(packed.data.subarray(at, at + 71)), selected.values);
  }
  assert.equal(packed.valid[29], 0); assert.equal(packed.valid[30], 1); assert.equal(packed.valid[33], 1); assert.equal(packed.valid[34], 0);
  for (let i = 0; i < 122; i++) assert.deepEqual(Array.from(packed.data.subarray(i * 71 + 66, i * 71 + 69)), [0, 0, 0]);
});
test('actual Python masked argmax includes last boundary and middle-of-ties', () => {
  for (const item of edges.decode) {
    const valid = Uint8Array.from({ length: 61 }, (_, i) => +(item.centre - 30 + i >= 0 && item.centre - 30 + i <= item.frames));
    assert.deepEqual(decodeEdgeLogits(new Float32Array(item.logits), valid, [{ row: 0, kind: 1, centre: item.centre }]), [item.expected]);
  }
  assert.deepEqual(decodeEdgeLogits(new Float32Array(61), new Uint8Array(61), [{ row: 0, kind: 0, centre: 100 }]), [null]);
  assert.deepEqual([...segmentationEdgeRequests([[0, .21]])], [{ row: 0, kind: 0, centre: 0 }, { row: 0, kind: 1, centre: 21 }]);
});
test('edge frontend silence remains -100dB, bounded reads and complete two-pass statistics', () => {
  const reader = createEdgeMelReader(new Float32Array(321), { hann: new Float32Array(400), filterbank: new Float32Array(64 * 257) });
  assert.equal(reader.frames, 3);
  const stats = createEdgeStatisticsAccumulator(3);
  stats.addMean(reader.read(0, 1)); stats.addMean(reader.read(1, 2)); stats.beginVariance();
  stats.addVariance(reader.read(0, 2)); stats.addVariance(reader.read(2, 1));
  const result = stats.finish();
  assert.ok(result.mean.every(x => x === -100)); assert.ok(result.std.every(x => x === Math.fround(.001)));
  assert.throws(() => reader.read(2, 2));
  assert.throws(() => createEdgeStatisticsAccumulator(1).finish());
});

test('original resample-poly waveform matches scipy golden without preprocessing or tail loss', () => {
  const fixture = JSON.parse(readFileSync(new URL('./fixtures/local-e2e-resample-golden.json', import.meta.url), 'utf8')) as {
    cases: { rate: number; samples: number[]; expected: number[] }[];
  };
  for (const item of fixture.cases) {
    const actual = originalSegmentationAudio([new Float32Array(item.samples)], item.rate);
    assert.equal(actual.length, item.expected.length);
    for (let i = 0; i < actual.length; i++) assert.ok(Math.abs(actual[i] - item.expected[i]) <= 1e-6, `rate ${item.rate}, sample ${i}`);
  }
});

test('actual Torch edge frontend golden: exported coefficients, cache, lane stats and chunk clock', () => {
  const fixture = JSON.parse(readFileSync(new URL('./fixtures/local-e2e-edge-mel-golden.json', import.meta.url), 'utf8')) as {
    samples: number[]; coefficients: { hann: number[]; filterbank: number[] };
    melCached: number[][]; mean: number[]; std: number[];
  };
  const reader = createEdgeMelReader(new Float32Array(fixture.samples), fixture.coefficients);
  const accumulator = createEdgeStatisticsAccumulator(reader.frames);
  assert.equal(reader.frames, fixture.melCached.length);
  const chunks: Float32Array[] = [];
  for (let frame = 0; frame < reader.frames; frame += 2) {
    const chunk = reader.read(frame, Math.min(2, reader.frames - frame));
    chunks.push(chunk); accumulator.addMean(chunk);
    for (let i = 0; i < chunk.length; i++) {
      const expected = fixture.melCached[frame + Math.floor(i / 64)][i % 64];
      // Independent JS FFT vs Torch CPU FFT may straddle one FP16 cache ULP.
      assert.ok(Math.abs(chunk[i] - expected) <= .0625, `mel frame ${frame + Math.floor(i / 64)} band ${i % 64}`);
    }
  }
  accumulator.beginVariance();
  for (const chunk of chunks) accumulator.addVariance(chunk);
  const stats = accumulator.finish();
  for (let band = 0; band < 64; band++) {
    assert.ok(Math.abs(stats.mean[band] - fixture.mean[band]) <= .0625, `mean band ${band}`);
    assert.ok(Math.abs(stats.std[band] - Math.max(.001, fixture.std[band])) <= .0625, `std band ${band}`);
  }
  const whole = reader.read(0, reader.frames);
  assert.deepEqual(Array.from(whole), chunks.flatMap(chunk => Array.from(chunk)));
});

test('FP16 encoder chunks preserve raw bits and zero-fill mismatched peers without lane conversion', () => {
  const own = new Uint16Array([0x3c00, 0xbc00, 0x3800, 0x4000, 0x0001, 0x8000]);
  const peer = new Uint16Array([0x4000, 0x4200, 0x4400, 0x4500]);
  const chunk = { coreStart: 1, coreEnd: 3, start: 1, end: 3, frames: 4 };
  const packed = packSegmentationChunk(own, peer, new Float32Array(12), null, chunk, 2);
  assert.ok(packed.own instanceof Uint16Array);
  assert.deepEqual(Array.from(packed.own), [0x3800, 0x4000, 0x0001, 0x8000, 0, 0, 0, 0]);
  assert.deepEqual(Array.from(packed.other), [0x4400, 0x4500, 0, 0, 0, 0, 0, 0]);
  assert.deepEqual(Array.from(packed.mask), [1, 1, 0, 0]);
});
