import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { assembleSegmentationRows, extractSegmentationCtcAux, loudestSegmentationPeer, originalSegmentationAudio,
  packSegmentationAuxChunk, packSegmentationChunk, poolVocalGuardAux, refineSegmentationRows,
  segmentationCandidates, segmentationChunks, segmentationDbfs, segmentationEnergy, segmentationPeer, SEGMENTATION_DB_FLOOR,
  type PackedSegmentationChunk, type SegmentationChunk, type SegmentationPeer, type SegmentationRow } from '../src/e2e-segmentation';
import { createEdgeMelReader, createEdgeStatisticsAccumulator, decodeEdgeLogits, packEdgeWindows,
  packEdgeWindowsV3, segmentationEdgeRequests, vocalGuardDbfs } from '../src/e2e-edge-frontend';
import { float32ToFloat16 } from '../src/audio-dsp';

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

/** A synthetic lane: `dim`-wide features whose every value is `id * 1000 + frame`, and 10 ms dBFS frames from `level`. */
function syntheticLane(id: number, frames: number, level: (frame10ms: number) => number, dim = 4) {
  const features = new Float32Array(frames * dim);
  for (let frame = 0; frame < frames; frame++) features.fill(id * 1000 + frame, frame * dim, (frame + 1) * dim);
  return { features, db: Float32Array.from({ length: frames * 4 }, (_, index) => level(index)) };
}

test('experimental 3-lane peer: each 40 ms frame takes the loudest other lane by its other_max, switching with loudness', () => {
  const frames = 6, dim = 4;
  // Lane 0 is the own lane. Lane 1 is loud in frames 0-2, lane 2 in frames 3-5; at frame 1 lane 2 has a louder MEAN but a
  // quieter MAX than lane 1, so other_max (not the mean) decides; frame 4 ties at the max and keeps the earlier lane.
  const own = syntheticLane(0, frames, () => -10, dim);
  const one = syntheticLane(1, frames, i => (i < 12 ? -20 : -60), dim);
  const two = syntheticLane(2, frames, i => (i < 4 ? -70 : i < 8 ? (i === 4 ? -30 : -22) : i >= 16 && i < 20 ? -60 : i < 12 ? -70 : -25), dim);
  two.db[17] = -20; one.db[17] = -20;
  const peer = loudestSegmentationPeer([one, two], frames, dim);
  assert.deepEqual(Array.from(peer.sources), [0, 0, 0, 1, 0, 1]);
  for (let frame = 0; frame < frames; frame++) {
    const source = [one, two][peer.sources[frame]];
    assert.deepEqual(Array.from(peer.features.subarray(frame * dim, (frame + 1) * dim)), Array.from(source.features.subarray(frame * dim, (frame + 1) * dim)));
    assert.deepEqual(Array.from(peer.db.subarray(frame * 4, frame * 4 + 4)), Array.from(source.db.subarray(frame * 4, frame * 4 + 4)));
  }
  // The head's other_* energy channels are exactly the chosen lane's, frame by frame.
  const energy = segmentationEnergy(own.db, peer.db, frames);
  for (let frame = 0; frame < frames; frame++) {
    const chosen = segmentationEnergy(own.db, [one, two][peer.sources[frame]].db, frames);
    assert.deepEqual(Array.from(energy.subarray(frame * 6, frame * 6 + 6)), Array.from(chosen.subarray(frame * 6, frame * 6 + 6)));
  }
  // The edge head's peer column is the per-10 ms max over the other lanes.
  assert.deepEqual(Array.from(peer.edgeDb), Array.from(one.db, (value, index) => Math.max(value, two.db[index])));
  // Through segmentationPeer, lane 1's peer is chosen from lanes 0 and 2 (never itself).
  const middle = segmentationPeer([own, one, two], 1, frames, dim, 'loudest')!;
  assert.deepEqual(Array.from(middle.features.subarray(0, dim)), [0, 0, 0, 0]);
});

test('experimental peer: a shorter other lane contributes nothing past its end (floor dB, zero features)', () => {
  const dim = 2, long = syntheticLane(1, 3, () => -40, dim), short = syntheticLane(2, 1, () => -5, dim);
  const peer = loudestSegmentationPeer([short, long], 3, dim);
  assert.deepEqual(Array.from(peer.sources), [0, 1, 1]);
  assert.deepEqual(Array.from(peer.features), [2000, 2000, 1001, 1001, 1002, 1002]);
  assert.equal(peer.edgeDb.length, 12);
  assert.deepEqual(Array.from(peer.edgeDb.subarray(0, 4)), [-5, -5, -5, -5]);
  assert.deepEqual(Array.from(peer.edgeDb.subarray(4)), new Array(8).fill(-40));
});

type HalfLane = { features: Uint16Array; db: Float32Array };
/** The head inputs inferLearnedRows packs for `own` against `peer` (null: no peer). */
function packWithPeer(own: HalfLane, peer: SegmentationPeer<Uint16Array> | null, chunk: SegmentationChunk): PackedSegmentationChunk<Uint16Array> {
  return packSegmentationChunk(own.features, peer?.features ?? null, own.db, peer?.db ?? null, chunk);
}

test('one or two lanes: the peer is the other lane itself, so packed head and edge inputs are byte-identical', () => {
  const frames = 900, dim = 768;
  const lane = (seed: number) => {
    const features = Uint16Array.from({ length: frames * dim }, (_, index) => (index * 2654435761 + seed) % 65536 & 0x7bff);
    return { features, db: Float32Array.from({ length: frames * 4 - 3 * seed }, (_, index) => -90 + ((index * 37 + seed) % 80)) };
  };
  const lanes = [lane(1), lane(2)];
  for (const laneIndex of [0, 1]) {
    const own = lanes[laneIndex], other = lanes[1 - laneIndex];
    const peer: SegmentationPeer<Uint16Array> = segmentationPeer(lanes, laneIndex, frames, dim)!;
    assert.equal(peer.features, other.features);
    assert.equal(peer.db, other.db);
    assert.equal(peer.edgeDb, other.db);
    for (const chunk of segmentationChunks(frames)) {
      const before = packSegmentationChunk(own.features, other.features, own.db, other.db, chunk), after = packWithPeer(own, peer, chunk);
      for (const key of ['own', 'other', 'energy', 'mask'] as const) {
        assert.deepEqual(Buffer.from(after[key].buffer), Buffer.from(before[key].buffer));
      }
    }
    const requests = [{ row: 0, kind: 0 as const, centre: 5 }, { row: 0, kind: 1 as const, centre: frames * 4 - 2 }];
    const stats = { mean: new Float32Array(64), std: new Float32Array(64).fill(1) }, mel = (_: number, target: Float32Array) => target.fill(0.5);
    const before = packEdgeWindows(requests, own.db, other.db, stats, mel), after = packEdgeWindows(requests, own.db, peer.edgeDb, stats, mel);
    assert.deepEqual(Buffer.from(after.data.buffer), Buffer.from(before.data.buffer));
    assert.deepEqual(Buffer.from(after.valid.buffer), Buffer.from(before.valid.buffer));
  }
  assert.equal(segmentationPeer([lanes[0]], 0, frames, dim), null);
});

test('silent 3+ lane mode packs every lane exactly as that lane timed alone; a missing mode is refused', () => {
  const frames = 300, dim = 768;
  const lane = (seed: number) => ({
    features: Uint16Array.from({ length: frames * dim }, (_, index) => (index * 40503 + seed * 7919) % 65536 & 0x7bff),
    db: Float32Array.from({ length: frames * 4 }, (_, index) => -90 + ((index * 13 + seed * 29) % 85))
  });
  const lanes = [lane(1), lane(2), lane(3)];
  for (const [laneIndex, own] of lanes.entries()) {
    const silent: SegmentationPeer<Uint16Array> | null = segmentationPeer(lanes, laneIndex, frames, dim, 'silent');
    const alone: SegmentationPeer<Uint16Array> | null = segmentationPeer([own], 0, frames, dim);
    assert.deepEqual([silent, alone], [null, null], 'silent mode feeds the head exactly the no-peer input of a lane timed alone');
    for (const chunk of segmentationChunks(frames)) {
      const packed = packWithPeer(own, silent, chunk), lone = packWithPeer(own, alone, chunk);
      for (const key of ['own', 'other', 'energy', 'mask'] as const) assert.deepEqual(Buffer.from(packed[key].buffer), Buffer.from(lone[key].buffer));
    }
    const requests = [{ row: 0, kind: 0 as const, centre: 40 }];
    const stats = { mean: new Float32Array(64), std: new Float32Array(64).fill(1) }, mel = (_: number, target: Float32Array) => target.fill(0.25);
    assert.deepEqual(Buffer.from(packEdgeWindows(requests, own.db, silent?.edgeDb ?? null, stats, mel).data.buffer),
      Buffer.from(packEdgeWindows(requests, own.db, alone?.edgeDb ?? null, stats, mel).data.buffer));
  }
  assert.throws(() => segmentationPeer(lanes, 0, frames, dim), /explicit multi-peer mode/);
});

test('segmentation-v3 CTC aux, VocalGuard pooling, 101x77 edge windows and half-50 argmax decode', () => {
  const frames40 = 4, frames10 = 16, vocab = 5, blankId = 4;
  const logProbs = new Uint16Array(frames40 * vocab);
  for (let t = 0; t < frames40; t++) {
    const probs = t === 1 ? [0.05, 0.7, 0.1, 0.05, 0.1] : [0.01, 0.01, 0.01, 0.02, 0.95];
    for (let v = 0; v < vocab; v++) logProbs[t * vocab + v] = float32ToFloat16(Math.log(probs[v]!));
  }
  const ctcAux = extractSegmentationCtcAux(logProbs, frames40, vocab, blankId, new Set([1, 2]));
  assert.ok(Math.abs(ctcAux[4]! - 0.9) < 1e-2 && Math.abs(ctcAux[5]! - 0.8) < 1e-2 && Math.abs(ctcAux[6]! - 0.7) < 1e-2);
  assert.ok(ctcAux[0]! < 0.06 && ctcAux[3]! >= 0 && ctcAux[3]! <= 1);

  const guard10 = new Float32Array(frames10 * 2);
  for (let i = 0; i < 4; i++) { guard10[(4 + i) * 2] = 0.2 + i * 0.2; guard10[(4 + i) * 2 + 1] = 0.1 + i * 0.1; }
  const guardAux = poolVocalGuardAux(guard10, frames40);
  assert.ok(Math.abs(guardAux[4]! - 0.5) < 1e-6 && Math.abs(guardAux[5]! - 0.8) < 1e-6);
  assert.ok(Math.abs(guardAux[6]! - 0.25) < 1e-6 && Math.abs(guardAux[7]! - 0.4) < 1e-6);

  const chunk: SegmentationChunk = { coreStart: 0, coreEnd: 4, start: 0, end: 4, frames: 6 };
  const auxChunk = packSegmentationAuxChunk(ctcAux, guardAux, chunk);
  assert.equal(auxChunk.ctcAux.length, 24);
  assert.deepEqual(Array.from(auxChunk.ctcAux.subarray(16)), [0, 0, 0, 0, 0, 0, 0, 0]);

  const vgDb = vocalGuardDbfs(new Float32Array(320));
  assert.equal(vgDb.length, 2);
  assert.equal(vgDb[0], -100);

  const ownDb = new Float32Array(frames10).fill(-30);
  const segProbs = new Float32Array(frames40 * 3).fill(0.5);
  const stats = { mean: new Float32Array(64), std: new Float32Array(64).fill(1) };
  const requests = [{ row: 0, kind: 0 as const, centre: 5 }, { row: 0, kind: 1 as const, centre: 12 }];
  const packed = packEdgeWindowsV3(requests, ownDb, null, segProbs, ctcAux, guard10, stats, (_, t) => t.fill(0.25));
  assert.equal(packed.data.length, 2 * 101 * 77);
  assert.equal(packed.valid.length, 2 * 101);
  // Edge 0 centre=5 -> position 50 is frame 5 (inside), position 44 is frame -1 (outside)
  assert.equal(packed.valid[44], 0);
  assert.equal(packed.valid[45], 1);
  assert.equal(packed.valid[50], 1);
  assert.equal(packed.data[50 * 77 + 75], 1);
  assert.equal(packed.data[50 * 77 + 76], 0);
  assert.equal(packed.data[(101 + 50) * 77 + 75], -1);
  const logits = new Float32Array(2 * 101).fill(-10);
  logits[52] = 5; // centre 5 -> frame 7 -> 0.07s
  logits[101 + 54] = 5; // centre 12 -> frame 16 (track tail boundary) -> 0.16s
  assert.deepEqual(decodeEdgeLogits(logits, packed.valid, requests, 50), [0.07, 0.16]);
});
