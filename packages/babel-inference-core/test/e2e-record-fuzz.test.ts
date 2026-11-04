import test from 'node:test';
import assert from 'node:assert/strict';
import { assembleSegmentationRows } from '../src/e2e-segmentation';
import { learnedRowSamples } from '../src/e2e-shared';
import { failureCategory, runRecordCase } from './e2e-record-fuzz';

// Long runs: node --import tsx scripts/fuzz-e2e-record.ts --seed <first> --cases <count>
const SEEDS = 250;

test(`random model outputs never produce an invalid e2e decode record (seeds 1-${SEEDS})`, async t => {
  const failures: string[] = [];
  let rows = 0, llmPieces = 0;
  for (let seed = 1; seed <= SEEDS; seed++) {
    const result = await runRecordCase(seed);
    rows += result.rows;
    llmPieces += result.llmPieces;
    for (const failure of result.failures) failures.push(`seed ${seed} ${failureCategory(failure)} ${JSON.stringify(failure.text ?? '')}`);
  }
  t.diagnostic(`${SEEDS} lanes, ${rows} learned rows, ${llmPieces} LLM pieces`);
  assert.deepEqual(failures.slice(0, 10), []);
  assert.ok(rows > 10 * SEEDS / 2);
});

test('a CTC row decoding an empty SKAZ group (`{СКАЗ: }`) keeps a valid timing record (long-run seed 44198)', async () => {
  assert.deepEqual((await runRecordCase(44198)).failures, []);
});

test('learned edges that cross a short neighbour never leave overlapping rows', () => {
  // The middle candidate's learned edges both lie before its own start; resolving the first collision empties it,
  // and the third row's learned start (0.8 s) still lies inside the first row (which ends at 1.2 s).
  const rows = assembleSegmentationRows([[0, 0.98], [1, 1.02], [1.05, 2]], [0, 1.2, 0.8], [1.25, 1.22, 2]);
  assert.deepEqual(rows, [[0, 1.2], [1.2, 2]]);
});

test('learned rows narrower than one sample are dropped on the sample clock', () => {
  assert.deepEqual(learnedRowSamples([[1, 1.00001], [1.00001, 2]]), [{ startSample: 16_000, endSample: 32_000 }]);
});
