import test from 'node:test';
import assert from 'node:assert/strict';
import { lfm3GreedyToken } from '@nominy/babel-lfm3/helpers';
import { lfm3GreedyEdgeCases } from './gpu-greedy-cases.js';

for (const { name, bits, suppress, expected } of lfm3GreedyEdgeCases()) {
  test(`greedy GPU oracle: ${name}`, () => {
    const logits = new Float32Array(bits.buffer, bits.byteOffset, bits.length);
    if (expected === null) {
      assert.throws(() => lfm3GreedyToken(logits, suppress), { message: 'LFM3 logits have no selectable token.' });
    } else {
      assert.equal(lfm3GreedyToken(logits, suppress), expected);
    }
  });
}
