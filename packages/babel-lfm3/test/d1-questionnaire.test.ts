import test from 'node:test';
import assert from 'node:assert/strict';
import { decisionState } from '../src/d1-questionnaire';

const item = (id: string, evidence?: unknown) =>
  ({ id, evidence, question: { type: 'choice' as const, instructions: 'compare', criteria: { none: 'no match' } } });

test('edit evidence stays in its own batch and a batch without evidence gets the shared state unchanged', () => {
  const first = [item('edit_0', 'pair 0'), item('edit_1', 'pair 1')];
  const second = [item('edit_2', 'pair 2'), item('plain')];
  assert.deepEqual(decisionState('all rules', first), { reference: 'all rules', evidence: { edit_0: 'pair 0', edit_1: 'pair 1' } });
  assert.deepEqual(decisionState('all rules', second), { reference: 'all rules', evidence: { edit_2: 'pair 2' } });
  assert.equal(decisionState('all rules', [item('plain')]), 'all rules');
});
