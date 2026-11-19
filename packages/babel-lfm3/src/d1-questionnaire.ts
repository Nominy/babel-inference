import type { D1Question, D1Questions } from './d1-choices';

interface Item { id: string; question: D1Question; evidence?: unknown }

/** Private suffixes address specific state records; unrelated batches do not share edit evidence. */
export function decisionState(shared: unknown, batch: readonly Item[]): unknown {
  const entries = batch.filter(item => item.evidence !== undefined);
  return entries.length ? { reference: shared, evidence: Object.fromEntries(entries.map(item => [item.id,item.evidence])) } : shared;
}

/** One trained choice readout per question. Human referral is a legitimate answer. */
export function workspaceQuestions(batch: readonly Item[]): D1Questions {
  return Object.fromEntries(batch.map(({ id, question }) => [id, {
    ...question, criteria: { ...question.criteria, __unresolved: 'Insufficient or conflicting evidence: refer to a human reviewer.' },
  }]));
}
