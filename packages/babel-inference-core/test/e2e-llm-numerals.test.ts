import test from 'node:test';
import assert from 'node:assert/strict';
import { e2eLlmNumeralText } from '../src/e2e-text';
import type { E2ETextResources } from '../src/e2e-numerals';

// Numeral lemmas as the frozen morphology answers them (ru_numerals.lemma) for the words of these cases. The full
// rule is checked against babel_experiment_runs/lfm3-data-efficient/m11/numeral_rule.py on 3,633 real texts with the
// bundle's resources (m11/staging/numeral-parity.ts).
const lemmas: Record<string, string> = {
  первая: 'первый', первый: 'первый', девятого: 'девятый', восьмого: 'восьмой', первого: 'первый', двенадцати: 'двенадцать',
  четырнадцати: 'четырнадцать', двадцати: 'двадцать', двух: 'два', семь: 'семь', десяти: 'десять', одиннадцати: 'одиннадцать',
  три: 'три', сто: 'сто', процентов: '', пять: 'пять', тысяч: 'тысяча',
};
const unit = (value: number) => ({ value, kind: 'unit' as const }), ordinal = (value: number) => ({ value, kind: 'ordinal' as const });
const resources: E2ETextResources = {
  numeralValues: { первый: ordinal(1), восьмой: ordinal(8), девятый: ordinal(9), два: unit(2), три: unit(3), пять: unit(5), семь: unit(7),
    десять: unit(10), одиннадцать: unit(11), двенадцать: unit(12), четырнадцать: unit(14), двадцать: unit(20), сто: unit(100),
    тысяча: { value: 1000, kind: 'multiplier' } },
  casefold: {},
  morphology: { lookup: word => ({ lemma: lemmas[word] ?? '', yoForms: [], dateWord: false }) },
};
const fix = (text: string) => e2eLlmNumeralText(text, resources);

test('LLM numerals: the spoken words decide the digits beside a СКАЗ tag', () => {
  // The decoder's typical slips (owner's edits of 2026-11-12): clock halves, ranges, plain numbers, ordinal endings.
  assert.equal(fix('часов или 1:30 {СКАЗ: полдевятого} даже.'), 'часов или 8:30 {СКАЗ: полдевятого} даже.');
  assert.equal(fix('до 8:30 {СКАЗ: полвосьмого} вечера'), 'до 7:30 {СКАЗ: полвосьмого} вечера');
  assert.equal(fix('в 1:30 {СКАЗ: полпервого}'), 'в 12:30 {СКАЗ: полпервого}');
  assert.equal(fix('там 14-14. {СКАЗ: двенадцати четырнадцати} Тошнило.'), 'там 12-14. {СКАЗ: двенадцати четырнадцати} Тошнило.');
  assert.equal(fix('раньше 20:00 {СКАЗ: двадцати двух}. И'), 'раньше 22 {СКАЗ: двадцати двух}. И');
  assert.equal(fix('там 1 {СКАЗ: первая} работа'), 'там 1-я {СКАЗ: первая} работа');
  assert.equal(fix('это 5 000, {СКАЗ: пять тысяч} да'), 'это 5000, {СКАЗ: пять тысяч} да');
});

test('LLM numerals: what the words do not contradict, or the rules cannot spell, stays as decoded', () => {
  for (const text of [
    'за 3 {СКАЗ: три} минуты', '100% {СКАЗ: сто процентов} да', 'в 7:00 {СКАЗ: семь} утра', 'до 10:00-11:00 {СКАЗ: десяти одиннадцати}',
    'GPT {СКАЗ: джи пи ти} тут', '2,5 {СКАЗ: два с половиной} года', 'где-то {СКАЗ: три} раза', 'три раза и 3 раза', 'без тегов [смешок] <смех-в-речи> да </смех-в-речи>',
  ]) assert.equal(fix(text), text, text);
  // No tag is added or removed and nothing outside a `written {СКАЗ: …}` pair moves.
  const mixed = 'Ну, 1 {СКАЗ: первая} и 3 {СКАЗ: три}, а потом семь';
  assert.equal(fix(mixed), 'Ну, 1-я {СКАЗ: первая} и 3 {СКАЗ: три}, а потом семь');
});
