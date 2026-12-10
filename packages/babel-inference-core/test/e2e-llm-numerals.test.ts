import test from 'node:test';
import assert from 'node:assert/strict';
import { e2eLlmNumeralText } from '../src/e2e-text';
import type { E2ETextResources } from '../src/e2e-numerals';

// Numeral lemmas as the reference morphology answers them (`ru_numerals.lemma`).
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
  // Clock halves, ranges, plain numbers, ordinal endings and grouping.
  assert.equal(fix('маяк включится в 1:30 {СКАЗ: полдевятого}.'), 'маяк включится в 8:30 {СКАЗ: полдевятого}.');
  assert.equal(fix('фонарь горел до 8:30 {СКАЗ: полвосьмого} вечера'), 'фонарь горел до 7:30 {СКАЗ: полвосьмого} вечера');
  assert.equal(fix('автомат выключится в 1:30 {СКАЗ: полпервого}'), 'автомат выключится в 12:30 {СКАЗ: полпервого}');
  assert.equal(fix('около 14-14. {СКАЗ: двенадцати четырнадцати} Замерили.'), 'около 12-14. {СКАЗ: двенадцати четырнадцати} Замерили.');
  assert.equal(fix('около 20:00 {СКАЗ: двадцати двух}. Записал.'), 'около 22 {СКАЗ: двадцати двух}. Записал.');
  assert.equal(fix('это 1 {СКАЗ: первая} станция'), 'это 1-я {СКАЗ: первая} станция');
  assert.equal(fix('будет 5 000, {СКАЗ: пять тысяч} точно'), 'будет 5000, {СКАЗ: пять тысяч} точно');
});

test('LLM numerals: what the words do not contradict, or the rules cannot spell, stays as decoded', () => {
  for (const text of [
    'за 3 {СКАЗ: три} секунды', '100% {СКАЗ: сто процентов} заряда', 'в 7:00 {СКАЗ: семь} утра', 'до 10:00-11:00 {СКАЗ: десяти одиннадцати}',
    'GPT {СКАЗ: джи пи ти} запущен', '2,5 {СКАЗ: два с половиной} метра', 'около {СКАЗ: три} раз', 'три лампы и 3 окна', 'без цифр [смешок] <смех-в-речи> ага </смех-в-речи>',
  ]) assert.equal(fix(text), text, text);
  // No tag is added or removed and nothing outside a `written {СКАЗ: …}` pair moves.
  const mixed = 'Ну, 1 {СКАЗ: первая} и 3 {СКАЗ: три}, а потом семь';
  assert.equal(fix(mixed), 'Ну, 1-я {СКАЗ: первая} и 3 {СКАЗ: три}, а потом семь');
});
