import test from 'node:test';
import assert from 'node:assert/strict';
import { polishLaneRows, polishRowText, unnecessaryYoText } from '../src/policy/polish';

test('one-word repetitions become single-dash stutters; multi-word cuts and commas are kept', () => {
  assert.equal(polishRowText('кот на на крыше он-- он спит.'), 'кот на- на крыше он- он спит.');
  assert.equal(polishRowText('Там кот-- там кот сидит, да, да.'), 'Там кот-- там кот сидит, да, да.');
  assert.equal(polishRowText('Я-- за высоким шкафом.'), 'Я-- за высоким шкафом.');
});

test('a capitalized ordinary word after a comma starts a new sentence; names stay mid-sentence', () => {
  assert.equal(polishRowText('я чиню макет, Мне нужно колесо.'), 'я чиню макет. Мне нужно колесо.');
  assert.equal(polishRowText('Сверь маршрут, Москва здесь.'), 'Сверь маршрут, Москва здесь.');
});

test('ё follows the Helper linter: exceptions and capitalized words keep it, СКАЗ payloads are untouched', () => {
  assert.equal(polishRowText('Ещё ёлка, всё обо всём, берёт, о нём.'), 'Ещё елка, всё обо всём, берёт, о нём.');
  assert.equal(polishRowText('ещё 3 {СКАЗ: трёх} Алёша пришёл.'), 'еще 3 {СКАЗ: трёх} Алёша пришел.');
  assert.equal(polishRowText('Это всё-таки ещё-ёлка.'), 'Это всё-таки еще-елка.');
});

test('the ё rule alone leaves stutters, commas, tag spacing and СКАЗ payloads as written', () => {
  assert.equal(unnecessaryYoText('ещё на на холме, Мне всё-таки <смех-в-речи>идёт</смех-в-речи>{СКАЗ: трёх} Алёша.'),
    'еще на на холме, Мне всё-таки <смех-в-речи>идет</смех-в-речи>{СКАЗ: трёх} Алёша.');
});

test('angle tags are spaced inside and curly/square tags are spaced from the preceding word', () => {
  assert.equal(polishRowText('<протяжная-речь>М,</протяжная-речь> да.'), '<протяжная-речь> М, </протяжная-речь> да.');
  assert.equal(polishRowText('беру{СКАЗ: один} зонт[смешок] да.'), 'беру {СКАЗ: один} зонт [смешок] да.');
});

test('a continued sentence ends the previous row with -- and opens the next with ...', () => {
  assert.deepEqual(polishLaneRows(['Это моё предложение, я его начинаю,', 'и заканчиваю.']),
    ['Это моё предложение, я его начинаю--', '...и заканчиваю.']);
  assert.deepEqual(polishLaneRows(['Я напечатал афи--', 'этикетку.']), ['Я напечатал афи--', '...этикетку.']);
  // Trailing tags stay outside the dash; a leading tag stays before the ellipsis.
  assert.deepEqual(polishLaneRows(['Я думаю [смешок]', '[вдох] что да.']), ['Я думаю-- [смешок]', '[вдох] ...что да.']);
});

test('other lowercase starts are capitalized and an unfinished last row trails off', () => {
  assert.deepEqual(polishLaneRows(['Всё понятно.', 'ну хорошо', '...а потом да.']), ['Всё понятно.', 'Ну хорошо--', '...а потом да.']);
  assert.deepEqual(polishLaneRows(['на полке лежит']), ['На полке лежит...']);
  assert.deepEqual(polishLaneRows(['Всё, да?', 'Да.']), ['Всё, да?', 'Да.']);
});
