import type { Morphology } from './morphology-analyzer';

/** Text resources of the SKAZ written-form renderer (ru_numerals): frozen numeral table, Python casefold, morphology. */
export interface E2ETextResources {
  numeralValues: Record<string, { value: number; kind: 'unit' | 'ordinal' | 'collective' | 'multiplier' }>;
  casefold: Record<string, string>;
  /** Frozen original engine; finite dictionaries cannot reproduce productive unknown-word analyses. */
  morphology: Morphology;
}

function casefold(text: string, resources: E2ETextResources): string {
  let result = '';
  for (const char of text) result += resources.casefold[char] ?? char.toLowerCase();
  return result;
}
function numeralLemma(word: string, resources: E2ETextResources): string {
  return resources.morphology.lookup(casefold(word, resources)).lemma;
}
/** ru_numerals.to_digits on words [start,end); a trailing процент* word in the range adds '%'. */
function digits(lemmas: readonly string[], percent: readonly boolean[], start: number, end: number,
  resources: E2ETextResources): string | undefined {
  const isPercent = end > start && percent[end - 1];
  const stop = end - (isPercent ? 1 : 0);
  if (stop === start) return undefined;
  let total = 0, current = 0, slot = 4;
  for (let position = start; position < stop; position++) {
    const lemma = lemmas[position];
    const part = Object.hasOwn(resources.numeralValues, lemma) ? resources.numeralValues[lemma] : undefined;
    if (!part || lemma === 'полтора') return undefined;
    const { value, kind } = part;
    if (kind === 'multiplier') {
      if (total && value >= total) return undefined;
      total += Math.max(current, 1) * value; current = 0; slot = 4; continue;
    }
    if (kind === 'collective' && stop - start !== 1) return undefined;
    if (kind === 'ordinal' && (position !== stop - 1 || value >= 1000)) return undefined;
    const partSlot = value >= 100 ? 3 : value >= 10 ? 2 : 1;
    if (partSlot >= slot) return undefined;
    current += value; slot = value >= 10 && value < 20 ? 0 : partSlot;
  }
  return String(total + current) + (isPercent ? '%' : '');
}
/** ru_numerals.to_digits of a spoken numeral phrase; undefined when the rules cannot spell it. */
export function e2eNumeralDigits(words: readonly string[], resources: E2ETextResources): string | undefined {
  const lemmas = words.map(word => numeralLemma(word, resources));
  const percent = words.map(word => /^процент/u.test(casefold(word, resources)));
  const single = digits(lemmas, percent, 0, words.length, resources);
  if (single !== undefined) return single;
  if (words.length === 1 && lemmas[0] === 'полтора') return '1,5';
  const isPercent = !!words.length && percent[words.length - 1];
  const body = words.length - (isPercent ? 1 : 0);
  // First valid cut wins; the second half is parsed only once the first one is a number.
  for (let cut = 1; cut < body; cut++) {
    const first = digits(lemmas, percent, 0, cut, resources);
    if (!first) continue;
    const second = digits(lemmas, percent, cut, body, resources);
    if (second && Number(first) < Number(second) && first.length === second.length) return first + '-' + second + (isPercent ? '%' : '');
  }
  return undefined;
}
/** ru_numerals.ordinal_suffix: `-го`/`-й`… for an ordinal followed by a non-date word. */
export function e2eOrdinalSuffix(spoken: string, nextWord: string, resources: E2ETextResources): string {
  const words = spoken.trim().split(/\s+/u);
  const following = casefold(nextWord.replace(/^[ ,.?!:;"«»]+|[ ,.?!:;"«»]+$/gu, ''), resources);
  const last = casefold(words[words.length - 1] ?? '', resources);
  if (resources.numeralValues[numeralLemma(last, resources)]?.kind !== 'ordinal'
    || resources.morphology.lookup(following).dateWord || last.length < 2) return '';
  return '-' + (/[аеёиоуыэюя]/u.test(last[last.length - 2]) ? last.slice(-1) : last.slice(-2));
}
/** "пол<ordinal>" clock times: полдевятого -> 8:30, полпервого -> 12:30; undefined for anything else. */
export function e2eHalfHourClock(spoken: string, resources: E2ETextResources): string | undefined {
  const half = /^пол[- ]?([а-яё]+)$/iu.exec(spoken.trim());
  if (!half) return undefined;
  const lemma = numeralLemma(half[1]!, resources);
  const part = Object.hasOwn(resources.numeralValues, lemma) ? resources.numeralValues[lemma] : undefined;
  if (part?.kind !== 'ordinal' || part.value < 1 || part.value > 12) return undefined;
  return `${part.value === 1 ? 12 : part.value - 1}:30`;
}
