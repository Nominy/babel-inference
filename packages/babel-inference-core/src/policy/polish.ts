import orthography from './e2e-orthography.json';

/**
 * Project-rule rendering of finished draft rows. Runs after decoding, so the decoder contract,
 * its unit records and the LM parity proof are unchanged. Data: scripts/make_e2e_orthography.py.
 *
 * Row rules (outside `<tags>`, `[tags]` and `{СКАЗ: …}` groups):
 * - one-word repetition is a stutter: `в в` and `это-- это` become `в- в` / `это- это` (пунктуация-тире-дефис);
 * - a capitalized ordinary word after a comma starts a sentence: the comma becomes a period;
 * - ё becomes е unless the form is a Helper linter exception or capitalized (the "Unnecessary ё" linter);
 * - angle tags are spaced inside, curly and square tags are spaced from the preceding word.
 * Lane rules (one speaker's rows in time order):
 * - a lowercase row continuing an unfinished previous row: previous ends `--`, this row starts `...`
 *   (сегментация-прерванная-речь); after a `--` row it just gains `...`;
 * - any other lowercase row start is capitalized (пунктуация-заглавные-буквы);
 * - a row still ending mid-sentence trails off with `...` (пунктуация-многоточие).
 */

const YO_EXCEPTIONS: ReadonlySet<string> = new Set(orthography.yoExceptions);
const SENTENCE_CASE_WORDS: ReadonlySet<string> = new Set(orthography.sentenceCaseWords);

const PROTECTED = /(<[^>]+>|\[[^\]]+\]|\{[^}]*\})/u;
const LETTER = /[\p{L}]/u;
const WORD_EDGE_PUNCTUATION = /^[.,?!:;"»)…-]+|[.,?!:;"»)…-]+$/gu;
const TRAILING_MARKUP = /((?:\s*(?:<\/[^>]+>|\[[^\]]+\]))*)\s*$/u;
const LEADING_MARKUP = /^((?:\s*(?:<[^/][^>]*>|\[[^\]]+\]))*\s*)/u;

function outsideMarkup(text: string, transform: (plain: string) => string): string {
  return text.split(PROTECTED).map((part, index) => index % 2 ? part : transform(part)).join('');
}

function stutters(text: string): string {
  return text
    .replace(/(?<![\p{L}\p{N}-])([\p{L}\p{N}]+) (\1)(?![\p{L}\p{N}-])/giu, '$1- $2')
    .replace(/(?<![\p{L}\p{N}-])([\p{L}\p{N}]+)-- (\1)(?=[\s,.?!]|$)/giu, '$1- $2');
}

function commaBeforeSentenceStart(text: string): string {
  const parts = text.split(/(\s+)/u);
  let previous = -1;
  for (let index = 0; index < parts.length; index++) {
    const token = parts[index]!;
    if (!token.trim()) continue;
    if (previous >= 0 && parts[previous]!.endsWith(',')) {
      const core = token.replace(/^["«(]+/u, '');
      const word = core.replace(WORD_EDGE_PUNCTUATION, '').toLocaleLowerCase('ru');
      if (/^\p{Lu}/u.test(core) && word.length > 1 && core !== core.toLocaleUpperCase('ru') && SENTENCE_CASE_WORDS.has(word)) {
        parts[previous] = parts[previous]!.slice(0, -1) + '.';
      }
    }
    previous = index;
  }
  return parts.join('');
}

function unnecessaryYo(text: string): string {
  return text.replace(/[А-Яа-яЁё]+(?:-[А-Яа-яЁё]+)*/gu, word => {
    if (!/ё/iu.test(word) || /^\p{Lu}/u.test(word) || YO_EXCEPTIONS.has(word.toLocaleLowerCase('ru'))) return word;
    return word.split('-').map(part => YO_EXCEPTIONS.has(part.toLocaleLowerCase('ru')) || /^\p{Lu}/u.test(part)
      ? part : part.replace(/ё/gu, 'е')).join('-');
  });
}

function tagSpacing(text: string): string {
  return text
    .replace(/(<[^/>][^>]*>)\s*/gu, '$1 ')
    .replace(/\s*(<\/[^>]+>)/gu, ' $1')
    .replace(/(?<=\S)(\{)/gu, ' $1')
    .replace(/(?<=[^\s(])(\[)/gu, ' $1')
    .replace(/(\])(?=[^\s.,?!:;<)\]])/gu, '$1 ')
    .replace(/ {2,}/gu, ' ')
    .trim();
}

/** One row's text under the row rules; rows without context (segment redraft) use only this. */
export function polishRowText(text: string): string {
  let result = outsideMarkup(text, stutters);
  result = outsideMarkup(result, commaBeforeSentenceStart);
  result = outsideMarkup(result, unnecessaryYo);
  return tagSpacing(result);
}

/** The "Unnecessary ё" row rule alone: LLM rows keep the decoder's text except for this linter rule. */
export function unnecessaryYoText(text: string): string {
  return outsideMarkup(text, unnecessaryYo);
}

function withoutTrailingMarkup(text: string): { core: string; tail: string } {
  const match = TRAILING_MARKUP.exec(text)!;
  return { core: text.slice(0, text.length - match[0].length).trimEnd(), tail: match[1] ?? '' };
}

/** One speaker's polished rows in time order -> rows under the lane continuation rules. */
export function polishLaneRows(texts: readonly string[]): string[] {
  const out = [...texts];
  for (let index = 0; index < out.length; index++) {
    const current = out[index]!;
    const body = current.replace(LEADING_MARKUP, ''), head = current.slice(0, current.length - body.length);
    const letter = LETTER.exec(body)?.[0] ?? '';
    const previous = index > 0 ? withoutTrailingMarkup(out[index - 1]!) : null;
    const unfinished = previous !== null && !/[.?!]["»]?$/u.test(previous.core);
    // A row opening with "..." always continues a previous row, which must then end with "--".
    const opensWithEllipsis = body.startsWith('...') || body.startsWith('…');
    if (!opensWithEllipsis && (!letter || letter === letter.toLocaleUpperCase('ru'))) continue;
    if (unfinished) {
      if (!previous.core.endsWith('--') && !previous.core.endsWith('...')) {
        out[index - 1] = previous.core.replace(/[,;:]+$/u, '') + '--' + previous.tail;
      }
      if (!opensWithEllipsis) out[index] = head + '...' + body;
    } else if (!opensWithEllipsis) {
      const at = body.indexOf(letter);
      out[index] = head + body.slice(0, at) + letter.toLocaleUpperCase('ru') + body.slice(at + 1);
    }
  }
  for (let index = 0; index < out.length; index++) {
    const { core, tail } = withoutTrailingMarkup(out[index]!);
    if (core && /[\p{L}\p{N},;:]$/u.test(core) && !core.endsWith('--') && !core.endsWith('...')) {
      out[index] = core.replace(/[,;:]+$/u, '') + '...' + tail;
    }
  }
  return out;
}
