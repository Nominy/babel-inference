import { MorphologyDawg } from './morphology-dawg';

/** Observable lookup answers of the frozen Python ru_numerals/pymorphy3 morphology. */
export interface MorphologyResult {
  lemma: string;
  yoForms: string[];
  dateWord: boolean;
}
export interface Morphology {
  lookup(word: string): MorphologyResult;
}

export interface MorphologyTables {
  schema: 'babel-ts-morphology-tables-v1';
  paradigms: number[][];
  tags: Array<{ text: string; productive: boolean; known: boolean; features: string; adverb: boolean }>;
  suffixes: string[];
  paradigmPrefixes: string[];
  knownPrefixes: string[];
  particles: string[];
  maxSuffixLength: number;
  numerals: string[];
  ordinals: string[];
  dateWords: string[];
  casefold: Record<string, string>;
  lower: Record<string, string>;
  alphabetic: string;
  latin: string;
  whitespace: string;
  numberWhitespace: string;
  punctuation: string;
  decimal: Record<string, string>;
}
interface Parse {
  word: string;
  tag: number;
  normal: string;
  score: number;
  // Structural method identity is significant for pymorphy3 duplicate removal.
  methods: unknown[][];
}

export class TypeScriptMorphology implements Morphology {
  private readonly words: MorphologyDawg;
  private readonly predictions: MorphologyDawg[];
  private readonly probabilities: MorphologyDawg;
  private readonly numerals: Set<string>;
  private readonly ordinals: Set<string>;
  private readonly dates: Set<string>;
  private readonly alphabetic: Set<string>;
  private readonly numberWhitespace: Set<string>;
  private readonly latin: Set<string>;
  private readonly whitespace: Set<string>;
  private readonly punctuation: Set<string>;
  private readonly cache = new Map<string, MorphologyResult>();

  constructor(private readonly tables: MorphologyTables, resources: ReadonlyMap<string, Uint8Array>) {
    if (tables.schema !== 'babel-ts-morphology-tables-v1') throw new Error('Unsupported morphology tables');
    const resource = (name: string): MorphologyDawg => {
      const bytes = resources.get(name);
      if (!bytes) throw new Error(`Missing morphology resource: ${name}`);
      return new MorphologyDawg(bytes);
    };
    this.words = resource('words.dawg');
    this.predictions = tables.paradigmPrefixes.map((_, id) => resource(`prediction-suffixes-${id}.dawg`));
    this.probabilities = resource('p_t_given_w.intdawg');
    this.numerals = new Set(tables.numerals);
    this.ordinals = new Set(tables.ordinals);
    this.dates = new Set(tables.dateWords);
    this.alphabetic = new Set(tables.alphabetic);
    this.latin = new Set(tables.latin);
    this.whitespace = new Set(tables.whitespace);
    this.numberWhitespace = new Set(tables.numberWhitespace);
    this.punctuation = new Set(tables.punctuation);
  }

  private dictionary(word: string): Parse[] {
    const result: Parse[] = [];
    for (const [fixed, records] of this.words.similarItems(word)) {
      for (const [paradigm, index] of records) result.push(this.form(fixed, paradigm!, index!, 1));
    }
    return result;
  }

  private form(word: string, paradigm: number, index: number, score: number): Parse {
    const data = this.tables.paradigms[paradigm]!;
    const size = data.length / 3;
    const suffix = this.tables.suffixes[data[index]!]!;
    const prefix = this.tables.paradigmPrefixes[data[size * 2 + index]!]!;
    const normal = index === 0 ? word : this.tables.paradigmPrefixes[data[size * 2]!]!
      + word.slice(prefix.length, suffix ? -suffix.length : undefined)
      + this.tables.suffixes[data[0]!]!;
    return { word, normal, tag: data[size + index]!, score, methods: [['dictionary', word, paradigm, index]] };
  }

  private shape(word: string, name: string, score = 0.9): Parse {
    const tag = this.tables.tags.findIndex(value => value.text === name);
    if (tag < 0) throw new Error(`Missing morphology tag: ${name}`);
    return { word, normal: word, tag, score, methods: [[name, word]] };
  }

  /** Full parse ordering is exposed for conversion-time parity, never Python-backed. */
  analyze(input: string): Parse[] {
    const word = Array.from(input, char => this.tables.lower[char] ?? char).join('');
    let result = this.dictionary(word);
    // lookup always casefolds first, so Russian uppercase-only initial units cannot fire.
    if (!result.length) {
      const numericChars = Array.from(word, char => this.tables.decimal[char] ?? char);
      let start = 0, end = numericChars.length;
      while (start < end && this.numberWhitespace.has(numericChars[start]!)) start += 1;
      while (end > start && this.numberWhitespace.has(numericChars[end - 1]!)) end -= 1;
      const numeric = numericChars.slice(start, end).join('');
      if (/^[+-]?[0-9](?:_?[0-9])*$/.test(numeric)) result = [this.shape(word, 'NUMB,intg')];
      else if (/^[+-]?(?:(?:[0-9](?:_?[0-9])*(?:[.,](?:[0-9](?:_?[0-9])*)?)?|[.,][0-9](?:_?[0-9])*)(?:e[+-]?[0-9](?:_?[0-9])*)?|inf(?:inity)?|nan)$/i.test(numeric)) result = [this.shape(word, 'NUMB,real')];
      else {
        const chars = Array.from(word);
        const nonspace = chars.filter(char => !this.whitespace.has(char));
        if (nonspace.length && nonspace.every(char => this.punctuation.has(char))) result = [this.shape(word, 'PNCT')];
        else {
          if (word && /^m{0,4}(cm|cd|d?c{0,3})(xc|xl|l?x{0,3})(ix|iv|v?i{0,3})\n?$/i.test(word.replace(/ı/g, 'i'))) result.push(this.shape(word, 'ROMN'));
          const letters = chars.filter(char => this.alphabetic.has(char));
          if (letters.length && letters.every(char => this.latin.has(char))) result.push(this.shape(word, 'LATN'));
        }
      }
    }
    const seen = new Set<string>();
    const append = (parse: Parse): void => {
      const key = JSON.stringify([parse.word, parse.tag, parse.methods[0]?.[2] ?? null]);
      if (!seen.has(key)) { seen.add(key); result.push(parse); }
    };
    if (!result.length) {
      for (const particle of this.tables.particles) {
        if (word.endsWith(particle) && word.length > particle.length) {
          for (const parse of this.analyze(word.slice(0, -particle.length))) append({ ...parse, word: parse.word + particle, normal: parse.normal + particle, score: parse.score * 0.9, methods: [...parse.methods, ['particle', particle]] });
          break;
        }
      }
    }
    if (!result.length && word.length >= 5 && word.startsWith('по-')
      && this.analyze(word.slice(3)).some(parse => this.tables.tags[parse.tag]!.adverb)) {
      result.push(this.shape(word, 'ADVB', 0.7));
    }
    if (!result.length && word.includes('-') && !word.startsWith('-') && !word.endsWith('-')
      && word.split('-').length === 2 && !this.tables.knownPrefixes.some(prefix => word.startsWith(prefix))) {
      const [left, right] = word.split('-') as [string, string];
      const leftParses = this.analyze(left), rightParses = this.analyze(right);
      for (const lp of leftParses) {
        if (!this.tables.tags[lp.tag]!.known) continue;
        for (const rp of rightParses) {
          if (this.tables.tags[lp.tag]!.features === this.tables.tags[rp.tag]!.features) result.push({ word: `${lp.word}-${rp.word}`, normal: `${lp.normal}-${rp.normal}`, tag: lp.tag, score: lp.score * 0.75, methods: [['hyphen', lp.methods, rp.methods]] });
        }
      }
      for (const rp of rightParses) {
        if (this.tables.tags[rp.tag]!.known) result.push({ ...rp, word: `${left}-${rp.word}`, normal: `${left}-${rp.normal}`, score: rp.score * 0.75, methods: [['hyphen', left, rp.methods]] });
      }
    }
    if (!result.length) {
      const prefixes = this.tables.knownPrefixes.filter(prefix => word.startsWith(prefix)).sort((a, b) => b.length - a.length);
      for (const prefix of prefixes) {
        if (Array.from(word.slice(prefix.length)).length < 3) continue;
        for (const parse of this.analyze(word.slice(prefix.length))) {
          if (this.tables.tags[parse.tag]!.productive) append({ ...parse, word: prefix + parse.word, normal: prefix + parse.normal, score: parse.score * 0.75, methods: [...parse.methods, ['knownPrefix', prefix]] });
        }
      }
    }
    if (!result.length) {
      const chars = Array.from(word);
      for (let i = 1; i <= Math.min(5, chars.length - 3); i += 1) {
        const prefix = chars.slice(0, i).join('');
        for (const parse of this.dictionary(chars.slice(i).join(''))) {
          parse.methods[0]![0] = 'unknownDictionary';
          if (this.tables.tags[parse.tag]!.productive) append({ ...parse, word: prefix + parse.word, normal: prefix + parse.normal, score: parse.score * 0.5, methods: [...parse.methods, ['unknownPrefix', prefix]] });
        }
      }
      // Unknown-prefix and known-suffix units share a non-terminal group.
      const predicted: Array<{ parse: Parse; count: number; prefixId: number }> = [];
      const totals = this.tables.paradigmPrefixes.map(() => 1);
      if (chars.length >= 4) {
        for (let prefixId = this.predictions.length - 1; prefixId >= 0; prefixId -= 1) {
          if (!word.startsWith(this.tables.paradigmPrefixes[prefixId]!)) continue;
          for (let n = this.tables.maxSuffixLength; n >= 1; n -= 1) {
            for (const [suffix, records] of this.predictions[prefixId]!.similarItems(chars.slice(-n).join(''), true)) {
              const fixed = chars.slice(0, Math.max(0, chars.length - n)).join('') + suffix;
              for (const [count, paradigm, index] of records) {
                const parse = this.form(fixed, paradigm!, index!, count!);
                parse.methods = [['fakeDictionary', fixed, paradigm, index], ['knownSuffix', suffix]];
                if (!this.tables.tags[parse.tag]!.productive) continue;
                totals[prefixId]! += count!;
                const key = JSON.stringify([fixed, parse.tag, paradigm]);
                if (seen.has(key)) continue;
                seen.add(key);
                predicted.push({ parse, count: count!, prefixId });
              }
            }
            if (totals[prefixId]! > 1) break;
          }
        }
      }
      for (const item of predicted) item.parse.score = item.count / totals[item.prefixId]! * 0.5;
      predicted.sort((a, b) => b.parse.score - a.parse.score);
      result.push(...predicted.map(item => item.parse));
    }
    if (!result.length) result.push(this.shape(word, 'UNKN', 1));
    const probabilities = result.map(parse => this.probabilities.integer(`${word}:${this.tables.tags[parse.tag]!.text}`) / 1_000_000);
    if (probabilities.reduce((a, b) => a + b, 0) === 0) {
      const factor = 1 / result.reduce((sum, parse) => sum + parse.score, 0);
      result = result.map(parse => ({ ...parse, score: parse.score * factor }));
    } else result = result.map((parse, index) => ({ ...parse, score: probabilities[index]! })).sort((a, b) => b.score - a.score);
    return result;
  }

  lookup(input: string): MorphologyResult {
    const cached = this.cache.get(input);
    if (cached) return cached;
    const fold = (value: string): string => Array.from(value, char => this.tables.casefold[char] ?? char).join('');
    const word = fold(input);
    let parses: Parse[] | undefined;
    let lemma = word.startsWith('полтор') ? 'полтора' : this.numerals.has(word) ? word : '';
    if (!lemma) {
      parses = this.analyze(word);
      for (const parse of parses.slice(0, 3)) {
        const normal = this.ordinals.has(parse.normal) ? parse.normal : parse.normal.replace(/ё/g, 'е');
        if (this.numerals.has(normal)) { lemma = normal; break; }
      }
    }
    const yoForms = !word.includes('ё') && word.includes('е')
      ? [...new Set((parses ??= this.analyze(word)).filter(parse => parse.word.includes('ё') && parse.word.replace(/ё/g, 'е') === word).map(parse => parse.word))].sort()
      : [];
    const following = fold(input.replace(/^[ ,.?!:;"«»]+|[ ,.?!:;"«»]+$/g, ''));
    const dateWord = Boolean(following) && (following === word ? (parses ??= this.analyze(word)) : this.analyze(following)).some(parse => this.dates.has(parse.normal));
    Object.freeze(yoForms);
    const result = Object.freeze({ lemma, yoForms, dateWord });
    this.cache.set(input, result);
    return result;
  }
}
