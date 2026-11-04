export interface GreedyCase {
  readonly name: string;
  readonly bits: Uint32Array<ArrayBuffer>;
  readonly suppress: Uint8Array;
  readonly expected: number | null;
}

/** Raw words retain signaling/negative NaN payloads and subnormals on upload. */
export function lfm3GreedyEdgeCases(): GreedyCase[] {
  const cases: GreedyCase[] = [];
  const add = (name: string, words: readonly number[], expected: number | null, suppressed: number[] = []) => {
    const bits = Uint32Array.from(words), suppress = new Uint8Array(bits.length);
    for (const index of suppressed) suppress[index] = 1;
    cases.push({ name, bits, suppress, expected });
  };
  add('empty width', [], null);
  add('one finite token', [0xbf800000], 0);
  add('negative then positive zero tie', [0x80000000, 0], 0);
  add('positive then negative zero tie', [0, 0x80000000], 0);
  add('positive subnormal beats both zeros', [0x80000000, 0, 1], 2);
  add('negative zero beats negative subnormal', [0x80000001, 0x80000000], 1);
  add('positive subnormal ordering', [1, 0x007fffff, 2], 1);
  add('negative subnormal ordering', [0x807fffff, 0x80000002, 0x80000001], 2);
  add('normal and subnormal boundary', [0x007fffff, 0x00800000, 0x80800000, 0x807fffff], 1);
  add('infinities and finite extremes', [0xff800000, 0xff7fffff, 0x7f7fffff, 0x7f800000, 0x7f800000], 3);
  add('all negative infinity first unsuppressed', [0xff800000, 0xff800000, 0xff800000], 1, [0]);
  add('signaling NaN precedes larger quiet payload', [0x7f800000, 0x7f800001, 0x7fffffff, 0xffffffff], 1);
  add('negative NaN beats positive infinity', [0x7f800000, 0xff800001, 0x7fc00000], 1);
  add('suppressed first NaN is excluded', [0x7f800001, 0x7f800000, 0xffc00000], 2, [0]);
  add('suppressed NaNs never beat finite values', [0x7fffffff, 0xffffffff, 0xbf800000], 2, [0, 1]);
  add('suppressed infinity is excluded', [0x7f800000, 0x3f800000, 0x3f800000], 1, [0]);
  add('all suppressed', [0x7fc00000, 0x7f800000, 0xff800000, 0], null, [0, 1, 2, 3]);

  const wide = (name: string, width: number, entries: [number, number][], expected: number, suppressed: number[] = []) => {
    const bits = new Uint32Array(width).fill(0xff800000), suppress = new Uint8Array(width);
    for (const [index, word] of entries) bits[index] = word;
    for (const index of suppressed) suppress[index] = 1;
    cases.push({ name, bits, suppress, expected });
  };
  for (const width of [255, 256, 257, 1025]) {
    wide(`partial workgroup width ${width}`, width, [[width - 1, 0x3f800000]], width - 1);
  }
  wide('cross-workgroup first maximum', 1025, [[255, 0x40a00000], [256, 0x40a00000], [1024, 0x40a00000]], 255);
  wide('cross-workgroup signed zero tie', 1025, [[255, 0x80000000], [256, 0]], 255);
  wide('cross-workgroup suppression', 1025, [[0, 0x7fc00000], [256, 0x40a00000], [1024, 0x40a00000]], 256, [0]);
  wide('bounded workgroup strided tie', 128000, [[300, 0x40a00000], [65536, 0x40a00000], [127999, 0x40a00000]], 300);
  wide('bounded workgroup first NaN', 128000, [[300, 0xff800001], [65536, 0x7fc00000], [127999, 0x7fffffff]], 300);
  wide('bounded workgroup last selectable token', 128000, [[127999, 1]], 127999);
  wide('bounded workgroup boundary', 65537, [[65536, 0x7f800000]], 65536);
  return cases;
}

/** Deterministic raw-bit coverage; CPU lfm3GreedyToken supplies the oracle. */
export function lfm3GreedyRandomCases(): Omit<GreedyCase, 'expected'>[] {
  let seed = 0x316e5a7d;
  const next = () => {
    seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5;
    return seed >>> 0;
  };
  const cases: Omit<GreedyCase, 'expected'>[] = [];
  for (const width of [1, 257, 4097, 128000]) {
    for (const allowNaN of [false, true]) {
      const bits = new Uint32Array(width), suppress = new Uint8Array(width);
      for (let index = 0; index < width; index++) {
        const word = next();
        bits[index] = !allowNaN && (word & 0x7fffffff) > 0x7f800000 ? word & 0xff7fffff : word;
        suppress[index] = index > 0 && next() % 7 === 0 ? 1 : 0;
      }
      cases.push({ name: `raw-bit random width ${width} NaN ${allowNaN}`, bits, suppress });
    }
  }
  return cases;
}
