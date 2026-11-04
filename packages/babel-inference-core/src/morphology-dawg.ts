// Darts-clone binary format used by the frozen dawg2-python dictionaries.
// Traversal and substitution ordering mirror dawg_python (MIT), not a word map.
const utf8 = new TextEncoder();
const offset = (unit: number): number => ((unit >>> 10) << ((unit & 0x200) >>> 6)) >>> 0;

export class MorphologyDawg {
  private readonly units: Uint32Array;
  private readonly guide: Uint8Array;

  constructor(bytes: Uint8Array) {
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const count = view.getUint32(0, true);
    const end = 4 + count * 4;
    if (!count || end > bytes.length) throw new Error('Invalid morphology DAWG');
    // Dictionary sections start at byte 4 and are aligned in staged resources.
    this.units = new Uint32Array(bytes.buffer, bytes.byteOffset + 4, count);
    if (end + 4 <= bytes.length) {
      const size = view.getUint32(end, true);
      if (end + 4 + size * 2 !== bytes.length) throw new Error('Invalid morphology DAWG guide');
      this.guide = bytes.subarray(end + 4);
    } else this.guide = new Uint8Array();
  }

  private follow(index: number, label: number): number {
    const next = (index ^ offset(this.units[index]!) ^ label) >>> 0;
    const unit = this.units[next];
    return unit !== undefined && ((unit & 0x800000ff) >>> 0) === label ? next : -1;
  }

  private followText(index: number, text: string): number {
    for (const byte of utf8.encode(text)) {
      index = this.follow(index, byte);
      if (index < 0) break;
    }
    return index;
  }

  integer(key: string): number {
    const index = this.followText(0, key);
    if (index < 0 || !(this.units[index]! & 0x100)) return 0;
    return this.units[(index ^ offset(this.units[index]!)) >>> 0]! & 0x7fffffff;
  }

  private payloads(index: number, prediction: boolean): number[][] {
    const result: number[][] = [];
    const path: number[] = [];
    const visit = (node: number): void => {
      if (this.units[node]! & 0x100) {
        const binary = atob(String.fromCharCode(...path));
        if (binary.length !== (prediction ? 8 : 4)) throw new Error('Invalid morphology record');
        const u16 = (at: number): number => binary.charCodeAt(at) * 256 + binary.charCodeAt(at + 1);
        result.push(prediction
          ? [u16(0) * 65536 + u16(2), u16(4), u16(6)]
          : [u16(0), u16(2)]);
      }
      let label = this.guide[node * 2] ?? 0;
      while (label) {
        const child = this.follow(node, label);
        if (child < 0) throw new Error('Broken morphology DAWG guide');
        path.push(label);
        visit(child);
        path.pop();
        label = this.guide[child * 2 + 1] ?? 0;
      }
    };
    visit(index);
    return result;
  }

  similarItems(word: string, prediction = false): Array<[string, number[][]]> {
    const chars = Array.from(word);
    const search = (prefix: string, start: number, node: number): Array<[string, number[][]]> => {
      const result: Array<[string, number[][]]> = [];
      for (let pos = start; pos < chars.length; pos += 1) {
        if (chars[pos] === 'е') {
          const alternate = this.followText(node, 'ё');
          if (alternate > 0) result.push(...search(prefix + chars.slice(start, pos).join('') + 'ё', pos + 1, alternate));
        }
        node = this.followText(node, chars[pos]!);
        if (node <= 0) return result;
      }
      node = this.follow(node, 1);
      if (node > 0) result.unshift([prefix + chars.slice(start).join(''), this.payloads(node, prediction)]);
      return result;
    };
    return search('', 0, 0);
  }
}
