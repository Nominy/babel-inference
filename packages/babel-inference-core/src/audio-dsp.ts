const bits = new Uint32Array(1);
const floats = new Float32Array(bits.buffer);

/** IEEE float32 -> float16 bits, round half to even. */
export function float32ToFloat16(value: number): number {
  floats[0] = value;
  const source = bits[0], sign = (source >>> 16) & 0x8000;
  let exponent = ((source >>> 23) & 255) - 112;
  let mantissa = source & 0x7fffff;
  if (exponent <= 0) {
    if (exponent < -10) return sign;
    mantissa = (mantissa | 0x800000) >>> (1 - exponent);
    return sign | ((mantissa + 0xfff + ((mantissa >>> 13) & 1)) >>> 13);
  }
  if (exponent >= 31) return sign | (mantissa ? 0x7e00 : 0x7c00);
  mantissa += 0xfff + ((mantissa >>> 13) & 1);
  if (mantissa & 0x800000) { mantissa = 0; exponent += 1; }
  return sign | (exponent >= 31 ? 0x7c00 : (exponent << 10) | (mantissa >>> 13));
}
function gcd(a: number, b: number): number { while (b) { const next = a % b; a = b; b = next; } return a; }
function besselI0(value: number): number {
  const square = value * value / 4;
  let sum = 1, term = 1;
  for (let index = 1; index < 100; index += 1) {
    term *= square / (index * index); sum += term;
    if (term < sum * 1e-16) break;
  }
  return sum;
}
const filters = new Map<string, Float32Array>();
/** scipy.signal.resample_poly default Kaiser(beta=5), constant padding, zero-phase crop. */
export function resamplePoly(source: Float32Array, sourceRate: number, targetRate: number): Float32Array {
  if (!Number.isInteger(sourceRate) || sourceRate < 1 || !Number.isInteger(targetRate) || targetRate < 1) {
    throw new Error('PCM resampling requires positive integer sample rates.');
  }
  if (sourceRate === targetRate) return source;
  const divisor = gcd(sourceRate, targetRate), up = targetRate / divisor, down = sourceRate / divisor;
  const key = `${up}/${down}`, maximum = Math.max(up, down), half = 10 * maximum;
  let taps = filters.get(key);
  if (!taps) {
    const size = half * 2 + 1, coefficients = new Float64Array(size), denominator = besselI0(5);
    let sum = 0;
    for (let index = 0; index < size; index += 1) {
      const offset = index - half, argument = offset / maximum;
      const sinc = offset === 0 ? 1 : Math.sin(Math.PI * argument) / (Math.PI * argument);
      const window = besselI0(5 * Math.sqrt(Math.max(0, 1 - (offset / half) ** 2))) / denominator;
      coefficients[index] = sinc * window / maximum; sum += coefficients[index];
    }
    taps = new Float32Array(size);
    for (let index = 0; index < size; index += 1) taps[index] = Math.fround(Math.fround(coefficients[index] / sum) * up);
    filters.set(key, taps);
  }
  const prePad = down - half % down, remove = (half + prePad) / down;
  const output = new Float32Array(Math.ceil(source.length * up / down));
  for (let index = 0; index < output.length; index += 1) {
    const position = (index + remove) * down - prePad;
    const first = Math.max(0, Math.ceil((position - (taps.length - 1)) / up));
    const last = Math.min(source.length - 1, Math.floor(position / up));
    // upfirdn's float32 accumulator and increasing source order.
    let sum = 0;
    for (let sample = first; sample <= last; sample += 1) sum = Math.fround(sum + Math.fround(source[sample] * taps[position - sample * up]));
    output[index] = sum;
  }
  return output;
}
