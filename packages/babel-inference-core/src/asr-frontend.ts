import { float32ToFloat16 } from './audio-dsp';

export const ASR_N_FFT = 320;
export const ASR_MEL_BINS = 64;
const N_FFT = ASR_N_FFT, MEL_BINS = ASR_MEL_BINS;
const HOP_LENGTH = 160, SPECTRUM_BINS = N_FFT / 2 + 1;

export interface AsrFrontendFeatures { data: Uint16Array; frames: number }
export interface AsrFrontendProgress { completed: number; total: number; elapsedMs: number }
export interface AsrFrontendCoefficients { hann: Float32Array; filterbank: Float32Array }

/** Validate coefficient geometry and finite values before feature extraction. */
export function parseAsrFrontend(value: Record<string, unknown>): AsrFrontendCoefficients {
  const bank = value.filterbank as { shape?: number[]; values?: number[] } | undefined;
  const hann = value.hann;
  if (value.schema !== 'babel-gigaam-frontend-v1' ||
      value.sampleRate !== 16000 || value.nFft !== 320 || value.winLength !== 320 || value.hopLength !== 160 ||
      value.center !== false || value.power !== 2 || JSON.stringify(value.logClamp) !== '[1e-9,1000000000]' ||
      JSON.stringify(bank?.shape) !== '[161,64]' || !Array.isArray(hann) || hann.length !== 320 ||
      !Array.isArray(bank?.values) || bank.values.length !== 161 * 64 ||
      [...hann, ...bank.values].some(x => typeof x !== 'number' || !Number.isFinite(x) || x < 0)) {
    throw new Error('Unsupported release ASR frontend coefficients or geometry.');
  }
  return { hann: Float32Array.from(hann), filterbank: Float32Array.from(bank.values) };
}
type Fft320Plan = {
  reversed: Uint8Array;
  cos64: Float64Array;
  sin64: Float64Array;
  cos320: Float64Array;
  sin320: Float64Array;
};
type MelPlan = {
  hann: Float64Array;
  weights: Float64Array;
  firstBin: Uint16Array;
  lastBin: Uint16Array;
  fft: Fft320Plan;
};
const melPlans = new WeakMap<AsrFrontendCoefficients, MelPlan>();

/** Shared 5 × 64 frontend; Float64 arithmetic and FP16 writer order are intentional. */
function fft320(input: Float32Array, inputOffset: number, window: Float64Array, plan: Fft320Plan,
  real: Float64Array, imaginary: Float64Array, outputReal: Float64Array, outputImaginary: Float64Array): void {
  for (let residue = 0; residue < 5; residue++) {
    const base = residue * 64;
    for (let index = 0; index < 64; index++) {
      const sample = 5 * index + residue, target = base + plan.reversed[index];
      real[target] = Math.fround(input[inputOffset + sample] * window[sample]);
      imaginary[target] = 0;
    }
    for (let width = 2; width <= 64; width *= 2) {
      const half = width >>> 1, stride = 64 / width;
      for (let offset = 0; offset < 64; offset += width) for (let element = 0; element < half; element++) {
        const root = element * stride, cr = plan.cos64[root], ci = -plan.sin64[root];
        const right = base + offset + element + half, left = base + offset + element;
        const tr = real[right] * cr - imaginary[right] * ci, ti = real[right] * ci + imaginary[right] * cr;
        const lr = real[left], li = imaginary[left];
        real[left] = lr + tr; imaginary[left] = li + ti;
        real[right] = lr - tr; imaginary[right] = li - ti;
      }
    }
  }
  for (let bin = 0; bin < SPECTRUM_BINS; bin++) {
    let re = 0, im = 0;
    const frequency = bin & 63;
    for (let residue = 0; residue < 5; residue++) {
      const root = residue * bin % N_FFT, cr = plan.cos320[root], ci = -plan.sin320[root];
      const a = real[residue * 64 + frequency], b = imaginary[residue * 64 + frequency];
      re += a * cr - b * ci; im += a * ci + b * cr;
    }
    outputReal[bin] = Math.fround(re); outputImaginary[bin] = Math.fround(im);
  }
}

function getMelPlan(coefficients: AsrFrontendCoefficients): MelPlan {
  const cached = melPlans.get(coefficients);
  if (cached) return cached;
  if (coefficients.hann.length !== N_FFT || coefficients.filterbank.length !== MEL_BINS * SPECTRUM_BINS) {
    throw new Error('ASR coefficient dimensions do not match the frontend.');
  }
  const hann = Float64Array.from(coefficients.hann), weights = new Float64Array(MEL_BINS * SPECTRUM_BINS);
  for (let bin = 0; bin < SPECTRUM_BINS; bin++) for (let mel = 0; mel < MEL_BINS; mel++) {
    weights[mel * SPECTRUM_BINS + bin] = coefficients.filterbank[bin * MEL_BINS + mel];
  }
  const firstBin = new Uint16Array(MEL_BINS), lastBin = new Uint16Array(MEL_BINS);
  for (let mel = 0; mel < MEL_BINS; mel += 1) {
    let first = SPECTRUM_BINS, last = 0;
    for (let bin = 0; bin < SPECTRUM_BINS; bin += 1) {
      if (weights[mel * SPECTRUM_BINS + bin] > 0) {
        first = Math.min(first, bin); last = bin + 1;
      }
    }
    firstBin[mel] = first; lastBin[mel] = last;
  }
  const reversed = new Uint8Array(64), cos64 = new Float64Array(32), sin64 = new Float64Array(32);
  const cos320 = new Float64Array(N_FFT), sin320 = new Float64Array(N_FFT);
  for (let index = 0; index < 64; index++) {
    let value = 0;
    for (let bit = 0; bit < 6; bit++) if (index & (1 << bit)) value |= 1 << (5 - bit);
    reversed[index] = value;
  }
  for (let index = 0; index < 32; index++) {
    cos64[index] = Math.cos(2 * Math.PI * index / 64); sin64[index] = Math.sin(2 * Math.PI * index / 64);
  }
  for (let index = 0; index < N_FFT; index++) {
    cos320[index] = Math.cos(2 * Math.PI * index / N_FFT); sin320[index] = Math.sin(2 * Math.PI * index / N_FFT);
  }
  const plan = { hann, weights, firstBin, lastBin, fft: { reversed, cos64, sin64, cos320, sin320 } };
  melPlans.set(coefficients, plan);
  return plan;
}

export function featureFrameCount(sampleCount: number): number {
  return sampleCount < N_FFT ? 0 : Math.floor((sampleCount - N_FFT) / HOP_LENGTH) + 1;
}

/** A worker advances this job in bounded slices so cancellation messages can be received. */
function createLogMelTask(samples: Float32Array, data: Float32Array | Uint16Array, coefficients: AsrFrontendCoefficients) {
  const frames = featureFrameCount(samples.length);
  if (frames === 0) throw new Error(`Decoded audio has ${samples.length} samples; GigaAM needs at least ${N_FFT} samples (20 ms).`);
  const plan = getMelPlan(coefficients);
  const workReal = new Float64Array(N_FFT), workImaginary = new Float64Array(N_FFT);
  const outputReal = new Float64Array(SPECTRUM_BINS), outputImaginary = new Float64Array(SPECTRUM_BINS);
  const power = new Float32Array(SPECTRUM_BINS);
  let completed = 0;
  return {
    frames,
    get completed() { return completed; },
    advance(maxFrames: number): void {
      const end = Math.min(frames, completed + maxFrames);
      for (let frame = completed; frame < end; frame += 1) {
        fft320(samples, frame * HOP_LENGTH, plan.hann, plan.fft, workReal, workImaginary, outputReal, outputImaginary);
        for (let bin = 0; bin < SPECTRUM_BINS; bin++) power[bin] = Math.fround(outputReal[bin] ** 2) + Math.fround(outputImaginary[bin] ** 2);
        for (let mel = 0; mel < MEL_BINS; mel++) {
          let melPower = 0;
          const weightOffset = mel * SPECTRUM_BINS;
          for (let bin = plan.firstBin[mel]; bin < plan.lastBin[mel]; bin++) {
            melPower = Math.fround(melPower + Math.fround(power[bin] * plan.weights[weightOffset + bin]));
          }
          const value = Math.fround(Math.log(Math.max(1e-9, Math.min(1e9, melPower))));
          data[mel * frames + frame] = data instanceof Uint16Array ? float32ToFloat16(value) : value;
        }
      }
      completed = end;
    }
  };
}

export function createLogMelFloat16Task(samples: Float32Array, coefficients: AsrFrontendCoefficients) {
  const data = new Uint16Array(MEL_BINS * featureFrameCount(samples.length));
  const task = createLogMelTask(samples, data, coefficients);
  return { data, frames: task.frames, get completed() { return task.completed; }, advance: task.advance };
}

export function extractLogMelFloat16(samples: Float32Array, coefficients: AsrFrontendCoefficients): AsrFrontendFeatures {
  const task = createLogMelFloat16Task(samples, coefficients);
  task.advance(task.frames);
  return { data: task.data, frames: task.frames };
}

export function extractLogMelFeatures(samples: Float32Array, coefficients: AsrFrontendCoefficients): { data: Float32Array; frames: number; melBins: number } {
  const data = new Float32Array(MEL_BINS * featureFrameCount(samples.length));
  const task = createLogMelTask(samples, data, coefficients);
  task.advance(task.frames);
  return { data, frames: task.frames, melBins: MEL_BINS };
}
