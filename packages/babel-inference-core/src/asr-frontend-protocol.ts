import type { AsrFrontendCoefficients, AsrFrontendFeatures, AsrFrontendProgress } from './asr-frontend';

/** Only the private, chunk-sized PCM copy is transferred; source/cache buffers stay owned by the host. */
export type AsrFrontendRequest =
  | { type: 'configure'; coefficients: AsrFrontendCoefficients }
  | { type: 'extract'; id: number; samples: Float32Array }
  | { type: 'cancel'; id: number };
export type AsrFrontendResponse =
  | ({ type: 'progress'; id: number } & AsrFrontendProgress)
  | ({ type: 'result'; id: number } & AsrFrontendFeatures)
  | { type: 'error'; id: number; message: string }
  | { type: 'cancelled'; id: number };
