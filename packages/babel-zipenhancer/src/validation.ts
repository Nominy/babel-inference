import type { ZipWebGpuPlan } from './zipenhancer-webgpu-plan';

function containsFloat16(value: unknown): boolean {
  if (!value || typeof value !== 'object') return false;
  if (Array.isArray(value)) return value.some(containsFloat16);
  const record = value as Record<string, unknown>;
  return record.dataType === 10 || record.outputType === 10 || record.to === 10 ||
    Object.values(record).some(containsFloat16);
}

/** Runtime admission keeps the original recursive primary-plan precision check. */
export function assertZipWebGpuRuntimePrecision(plan: ZipWebGpuPlan): void {
  if (plan.precision !== 'float32' || containsFloat16(plan.tensors) || containsFloat16(plan.nodes)) {
    throw new Error('The primary ZipEnhancer browser plan must use float32 tensors and casts exclusively.');
  }
}
