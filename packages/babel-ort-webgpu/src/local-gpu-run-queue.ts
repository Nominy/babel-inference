// ORT JSEP's currentSessionId and profiling observer are global, and GPU callers
// share admission with enhancement. First-run audits hold this through readback;
// proven runs retain only correctness admission, with profiling and extra drains off.
let inferenceTail: Promise<void> = Promise.resolve();

export function runExclusiveGpuInference<T>(action: () => Promise<T>): Promise<T> {
  const result = inferenceTail.then(action);
  inferenceTail = result.then(() => undefined, () => undefined);
  return result;
}
