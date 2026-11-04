/** A task's full-lane e2e timing is not cached (or belongs to an older model) and no record was supplied to hydrate. */
export class LocalTimingUnavailableError extends Error {
  constructor(taskId: string) {
    super(`Full-lane e2e timing for task ${taskId} is unavailable or belongs to an older model. Capture the complete speaker lanes again.`);
    this.name = 'LocalTimingUnavailableError';
  }
}

/** Draft text needs the task's encoder state (kept from its timing run) or its Original audio to encode again. */
export class LocalDraftTextUnavailableError extends Error {
  constructor(taskId: string) {
    super(`Draft text for task ${taskId} needs the speaker audio again. Capture the complete speaker lanes again.`);
    this.name = 'LocalDraftTextUnavailableError';
  }
}
