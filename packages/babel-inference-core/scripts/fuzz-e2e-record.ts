// Long seeded fuzz of the e2e decode record pipeline (test/e2e-record-fuzz.ts); the test suite runs seeds 1-250.
// Usage: node --import tsx scripts/fuzz-e2e-record.ts --seed <first> --cases <count> --out <run dir>
// <run dir>/status.json  live state (atomic): completed/total, next seed, rows, failures by category, rate, ETA
// <run dir>/events.jsonl one line per failure (seed, stage, message, text) plus started/stopped/completed events
// Stop: create <run dir>/STOP (or Ctrl+C); the current case finishes, status says "stopped". Rerunning the same
// command resumes at the next unfinished seed; a run dir started with other --seed/--cases is refused.
import { appendFileSync, existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { failureCategory, runRecordCase } from '../test/e2e-record-fuzz';

const options = new Map<string, string>();
for (let index = 2; index + 1 < process.argv.length; index += 2) options.set(process.argv[index]!.replace(/^--/, ''), process.argv[index + 1]!);
const first = Number(options.get('seed') ?? 1), cases = Number(options.get('cases') ?? 10_000), out = options.get('out');
if (!out || !Number.isSafeInteger(first) || !Number.isSafeInteger(cases) || cases < 1) {
  throw new Error('Usage: node --import tsx scripts/fuzz-e2e-record.ts --seed <first> --cases <count> --out <run dir>');
}
mkdirSync(out, { recursive: true });
const statusPath = join(out, 'status.json'), eventsPath = join(out, 'events.jsonl'), stopPath = join(out, 'STOP');
rmSync(stopPath, { force: true });

interface Status {
  state: 'running' | 'stopped' | 'completed' | 'failed'; firstSeed: number; cases: number; nextSeed: number; completed: number;
  rows: number; llmPieces: number; failedCases: number; categories: Record<string, number>; elapsedSeconds: number;
  casesPerSecond: number; etaSeconds: number | null; updatedAt: string; error?: string;
}
let status: Status = { state: 'running', firstSeed: first, cases, nextSeed: first, completed: 0, rows: 0, llmPieces: 0, failedCases: 0,
  categories: {}, elapsedSeconds: 0, casesPerSecond: 0, etaSeconds: null, updatedAt: new Date().toISOString() };
if (existsSync(statusPath)) {
  const saved = JSON.parse(readFileSync(statusPath, 'utf8')) as Status;
  if (saved.firstSeed !== first || saved.cases !== cases) throw new Error(`${statusPath} belongs to --seed ${saved.firstSeed} --cases ${saved.cases}.`);
  status = { ...saved, state: 'running' };
}
const event = (value: Record<string, unknown>) => appendFileSync(eventsPath, `${JSON.stringify({ at: new Date().toISOString(), ...value })}\n`);
const save = () => {
  status.updatedAt = new Date().toISOString();
  writeFileSync(`${statusPath}.tmp`, JSON.stringify(status, null, 2));
  renameSync(`${statusPath}.tmp`, statusPath);
};
let stopping = false;
process.on('SIGINT', () => { stopping = true; });
event({ event: 'started', nextSeed: status.nextSeed, completed: status.completed, cases });

const startedAt = performance.now(), resumedElapsed = status.elapsedSeconds, resumedCompleted = status.completed;
let lastPrint = 0;
try {
  while (status.nextSeed < first + cases && !stopping && !existsSync(stopPath)) {
    const seed = status.nextSeed, result = await runRecordCase(seed);
    for (const failure of result.failures) {
      const category = failureCategory(failure);
      status.categories[category] = (status.categories[category] ?? 0) + 1;
      event({ event: 'failure', seed, ...failure });
    }
    status.failedCases += Number(result.failures.length > 0);
    status.rows += result.rows;
    status.llmPieces += result.llmPieces;
    status.completed++;
    status.nextSeed++;
    const seconds = (performance.now() - startedAt) / 1000;
    status.elapsedSeconds = resumedElapsed + seconds;
    status.casesPerSecond = (status.completed - resumedCompleted) / Math.max(seconds, 1e-3);
    status.etaSeconds = Math.round((first + cases - status.nextSeed) / Math.max(status.casesPerSecond, 1e-9));
    if (performance.now() - lastPrint > 2000 || status.nextSeed === first + cases) {
      lastPrint = performance.now();
      save();
      console.log(`${new Date().toISOString()} cases ${status.completed}/${cases} (next seed ${status.nextSeed}) rows ${status.rows} ` +
        `LLM pieces ${status.llmPieces} failed cases ${status.failedCases} ${status.casesPerSecond.toFixed(1)}/s ETA ${status.etaSeconds}s`);
    }
  }
  status.state = status.nextSeed === first + cases ? 'completed' : 'stopped';
} catch (error) {
  status.state = 'failed';
  status.error = error instanceof Error ? error.stack ?? error.message : String(error);
  process.exitCode = 2;
}
save();
event({ event: status.state, completed: status.completed, failedCases: status.failedCases, categories: status.categories });
console.log(JSON.stringify({ state: status.state, completed: status.completed, rows: status.rows, llmPieces: status.llmPieces,
  failedCases: status.failedCases, categories: status.categories }, null, 2));
if (status.failedCases && !process.exitCode) process.exitCode = 1;
