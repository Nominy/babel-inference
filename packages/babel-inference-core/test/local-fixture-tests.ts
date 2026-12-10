import { existsSync } from 'node:fs';
import { basename } from 'node:path';
import test from 'node:test';

export function localFixtureTests<T>(files: readonly string[], load: () => T) {
  const missing = files.filter(path => !existsSync(path));
  const skip = missing.length ? `Missing local-only fixture(s): ${missing.map(path => basename(path)).join(', ')}` : false;
  let fixture: T | undefined;
  return (name: string, run: (fixture: T) => void | Promise<void>) => test(name, { skip }, () => run(fixture ??= load()));
}
