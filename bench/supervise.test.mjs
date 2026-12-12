import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, writeFileSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
const supervisor = fileURLToPath(new URL('./supervise.mjs', import.meta.url));
function run(t, source, receipt) {
  const out = mkdtempSync(path.join(tmpdir(), 'babel-supervisor-'));
  t.after(() => rmSync(out, { recursive: true, force: true }));
  if (receipt) writeFileSync(path.join(out, 'status.json'), JSON.stringify(receipt));
  const script = path.join(out, 'work.mjs'); writeFileSync(script, source);
  const result = spawnSync(process.execPath, [supervisor, out, script], { timeout: 5000, encoding: 'utf8' });
  assert.equal(result.error, undefined);
  return { result, status: JSON.parse(readFileSync(path.join(out, 'status.json'), 'utf8')) };
}
test('fresh updatedAt terminal receipts are not relabeled as failed after process exit', t => {
  const { result, status } = run(t, "import fs from 'node:fs'; import path from 'node:path'; fs.writeFileSync(path.join(import.meta.dirname,'status.json'), JSON.stringify({state:'completed',updatedAt:new Date().toISOString(),completed:7,total:7}));");
  assert.equal(result.status, 0);
  assert.equal(status.status ?? status.state, 'completed');
  assert.equal(status.completed, 7);
  assert.equal(status.reason, undefined);
});
test('a stopped browser run with a fresh heartbeat and exit 3 retains its checkpoint status', t => {
  const {result,status}=run(t,"import fs from 'node:fs'; import path from 'node:path'; fs.writeFileSync(path.join(import.meta.dirname,'status.json'),JSON.stringify({state:'stopped',heartbeatAt:new Date().toISOString(),layers:{done:12}}));process.exitCode=3;");
  assert.equal(result.status,3);
  assert.equal(status.status??status.state,'stopped');
  assert.equal(status.layers.done,12);
});
test('an old successful receipt cannot certify a new process that writes no terminal result', t => {
  const { status } = run(t, '', { state: 'completed', updatedAt: '2000-01-01T00:00:00.000Z', completed: 7, total: 7 });
  assert.equal(status.status, 'failed');
  assert.match(status.reason, /without a current terminal receipt/);
});
