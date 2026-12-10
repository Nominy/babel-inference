import { spawn, spawnSync } from 'node:child_process';
import { createHash, randomUUID } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, writeFileSync, renameSync, appendFileSync, readdirSync, unlinkSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { missingLfm3Inputs, missingZipInputs } from './autoresearch-inputs.mjs';

const self = fileURLToPath(import.meta.url);
const root = path.resolve(path.dirname(self), '../../..');
const { values: args } = parseArgs({ options: {
  out: { type: 'string' }, worker: { type: 'boolean' }, resume: { type: 'boolean' },
  stop: { type: 'boolean' }, 'stop-after': { type: 'string' },
} });
if (args['stop-after'] && !['lfm3', 'zipenhancer'].includes(args['stop-after'])) throw new Error('Invalid --stop-after model');
if ((args.resume || args.stop || args.worker) && !args.out) throw new Error('--out required for resume/stop/worker');
if (!args.stop) {
  const missing = [...missingLfm3Inputs(), ...missingZipInputs()];
  if (missing.length) {
    console.error(`Skipping inference benchmark: missing local inputs: ${missing.join(', ')}`);
    process.exit(0);
  }
}
const out = path.resolve(args.out ?? path.join(root, '.runs', `autoresearch-${new Date().toISOString().replace(/\D/g, '').slice(0, 14)}-${randomUUID().slice(0, 6)}`));
mkdirSync(out, { recursive: true });
const file = name => path.join(out, name);
const json = name => JSON.parse(readFileSync(file(name), 'utf8'));
function atomic(name, value) {
  const target = file(name), temp = `${target}.${process.pid}.tmp`;
  writeFileSync(temp, JSON.stringify(value, null, 2) + '\n');
  for (let n = 0; ; n++) {
    try { renameSync(temp, target); return; }
    catch (error) {
      if (!['EPERM', 'EACCES', 'EBUSY'].includes(error.code) || n === 20) throw error;
      Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 50);
    }
  }
}
const models = ['lfm3', 'zipenhancer'];
const stop = () => {
  writeFileSync(file('STOP'), 'Graceful stop requested\n');
  for (const model of models) {
    mkdirSync(file(model), { recursive: true });
    writeFileSync(file(`${model}/STOP`), 'Graceful stop requested\n');
  }
};
if (args.stop) {
  stop(); console.log(`Stop requested: ${out}. Active inference drains to its adapter deadline; completed receipts persist.`);
} else if (!args.worker) {
  if (existsSync(file('launch.json'))) {
    const prior = json('launch.json');
    if (spawnSync('psmux', ['has-session', '-t', prior.session], { stdio: 'ignore' }).status === 0) throw new Error(`Run is active; attach: psmux attach -t ${prior.session}`);
    if (!args.resume) throw new Error('Existing run directory requires --resume; use a fresh directory for new measurements');
  }
  if (args.resume) for (const name of ['STOP', ...models.map(model => `${model}/STOP`)]) if (existsSync(file(name))) unlinkSync(file(name));
  const session = `babel-ar-${randomUUID().slice(0, 12)}`, generation = randomUUID();
  const command = [process.execPath, self, '--worker', '--out', out, ...(args['stop-after'] ? ['--stop-after', args['stop-after']] : [])];
  // A cmd script avoids nested shell quoting; no shell is retained after Node exits.
  if (command.some(value => /[\r\n"%]/.test(value))) throw new Error('Unsupported command path characters');
  writeFileSync(file('runner.cmd'), `@echo off\r\nset "PSMUX_SESSION_NAME=${session}"\r\nset "AUTORESEARCH_GENERATION=${generation}"\r\n${command.map(value => `"${value}"`).join(' ')}\r\nexit /b %errorlevel%\r\n`);
  atomic('launch.json', { session, generation, out, command, createdAt: new Date().toISOString() });
  console.log(`Session: ${session}\nAttach: psmux attach -t ${session}\nRun directory: ${out}\nStatus: ${file('status.json')}\nEvents: ${file('events.jsonl')}\nLogs: ${file('process.log')} (and per-model subdirectories)\nStop: node "${self}" --out "${out}" --stop\nResume: bash autoresearch.sh --out "${out}" --resume\nForce kill (may lose in-flight work/browser teardown): psmux kill-session -t ${session}`);
  const launched = spawnSync('psmux', ['new-session', '-d', '-s', session, '--', 'cmd.exe', '/d', '/c', file('runner.cmd')], { encoding: 'utf8' });
  if (launched.status !== 0) throw new Error(`psmux launch failed: ${launched.stderr || launched.stdout}`);
  let last = '', missing = 0;
  const terminal = await new Promise((resolve, reject) => {
    const timer = setInterval(() => {
      try {
        if (existsSync(file('status.json'))) {
          const state = json('status.json');
          if (state.generation === generation) {
            const line = JSON.stringify({ status: state.status, model: state.model, completed: state.completed, elapsedSeconds: state.elapsedSeconds, inner: state.inner });
            if (line !== last) { console.log(line); last = line; }
            if (['completed', 'failed', 'stopped'].includes(state.status)) { clearInterval(timer); resolve(state); return; }
          }
        }
        // A vanished session without a terminal receipt is a crash, not a successful run.
        if (spawnSync('psmux', ['has-session', '-t', session], { stdio: 'ignore' }).status !== 0) {
          if (++missing > 2) { clearInterval(timer); reject(new Error(`Session exited without current terminal status; inspect ${out}`)); }
        } else missing = 0;
      } catch (error) { clearInterval(timer); reject(error); }
    }, 2000);
  });
  // The workload has published its final receipt; clean up remain-on-exit configurations too.
  if (spawnSync('psmux', ['has-session', '-t', session], { stdio: 'ignore' }).status === 0) spawnSync('psmux', ['kill-session', '-t', session], { stdio: 'ignore' });
  if (terminal.status === 'completed') process.stdout.write(readFileSync(file('metrics.txt'), 'utf8'));
  process.exitCode = terminal.exitCode;
} else {
  if (!process.env.PSMUX_SESSION_NAME || !process.env.AUTORESEARCH_GENERATION) throw new Error('Worker requires the detached psmux launcher');
  const started = Date.now();
  let state = { status: 'initializing', generation: process.env.AUTORESEARCH_GENERATION, session: process.env.PSMUX_SESSION_NAME, completed: 0, total: 2, model: null, cost: 0, etaSeconds: null };
  function event(type, detail = {}) {
    const at = new Date().toISOString();
    const entry = { at, type, ...detail };
    appendFileSync(file('events.jsonl'), JSON.stringify(entry) + '\n');
    state = { ...state, heartbeat: at, elapsedSeconds: (Date.now() - started) / 1000 };
    if (type !== 'heartbeat') state.lastActivityAt = at;
    atomic('status.json', state);
    const line = `${at} ${JSON.stringify({ ...entry, status: state.status, model: state.model, inner: state.inner })}\n`;
    appendFileSync(file('process.log'), line); process.stdout.write(line);
  }
  const heartbeat = setInterval(() => {
    if (state.model) {
      try { state.inner = JSON.parse(readFileSync(file(`${state.model}/status.json`), 'utf8')); } catch { state.inner = { status: 'initializing', progress: 'Adapter has not published status yet' }; }
    }
    if (existsSync(file('STOP'))) { stop(); state.status = 'stopping'; }
    event('heartbeat');
  }, 5000);
  const admit = () => { if (existsSync(file('STOP'))) throw Object.assign(new Error('Graceful stop before next model'), { code: 75 }); };
  try {
    event('start'); admit();
    // Bind checkpoints to all executable workspace source, not mtimes or stale build artifacts.
    const hash = createHash('sha256');
    function hashSource(dir) {
      for (const entry of readdirSync(dir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
        if (['node_modules', '.git', 'assets', 'fixtures'].includes(entry.name)) continue;
        const target = path.join(dir, entry.name);
        if (entry.isDirectory()) hashSource(target);
        else if (/\.(?:[cm]?[jt]s|json|wasm)$/.test(entry.name)) hash.update(path.relative(root, target)).update(readFileSync(target));
      }
    }
    hashSource(path.dirname(self)); hashSource(path.join(root, 'shared/babel-inference/packages'));
    hash.update(readFileSync(path.join(root, 'autoresearch.sh')));
    hash.update(readFileSync(path.join(root, 'shared/babel-inference/package-lock.json')));
    const identity = hash.digest('hex');
    if (existsSync(file('identity.json')) && json('identity.json').sha256 !== identity) throw new Error('Source changed: use a fresh run directory, not incompatible checkpoints');
    atomic('identity.json', { sha256: identity });
    const gpu = spawnSync('nvidia-smi', ['--query-gpu=name,driver_version,memory.used,utilization.gpu', '--format=csv,noheader'], { encoding: 'utf8', timeout: 10000 });
    event('hardware', { gpu: gpu.stdout?.trim(), error: gpu.error?.message, contention: 'Other GPU applications are not stopped by this harness' });
    const results = {};
    for (const model of models) {
      admit(); state.status = 'running'; state.model = model; state.inner = null; event('model-start');
      mkdirSync(file(model), { recursive: true });
      const code = await new Promise((resolve, reject) => {
        const child = spawn(process.execPath, [path.join(path.dirname(self), `autoresearch-${model}.mjs`), '--out', file(model)], { stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
        for (const stream of [child.stdout, child.stderr]) stream.on('data', chunk => { appendFileSync(file('process.log'), chunk); process.stdout.write(chunk); });
        child.on('error', reject); child.on('close', code => resolve(code ?? 1));
      });
      if (code !== 0) throw Object.assign(new Error(`${model} exited ${code}`), { code });
      const result = json(`${model}/result.json`);
      if (!Number.isFinite(result.latencyMs) || result.latencyMs <= 0 || !result.correctness) throw new Error(`Invalid ${model} result`);
      results[model] = result; state.completed++; event('model-complete', { latencyMs: result.latencyMs });
      if (args['stop-after'] === model) stop();
    }
    admit();
    const metrics = { inference_ms: results.lfm3.latencyMs + results.zipenhancer.latencyMs, lfm3_ms: results.lfm3.latencyMs, zipenhancer_ms: results.zipenhancer.latencyMs };
    for (const [model, result] of Object.entries(results)) for (const [name, value] of Object.entries(result.metrics ?? {})) {
      if (!/^[a-zA-Z][a-zA-Z0-9_]*$/.test(name) || !Number.isFinite(value)) throw new Error(`Invalid secondary metric ${model}/${name}`);
      metrics[`${model}_${name}`] = value;
    }
    atomic('result.json', { identity, metrics, results, cost: 0 });
    writeFileSync(file('metrics.txt'), Object.entries(metrics).map(([name, value]) => `METRIC ${name}=${value}`).join('\n') + '\n');
    state.status = 'completed'; state.exitCode = 0;
  } catch (error) {
    state.status = error.code === 75 ? 'stopped' : 'failed'; state.exitCode = error.code === 75 ? 75 : 1;
    event('error', { message: error.message, stack: error.stack });
  } finally {
    clearInterval(heartbeat); state.inner = null; event('terminal');
    process.exitCode = state.exitCode;
  }
}
