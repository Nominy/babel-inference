import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createServer } from 'node:http';
import { createReadStream, existsSync, appendFileSync, writeFileSync, renameSync, readFileSync } from 'node:fs';
import { mkdir, readFile, writeFile, stat, rename } from 'node:fs/promises';
import { pipeline } from 'node:stream/promises';
import { createHash, randomUUID } from 'node:crypto';
import { build } from 'esbuild';
import { chromium } from 'playwright';
import { createOrtJsepBuildOptions } from '@nominy/babel-ort-webgpu/build';
import { createProfileArtifactStore } from './zip-profile-artifacts.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));
const audio = [], references = [];
let plan, out, executable, engineSource, pipelineSource, capture = false, recordBaseline = false, runs = 3;
for (let i = 2; i < process.argv.length; i++) {
  const arg = process.argv[i];
  if (arg === '--capture') { capture = true; continue; }
  if (arg === '--record-baseline') { recordBaseline = true; continue; }
  const value = process.argv[++i];
  if (!value) throw new Error(`Missing value for ${arg}`);
  if (arg === '--plan') plan = path.resolve(value);
  else if (arg === '--out') out = path.resolve(value);
  else if (arg === '--audio') audio.push(path.resolve(value));
  else if (arg === '--reference') references.push(path.resolve(value));
  else if (arg === '--executable') executable = path.resolve(value);
  else if (arg === '--engine-source') engineSource = path.resolve(value);
  else if (arg === '--pipeline-source') pipelineSource = path.resolve(value);
  else if (arg === '--runs') { runs = Number(value); if (!Number.isSafeInteger(runs) || runs < 1) throw new Error('Invalid run count'); }
  else throw new Error(`Unknown option ${arg}`);
}
if (!out || !plan || !process.env.PSMUX_SESSION_NAME) throw new Error('Supply --out RUN_DIRECTORY --plan PATH inside a named detached psmux session');
if (!audio.length || (recordBaseline ? references.length !== 0 : references.length !== audio.length)) {
  throw new Error('Supply --audio lanes and matching --reference outputs, or --record-baseline without references to create a measured baseline');
}
await mkdir(out, { recursive: true });
const started = Date.now(), stopFile = path.join(out, 'STOP');
const sleepWord = new Int32Array(new SharedArrayBuffer(4));
const digest = bytes => createHash('sha256').update(bytes).digest('hex');
const hashFile = async file => { const hash = createHash('sha256'); for await (const chunk of createReadStream(file)) hash.update(chunk); return hash.digest('hex'); };
function atomic(name, value) {
  const file = path.join(out, name), temporary = file + '.tmp';
  writeFileSync(temporary, JSON.stringify(value, null, 2) + '\n');
  for (let attempt = 0; ; attempt++) {
    try { renameSync(temporary, file); return; } catch (error) {
      if (!['EPERM', 'EACCES', 'EBUSY'].includes(error.code) || attempt === 20) throw error;
      Atomics.wait(sleepWord, 0, 0, 50);
    }
  }
}
let state = { status: 'initializing', phase: 'inputs', session: process.env.PSMUX_SESSION_NAME,
  startedAt: new Date(started).toISOString(), completed: 0, total: runs, checksCompleted: 0, totalChecks: 2, current: null, cost: 0 };
function event(type, detail = {}) {
  const at = new Date().toISOString(), entry = { at, type, elapsedSeconds: (Date.now() - started) / 1000, ...detail };
  appendFileSync(path.join(out, 'events.jsonl'), JSON.stringify(entry) + '\n');
  if (type !== 'heartbeat') { console.log(JSON.stringify(entry)); appendFileSync(path.join(out, 'run.log'), JSON.stringify(entry) + '\n'); state.lastActivityAt = at; }
  state.heartbeat = at; state.elapsedSeconds = entry.elapsedSeconds; state.stopping = existsSync(stopFile);
  if (state.stopping && !['completed', 'failed', 'stopped'].includes(state.status)) state.status = 'stopping';
  atomic('status.json', state);
}
function admit() { if (existsSync(stopFile)) throw Object.assign(new Error('Stopped before new benchmark work'), { stopped: true }); }
const heartbeat = setInterval(() => event('heartbeat', { phase: state.phase, current: state.current }), 5000);
let server, browser, page, watchdog, exitCode = 1;
const deadline = () => { clearTimeout(watchdog); watchdog = setTimeout(() => { event('deadline', { phase: state.phase }); void page?.close(); }, 300_000); };
try {
  admit(); state.status = 'running'; event('start');
  const parsedPlan = JSON.parse(await readFile(plan, 'utf8'));
  if (parsedPlan.weights.file !== 'zipenhancer-webgpu.weights.bin') throw new Error('Unexpected weights filename');
  const weights = path.join(path.dirname(plan), parsedPlan.weights.file);
  for (const name of [plan, weights, ...audio, ...references]) if (!(await stat(name)).isFile()) throw new Error(`Not a regular file: ${name}`);
  state.phase = 'compile'; event('phase', { phase: state.phase });
  const ort = createOrtJsepBuildOptions();
  const alias = { ...ort.alias, ...(engineSource ? { '@nominy/babel-zipenhancer/runtime': engineSource } : {}),
    ...(pipelineSource ? { '@nominy/babel-zipenhancer/pipeline': pipelineSource } : {}) };
  const common = { absWorkingDir: root, bundle: true, platform: 'browser', format: 'iife', target: 'chrome114', write: false, logLevel: 'warning' };
  const [main, worker] = await Promise.all([
    build({ ...common, ...ort, alias, entryPoints: [path.join(root, 'bench/zip-webgpu-benchmark-browser.ts')] }),
    build({ ...common, entryPoints: [path.join(root, 'bench/dsp-worker.ts')] })
  ]);
  await writeFile(path.join(out, 'benchmark-bundle.js'), main.outputFiles[0].contents);
  const artifactStore = createProfileArtifactStore(out);
  server = createServer(async (request, response) => {
    response.setHeader('Content-Security-Policy', "default-src 'none'; script-src 'self'; connect-src 'self'; worker-src 'self'; base-uri 'none'; frame-src 'none'");
    try {
      const url = new URL(request.url, 'http://127.0.0.1'), route = url.pathname;
      if (route === '/control') { response.setHeader('Content-Type', 'application/json'); response.end(JSON.stringify({ stop: existsSync(stopFile) })); return; }
      if (route === '/' && request.method === 'GET') { response.setHeader('Content-Type', 'text/html'); response.end('<!doctype html><title>ZipEnhancer GPU benchmark</title><body>Preparing inference…<script src="/benchmark.js"></script>'); return; }
      const bundle = route === '/benchmark.js' ? main : route === '/dsp-worker.js' ? worker : undefined;
      if (bundle && request.method === 'GET') { response.setHeader('Content-Type', 'text/javascript'); response.end(bundle.outputFiles[0].contents); return; }
      if (route.startsWith('/result/') && request.method === 'POST') {
        const name = route.slice('/result/'.length);
        if (!/^(?:run-\d+(?:-speaker-\d+\.wav|\.json)|summary\.json)$/.test(name)) { response.writeHead(400).end(); return; }
        const offset = url.searchParams.get('offset'), total = url.searchParams.get('total');
        if (offset === null || total === null || !/^\d+$/.test(offset) || !/^\d+$/.test(total)) { response.writeHead(400).end('Missing artifact range'); return; }
        state.phase = 'saving-output'; state.current = { name, completed: Number(offset), total: Number(total) };
        event('artifact-start', state.current);
        const result = await artifactStore.writeChunk(name, request, Number(offset), Number(total));
        state.current = { name, completed: result.nextOffset, total: result.total };
        event('artifact-bytes', { name, completed: result.nextOffset, total: result.total, complete: result.complete });
        response.setHeader('Content-Type', 'application/json'); response.end(JSON.stringify(result)); return;
      }
      let file;
      if (route === '/plan') file = plan;
      else if (route === '/weights') file = weights;
      else if (/^\/audio\/\d+$/.test(route)) file = audio[Number(route.split('/')[2])];
      else if (/^\/reference\/\d+$/.test(route)) file = references[Number(route.split('/')[2])];
      if (!file || request.method !== 'GET') { response.writeHead(404).end(); return; }
      response.setHeader('Content-Type', file.endsWith('.json') ? 'application/json' : 'application/octet-stream');
      const total = (await stat(file)).size, input = createReadStream(file);
      let completed = 0, last = 0;
      response.setHeader('Content-Length', total);
      input.on('data', chunk => {
        completed += chunk.length;
        if (completed === total || Date.now() - last >= 250) {
          last = Date.now(); state.phase = 'loading-input'; state.current = { route, completed, total };
          event('input-bytes', state.current);
        }
      });
      await pipeline(input, response);
    } catch (error) { if (!response.headersSent) response.writeHead(500); response.end(String(error)); }
  });
  admit(); state.phase = 'browser'; event('phase', { phase: state.phase });
  await new Promise((resolve, reject) => { server.once('error', reject); server.listen(0, '127.0.0.1', resolve); });
  browser = await chromium.launch({ ...(executable ? { executablePath: executable } : { channel: 'chrome' }), headless: true });
  page = await browser.newPage();
  page.on('console', value => {
    const text = value.text();
    if (text.startsWith('ZIP_PROGRESS ')) {
      const progress = JSON.parse(text.slice('ZIP_PROGRESS '.length)); state.phase = progress.phase; state.current = progress;
      if (progress.phase === 'run-start' || progress.phase === 'numerical-check') deadline();
      if (progress.phase === 'run-complete') state.completed++;
      if (progress.phase === 'numerical-complete') state.checksCompleted = progress.completed;
      event('progress', { progress });
    } else { event('browser-console', { level: value.type(), text }); }
  });
  page.on('pageerror', error => event('browser-error', { message: error.message }));
  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  await page.waitForFunction(() => typeof globalThis.runZipWebBenchmark === 'function');
  const binding = { schema: 'babel-zip-benchmark-v1', plan: await hashFile(plan), weights: await hashFile(weights),
    audio: await Promise.all(audio.map(hashFile)), references: await Promise.all(references.map(hashFile)),
    bundle: digest(main.outputFiles[0].contents), worker: digest(worker.outputFiles[0].contents),
    driver: await hashFile(fileURLToPath(import.meta.url)), browser: browser.version(), capture, recordBaseline, runs, engineSource, pipelineSource };
  const identity = digest(JSON.stringify(binding)), bindingPath = path.join(out, 'binding.json');
  if (existsSync(bindingPath) && JSON.parse(await readFile(bindingPath, 'utf8')).identity !== identity) throw new Error('Benchmark inputs changed; use a new run directory');
  atomic('binding.json', { identity, ...binding });
  const completedRuns = [];
  for (let run = 0; run < runs; run++) {
    const receipt = path.join(out, `run-${run}.json`);
    if (existsSync(receipt)) {
      const value = JSON.parse(await readFile(receipt, 'utf8'));
      if (value.identity !== identity || value.run !== run || value.lanes.length !== audio.length) throw new Error(`Invalid run checkpoint ${run}`);
      for (let lane = 0; lane < audio.length; lane++) if (await hashFile(path.join(out, `run-${run}-speaker-${lane + 1}.wav`)) !== value.lanes[lane].sha256) throw new Error(`Changed WAV checkpoint ${run}/${lane}`);
      completedRuns.push(value);
    } else {
      for (let lane = 0; lane < audio.length; lane++) {
        const file = path.join(out, `run-${run}-speaker-${lane + 1}.wav`);
        if (existsSync(file)) { const saved = path.join(out, 'incomplete', `${run}-${started}`); await mkdir(saved, { recursive: true }); await rename(file, path.join(saved, path.basename(file))); event('partial-pass-preserved', { run, lane }); }
      }
    }
  }
  if (completedRuns.some((value, index) => value.run !== index)) throw new Error('Non-contiguous completed passes; preserve the checkpoints and investigate missing receipts');
  state.completed = completedRuns.length;
  if (existsSync(path.join(out, 'summary.json'))) {
    const summary = JSON.parse(readFileSync(path.join(out, 'summary.json'), 'utf8'));
    if (completedRuns.length === runs && Array.isArray(summary) && summary.length === runs && summary.every(row => row.identity === identity && row.numericalChecks?.length === 2 && row.numericalChecks.every(check => check.finiteSpectrum && check.finiteWaveform))) {
      state.status = 'completed'; state.checksCompleted = 2; exitCode = 0; event('completed-from-checkpoints');
    } else throw new Error('Incomplete summary checkpoint; preserve it and use a fresh run directory');
  } else {
    atomic('provenance.json', { backend: 'webgpu', plan, weights, audio, references, capture, recordBaseline, runs, engineSource, pipelineSource,
      unsafeGpuFlags: false, browserVersion: browser.version(), identity, resumedRuns: completedRuns.map(value => value.run), generation: randomUUID() });
    admit(); state.phase = 'model-setup'; event('phase', { phase: state.phase }); deadline();
    const result = await page.evaluate(options => globalThis.runZipWebBenchmark(options), { capture, recordBaseline, runs, audioCount: audio.length, identity, completedRuns });
    if (result?.stopped) { state.status = 'stopped'; exitCode = 75; }
    else {
      if (!Array.isArray(result) || result.length !== runs) throw new Error('Benchmark returned a partial run inventory');
      state.completed = result.length; state.status = 'completed'; exitCode = 0;
    }
    event('result', { status: state.status, completed: state.completed, total: runs });
  }
} catch (error) {
  state.status = error.stopped ? 'stopped' : 'failed'; exitCode = error.stopped ? 75 : 1;
  event('error', { message: error.message, stack: error.stack });
} finally {
  clearInterval(heartbeat); clearTimeout(watchdog);
  try { if (browser) await browser.close(); if (server) await new Promise(resolve => server.close(resolve)); }
  catch (error) { state.status = 'failed'; exitCode = 1; event('teardown-error', { message: error.message }); }
  state.exitCode = exitCode; event('terminal'); atomic('exit.json', { status: state.status, exitCode, completed: state.completed, total: runs });
}
process.exitCode = exitCode;
