import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createServer } from 'node:http';
import { createReadStream, existsSync, writeFileSync, renameSync, appendFileSync } from 'node:fs';
import { mkdir, readFile, rename, stat } from 'node:fs/promises';
import { pipeline } from 'node:stream/promises';
import { createHash, randomUUID } from 'node:crypto';
import { build } from 'esbuild';
import { chromium } from 'playwright';
import { createOrtJsepBuildOptions } from '../packages/babel-ort-webgpu/build/ort-jsep-options.mjs';
import { createProfileArtifactStore } from '../packages/babel-zipenhancer/bench/zip-profile-artifacts.mjs';
import { missingZipInputs, zipInputs } from './autoresearch-inputs.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));
if (process.argv.length !== 4 || process.argv[2] !== '--out') throw new Error('Usage: node autoresearch-zipenhancer.mjs --out DIR');
const missing = missingZipInputs();
if (missing.length) {
  console.error(`Skipping ZipEnhancer benchmark: missing local inputs: ${missing.join(', ')}`);
  process.exit(0);
}
if (!process.env.PSMUX_SESSION_NAME) throw new Error('Run under the parent detached psmux controller');
const out = path.resolve(process.argv[3]);
await mkdir(out, { recursive: true });
const stopFile = path.join(out, 'STOP'), started = Date.now();
const invocation = randomUUID(), attempt = path.join(out, 'attempts', invocation);
await mkdir(attempt, { recursive: true });
const assets = {
  plan: [path.join(root, 'packages/babel-zipenhancer/models/zipenhancer-webgpu.plan.json'), '28a9ece081d3e3bc2dfe1db8ba35d4ddd5cc7e968207e8556b383cc1c1b396c8'],
  weights: [path.join(root, 'packages/babel-zipenhancer/models/zipenhancer-webgpu.weights.bin'), 'a650b70e271b5161d2e5e0cf60ed8c98e38ed5a439936222e054512f481479ed'],
  audio: [path.resolve(zipInputs.audio), '146e7cb0bb6a2a3d75e44c7ad5763b3ea18e45cb7d7b9835eea66e0168d3a01d'],
  reference: [path.resolve(zipInputs.reference), '983c94587423d601186e1cb71cd6f5b75b5353d6ce3d96e0f72710899cf01b7c'],
};
const digest = bytes => createHash('sha256').update(bytes).digest('hex');
const hashFile = async file => { const hash = createHash('sha256'); for await (const chunk of createReadStream(file)) hash.update(chunk); return hash.digest('hex'); };
const word = new Int32Array(new SharedArrayBuffer(4));
function atomic(name, value) {
  const target = path.join(out, name), tmp = `${target}.${invocation}.tmp`;
  writeFileSync(tmp, JSON.stringify(value, null, 2) + '\n');
  for (let retry = 0; ; retry++) {
    try { renameSync(tmp, target); return; }
    catch (error) { if (!['EPERM', 'EACCES', 'EBUSY'].includes(error.code) || retry === 20) throw error; Atomics.wait(word, 0, 0, 50); }
  }
}
const state = { status: 'initializing', phase: 'inputs', completed: 0, total: 3, cost: 0,
  session: process.env.PSMUX_SESSION_NAME, invocation, lastActivityAt: new Date().toISOString() };
function event(type, detail = {}) {
  const at = new Date().toISOString();
  const row = { at, type, elapsedSeconds: (Date.now() - started) / 1000, ...detail };
  appendFileSync(path.join(out, 'events.jsonl'), JSON.stringify(row) + '\n');
  appendFileSync(path.join(out, 'run.log'), JSON.stringify(row) + '\n');
  console.log(JSON.stringify(row));
  if (type !== 'heartbeat') state.lastActivityAt = at;
  state.heartbeat = at; state.elapsedSeconds = row.elapsedSeconds;
  atomic('status.json', state);
}
function admit() { if (existsSync(stopFile)) throw Object.assign(new Error('Graceful stop requested'), { stopped: true }); }
let browser, server, page, exitCode = 1, stoppingAt, closedForStop = false;
const heartbeat = setInterval(() => {
  if (existsSync(stopFile)) {
    stoppingAt ??= Date.now(); state.status = 'stopping';
    // AbortSignal drains normally; close the isolated browser if the GPU never returns.
    if (Date.now() - stoppingAt > 30_000 && !closedForStop) {
      closedForStop = true; event('stop-deadline', { boundSeconds: 31, partialPassPreserved: true });
      void browser?.close();
    }
  }
  event('heartbeat', { phase: state.phase, current: state.current });
}, 1000);
let deadline;
try {
  admit(); event('start');
  for (const [name, [file, expected]] of Object.entries(assets)) {
    event('asset-hash', { name, bytes: (await stat(file)).size });
    if (await hashFile(file) !== expected) throw new Error(`Immutable ${name} SHA-256 mismatch: ${file}`);
    admit();
  }
  state.phase = 'compile'; event('phase');
  // Resolve package exports directly to checkout source, never package dist output.
  const alias = {};
  for (const name of ['babel-inference-core', 'babel-zipenhancer', 'babel-ort-webgpu']) {
    const directory = path.join(root, 'packages', name);
    const pkg = JSON.parse(await readFile(path.join(directory, 'package.json'), 'utf8'));
    for (const [key, value] of Object.entries(pkg.exports)) {
      const target = typeof value === 'string' ? value : value.default;
      if (target?.startsWith('./src/') && !key.includes('*')) alias[`${pkg.name}/${key.slice(2)}`] = path.join(directory, target);
    }
  }
  const ort = createOrtJsepBuildOptions();
  const common = { absWorkingDir: root, bundle: true, platform: 'browser', format: 'iife', target: 'chrome114', write: false, logLevel: 'warning', metafile: true };
  const main = await build({ ...common, ...ort, alias: { ...ort.alias, ...alias }, entryPoints: [path.join(root, 'bench/autoresearch-zipenhancer-browser.ts')] });
  const worker = await build({ ...common, alias, entryPoints: [path.join(root, 'packages/babel-zipenhancer/bench/dsp-worker.ts')] });
  admit();
  browser = await chromium.launch({ channel: 'chrome', headless: true });
  const binding = { schema: 'autoresearch-zip-v1', assets, bundle: digest(main.outputFiles[0].contents), worker: digest(worker.outputFiles[0].contents),
    driver: await hashFile(fileURLToPath(import.meta.url)), artifactStore: await hashFile(path.join(root, 'packages/babel-zipenhancer/bench/zip-profile-artifacts.mjs')),
    browser: browser.version(), runs: 3, warmup: 1, capture: false, relativeRmseLimit: 0.001, maxAbsErrorLimit: 0.001 };
  const identity = digest(JSON.stringify(binding));
  if (existsSync(path.join(out, 'binding.json')) && JSON.parse(await readFile(path.join(out, 'binding.json'), 'utf8')).identity !== identity) throw new Error('Incompatible checkpoint: use a new output directory');
  atomic('binding.json', { identity, ...binding });
  writeFileSync(path.join(attempt, 'benchmark.js'), main.outputFiles[0].contents);
  writeFileSync(path.join(attempt, 'build-inputs.json'), JSON.stringify({ main: main.metafile, worker: worker.metafile }, null, 2));
  const completedRuns = [];
  for (let run = 0; run < 3; run++) {
    const file = path.join(out, `run-${run}.json`);
    if (!existsSync(file)) continue;
    const receipt = JSON.parse(await readFile(file, 'utf8'));
    if (run !== completedRuns.length || receipt.identity !== identity || receipt.run !== run || !(receipt.totalMs > 0) || !Number.isFinite(receipt.totalMs) ||
        !(receipt.comparison?.relativeRmse <= 0.001) || !(receipt.comparison?.maxAbsError <= 0.001) ||
        await hashFile(path.join(out, `run-${run}-speaker-1.wav`)) !== receipt.sha256) throw new Error(`Invalid completed checkpoint ${run}`);
    completedRuns.push(receipt);
  }
  state.completed = completedRuns.length;
  const store = createProfileArtifactStore(attempt);
  server = createServer(async (request, response) => {
    try {
      const url = new URL(request.url, 'http://127.0.0.1');
      response.setHeader('Content-Security-Policy', "default-src 'none'; script-src 'self'; connect-src 'self'; worker-src 'self'");
      if (url.pathname === '/control') { response.end(JSON.stringify({ stop: existsSync(stopFile) })); return; }
      if (url.pathname === '/') { response.setHeader('Content-Type', 'text/html'); response.end('<!doctype html><body><script src="/benchmark.js"></script>'); return; }
      const bundle = url.pathname === '/benchmark.js' ? main : url.pathname === '/dsp-worker.js' ? worker : null;
      if (bundle) { response.setHeader('Content-Type', 'text/javascript'); response.end(bundle.outputFiles[0].contents); return; }
      if (request.method === 'POST' && /^\/result\/run-[0-3](?:-speaker-1\.wav|\.json)$/.test(url.pathname)) {
        const name = url.pathname.slice('/result/'.length);
        const result = await store.writeChunk(name, request, Number(url.searchParams.get('offset')), Number(url.searchParams.get('total')));
        event('artifact-bytes', { name, ...result });
        if (result.complete && /^run-[0-2]\.json$/.test(name)) {
          const receipt = JSON.parse(await readFile(path.join(attempt, name), 'utf8'));
          const wav = `run-${receipt.run}-speaker-1.wav`;
          if (receipt.identity !== identity || receipt.run !== completedRuns.length || await hashFile(path.join(attempt, wav)) !== receipt.sha256) throw new Error('Invalid new receipt');
          // Publish WAV before atomic receipt: incomplete attempts remain inspectable, never reusable.
          if (existsSync(path.join(out, wav))) await rename(path.join(out, wav), path.join(attempt, `orphan-${wav}`));
          await rename(path.join(attempt, wav), path.join(out, wav));
          atomic(name, receipt); completedRuns.push(receipt); state.completed = completedRuns.length;
        }
        response.end(JSON.stringify(result)); return;
      }
      const asset = assets[url.pathname.slice(1)];
      if (!asset || request.method !== 'GET') { response.writeHead(404).end(); return; }
      const total = (await stat(asset[0])).size;
      response.setHeader('Content-Length', total);
      const stream = createReadStream(asset[0]); let bytes = 0, last = 0;
      stream.on('data', chunk => { bytes += chunk.length; if (bytes === total || Date.now() - last > 250) { last = Date.now(); event('asset-bytes', { name: url.pathname, completed: bytes, total }); } });
      await pipeline(stream, response);
    } catch (error) { event('server-error', { message: error.message }); if (!response.headersSent) response.writeHead(500); response.end(error.message); }
  });
  let results = completedRuns;
  if (completedRuns.length !== 3) {
    admit(); await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
    page = await browser.newPage();
    const origin = `http://127.0.0.1:${server.address().port}`;
    await page.route('**/*', route => route.request().url().startsWith(`${origin}/`) ? route.continue() : route.abort('blockedbyclient'));
    page.on('console', message => {
      if (message.text().startsWith('ZIP_PROGRESS ')) {
        const progress = JSON.parse(message.text().slice(13)); state.phase = progress.phase; state.current = progress;
        event('progress', progress);
      } else event('browser-console', { level: message.type(), text: message.text() });
    });
    page.on('pageerror', error => event('browser-error', { message: error.message }));
    deadline = setTimeout(() => { event('deadline', { seconds: 600 }); void browser.close(); }, 600_000);
    await page.goto(origin); await page.waitForFunction(() => typeof globalThis.runAutoresearchZip === 'function');
    state.status = 'running';
    results = await page.evaluate(options => globalThis.runAutoresearchZip(options), { identity, completedRuns });
    if (results?.stopped) throw Object.assign(new Error('Stopped after draining active chunk'), { stopped: true });
  }
  admit();
  if (!Array.isArray(results) || results.length !== 3) throw new Error('Incomplete measured repetitions');
  const times = results.map(row => row.totalMs).sort((a, b) => a - b);
  atomic('result.json', { latencyMs: times[1], metrics: { minMs: times[0], maxMs: times[2], meanMs: times.reduce((a, b) => a + b, 0) / 3,
    repetitions: 3, audioSeconds: results[0].frameCount / results[0].sampleRate, maxRelativeRmse: Math.max(...results.map(r => r.comparison.relativeRmse)),
    maxAbsError: Math.max(...results.map(r => r.comparison.maxAbsError)) }, correctness: { passed: true, identity, referenceSha256: assets.reference[1],
    relativeRmseLimit: 0.001, maxAbsErrorLimit: 0.001, exactFrameCount: true, exactSampleRate: true },
    timing: 'Median of three full decode/normalize/STFT/neural/ISTFT/encode passes; fresh-engine full-pipeline warmup excluded; model load, checks and output persistence excluded.' });
  state.status = 'completed'; exitCode = 0; event('completed', { resumed: completedRuns.length });
} catch (error) {
  exitCode = error.stopped || existsSync(stopFile) ? 75 : 1; state.status = exitCode === 75 ? 'stopped' : 'failed';
  event('error', { message: error.message, stack: error.stack });
} finally {
  clearInterval(heartbeat); clearTimeout(deadline);
  try { await browser?.close(); if (server?.listening) { server.closeAllConnections(); await new Promise(resolve => server.close(resolve)); } }
  catch (error) { exitCode = 1; state.status = 'failed'; event('teardown-error', { message: error.message }); }
  state.exitCode = exitCode; event('terminal'); atomic('exit.json', { status: state.status, exitCode, completed: state.completed, cost: 0 });
}
process.exitCode = exitCode;
