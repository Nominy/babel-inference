#!/usr/bin/env node
// Run only through the parent psmux controller. No Python, downloads, or dist builds.
import { createHash } from 'node:crypto';
import { createReadStream, existsSync } from 'node:fs';
import { mkdir, readFile, readdir, rename, stat, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { execFile } from 'node:child_process';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs, promisify } from 'node:util';
import { openRun, stoppedError, writeJsonAtomic } from '../packages/babel-lfm3/bench/lfm3-parity/run-common.mjs';
import { ortLfm3RuntimeAssets } from '../packages/babel-lfm3/src/assets.mjs';
import { ortRuntimeAssets } from '../packages/babel-ort-webgpu/build/assets.mjs';
import { createOrtJsepBuildOptions } from '../packages/babel-ort-webgpu/build/ort-jsep-options.mjs';
import { lfm3Fixture, lfm3Inputs, missingLfm3Inputs } from './autoresearch-inputs.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(new URL('../packages/babel-lfm3/package.json', import.meta.url));
const { build } = require('esbuild');
const { chromium } = require('playwright');
const { values: args } = parseArgs({ options: {
  out: { type: 'string' }, main: { type: 'string' }, assets: { type: 'string' }, data: { type: 'string' },
} });
if (!args.out) throw new Error('--out DIR is required');
const inputs = lfm3Inputs(args);
const missing = missingLfm3Inputs(inputs);
if (missing.length) {
  console.error(`Skipping LFM3 benchmark: missing local inputs: ${missing.join(', ')}`);
  process.exit(0);
}
const { clips, embeddingLimits, referenceOrigin } = await import(lfm3Fixture.href);
if (!process.env.PSMUX_SESSION_NAME) throw new Error('Launch under the parent detached psmux controller (PSMUX_SESSION_NAME required)');
const out = path.resolve(args.out);
const run = await openRun({ runDir: out });
Object.assign(run.status, { state: 'initializing', session: process.env.PSMUX_SESSION_NAME,
  cost: { amount: 0, currency: 'USD', paidRequests: 0 }, stopBoundSeconds: 45,
  timing: 'Median of three complete 3-clip sweeps; sum of encoder/readback + decoder.generate wall milliseconds per sweep; warmup, IO, correctness and session loading excluded',
  progress: { done: 0, total: 9, warmups: 0, current: null, tokens: null }, contention: 'Not isolated: other workloads are never stopped' });
let browserServer, browser, server, controlTimer, watchdog, stoppingAt = null, settle;
let writes = Promise.resolve();
const outcome = new Promise(resolve => { settle = resolve; });
const serialize = fn => (writes = writes.then(fn));
const checkStop = () => { if (existsSync(run.stopFile)) throw stoppedError('STOP requested'); };
const measured = Array.from({ length: 3 }, (_, round) => clips.map(clip => ({ id: `r${round + 1}-${clip.name}`, name: clip.name, warmup: false }))).flat();
const receipts = new Map();
let identitySha256, receiptDir;

async function fingerprint(file) {
  checkStop();
  const size = (await stat(file)).size;
  const hash = createHash('sha256');
  let bytes = 0, last = 0;
  for await (const chunk of createReadStream(file, { highWaterMark: 4 * 1024 * 1024 })) {
    checkStop(); hash.update(chunk); bytes += chunk.length;
    if (Date.now() - last >= 1000 || bytes === size) {
      last = Date.now(); run.status.hashing = { file: path.basename(file), bytes, total: size };
      await run.record('hash-progress', run.status.hashing);
      await run.log(`hash ${path.basename(file)} ${bytes}/${size} bytes`);
    }
  }
  return { file: path.resolve(file), bytes: size, sha256: hash.digest('hex') };
}
function validate(receipt) {
  const clip = clips.find(item => item.name === receipt.name);
  if (!clip || JSON.stringify(receipt.ids) !== JSON.stringify(clip.ids) || receipt.text !== clip.text || receipt.stoppedBy !== 'stop') {
    throw new Error(`Immutable token/text/stop reference mismatch: ${receipt.unit}`);
  }
  const e = receipt.embedding;
  if (!e || !Object.values(e).every(Number.isFinite) || e.maxAbs > embeddingLimits.maxAbs || e.meanAbs > embeddingLimits.meanAbs || e.minRowCosine < embeddingLimits.minRowCosine) {
    throw new Error(`CUDA connector embedding gate failed: ${receipt.unit}`);
  }
  for (const key of ['connectorMs', 'generationMs', 'totalMs', 'prefillMs', 'decodeMs']) {
    if (!(Number.isFinite(receipt.timings?.[key]) && receipt.timings[key] > 0)) throw new Error(`Invalid ${key}: ${receipt.unit}`);
  }
  if (!(receipt.timings.decodeRuns > 0 && receipt.timings.prefillRuns > 0)) throw new Error(`No real prefill/decode: ${receipt.unit}`);
}

try {
  // Never leave a stale success result visible for this invocation.
  if (existsSync(path.join(out, 'result.json'))) await rename(path.join(out, 'result.json'), path.join(out, `result.previous-${Date.now()}.json`));
  checkStop();
  try {
    const snapshot = await promisify(execFile)('nvidia-smi', ['--query-gpu=name,uuid,driver_version,memory.used,memory.total,utilization.gpu', '--format=csv,noheader'], { timeout: 5000, windowsHide: true });
    run.status.gpuSnapshot = snapshot.stdout.trim();
    await run.record('gpu-snapshot', { value: run.status.gpuSnapshot, isolated: false });
  } catch (error) { await run.record('gpu-snapshot-unavailable', { error: String(error) }); }
  const pageDir = path.join(out, 'page');
  await mkdir(pageDir, { recursive: true });
  const bundleFile = path.join(pageDir, 'lfm3.js');
  await run.stage('bundle-current-source', () => build({ ...createOrtJsepBuildOptions(),
    entryPoints: [path.join(here, 'autoresearch-lfm3-page.ts')], outfile: bundleFile,
    bundle: true, format: 'esm', platform: 'browser', target: 'chrome120', conditions: ['onnxruntime-web-use-extern-wasm'],
    logLevel: 'warning', sourcemap: false }));
  checkStop();
  const onnxDir = path.join(inputs.main, 'llm/exports/lfm3-eft-ONNX/onnx');
  const external = (await readdir(onnxDir)).filter(name => name.startsWith('decoder_q8f16.onnx_data')).sort();
  if (!external.length) throw new Error(`No q8f16 external data in ${onnxDir}`);
  const files = new Map([
    ['/page.js', bundleFile], ['/model/connector', path.join(inputs.main, 'encoder/gigaam-connector.fp16.onnx')],
    ['/model/decoder', path.join(onnxDir, 'decoder_q8f16.onnx')], ['/model/text', path.join(inputs.assets, 'lfm3-text.json')],
    ['/model/vocab', path.join(inputs.assets, 'lfm3-vocab.bin')],
    ...external.map((name, i) => [`/model/data-${i}`, path.join(onnxDir, name)]),
    ...ortLfm3RuntimeAssets.map(asset => [`/ort/${asset.name}`, asset.sourcePath]),
    ...ortRuntimeAssets.map(asset => [`/ort-jsep/${asset.name}`, asset.sourcePath]),
    ...clips.flatMap(clip => [[`/fixture/${clip.name}/features`, path.join(inputs.data, `features/${clip.name}.f16`)],
      [`/fixture/${clip.name}/embeddings`, path.join(inputs.data, `embeddings/${clip.name}.f32`)]])
  ]);
  const identities = {};
  await run.stage('fingerprint-inputs', async () => {
    for (const [route, file] of files) identities[route] = await fingerprint(file);
    for (const name of ['autoresearch-lfm3.mjs', 'autoresearch-lfm3-fixtures.mjs']) identities[name] = await fingerprint(path.join(here, name));
    identities.infrastructure = await fingerprint(path.join(here, '../packages/babel-lfm3/bench/lfm3-parity/run-common.mjs'));
    identities.chromiumExecutable = await fingerprint(chromium.executablePath());
    for (const clip of clips) {
      if (identities[`/fixture/${clip.name}/features`].sha256 !== clip.featureSha256 || identities[`/fixture/${clip.name}/embeddings`].sha256 !== clip.embeddingSha256) {
        throw new Error(`Fixture changed: ${clip.name}; never rebaseline from a candidate`);
      }
    }
  });
  const identity = { schema: 'lfm3-autoresearch-v1', files: identities, clips, embeddingLimits, measured,
    runtime: { node: process.version, playwright: require('playwright/package.json').version },
    gpuSnapshot: run.status.gpuSnapshot?.split(',').slice(0, 3).join(',') ?? null };
  identitySha256 = createHash('sha256').update(JSON.stringify(identity)).digest('hex');
  receiptDir = path.join(out, 'receipts', identitySha256);
  await mkdir(receiptDir, { recursive: true });
  await writeJsonAtomic(path.join(receiptDir, 'identity.json'), identity);
  const hardwareFile = path.join(receiptDir, 'hardware.json');
  if (existsSync(hardwareFile)) run.status.hardware = JSON.parse(await readFile(hardwareFile, 'utf8'));
  for (const unit of measured) {
    const file = path.join(receiptDir, `${unit.id}.json`);
    if (!existsSync(file)) continue;
    const receipt = JSON.parse(await readFile(file, 'utf8'));
    if (receipt.identitySha256 !== identitySha256 || receipt.unit !== unit.id || receipt.name !== unit.name || receipt.warmup !== false) throw new Error(`Invalid checkpoint ${file}`);
    validate(receipt); receipts.set(unit.id, receipt);
  }
  run.status.progress.done = receipts.size;
  run.status.receiptDir = receiptDir;
  const pending = measured.filter(unit => !receipts.has(unit.id));
  await run.record('resume', { identitySha256, completed: receipts.size, pending: pending.length });
  if (pending.length) {
    const units = [...clips.map(clip => ({ id: `warmup-${clip.name}`, name: clip.name, warmup: true })), ...pending];
    const config = { clips: clips.map(({ ids, text, ...clip }) => clip), units,
      externalData: external.map((name, i) => ({ path: name, url: `/model/data-${i}` })) };
    let lastActivity = Date.now();
    const requestHandler = async (req, res) => {
      res.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
      res.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
      res.setHeader('Cache-Control', 'no-store');
      const url = new URL(req.url, 'http://127.0.0.1');
      if (req.method === 'POST') {
        if (!['/event', '/receipt'].includes(url.pathname)) throw new Error('Unknown POST');
        const chunks = []; let size = 0;
        for await (const chunk of req) { size += chunk.length; if (size > 1024 * 1024) throw new Error('Oversized POST'); chunks.push(chunk); }
        const body = JSON.parse(Buffer.concat(chunks).toString('utf8'));
        await serialize(async () => {
          lastActivity = Date.now();
          if (url.pathname === '/receipt') {
            const unit = units.find(item => item.id === body.unit);
            if (!unit || body.name !== unit.name || body.warmup !== unit.warmup) throw new Error('Unknown unit receipt');
            const receipt = { ...body, identitySha256, completedAt: new Date().toISOString() };
            // Preserve bad outputs too: no candidate failure is hidden by a success-only checkpoint.
            await writeJsonAtomic(path.join(out, `output-${body.unit}-${Date.now()}.json`), receipt);
            validate(receipt);
            if (unit.warmup) run.status.progress.warmups++;
            else {
              await writeJsonAtomic(path.join(receiptDir, `${unit.id}.json`), receipt);
              receipts.set(unit.id, receipt); run.status.progress.done = receipts.size;
            }
            const completed = [...receipts.values()];
            run.status.progress.inferenceUnitsPerSecond = completed.length
              ? completed.length * 1000 / completed.reduce((sum, row) => sum + row.timings.totalMs, 0) : null;
            const remaining = measured.filter(item => !receipts.has(item.id));
            const estimates = remaining.map(item => completed.find(row => row.name === item.name)?.timings.totalMs);
            run.status.progress.etaSeconds = estimates.every(Number.isFinite)
              ? estimates.reduce((sum, value) => sum + value, 0) / 1000 : null;
            await run.log(`${unit.warmup ? 'warmup' : 'measured'} ${unit.id}: ${body.timings.totalMs.toFixed(2)} ms; ${receipts.size}/9 completed`);
            await run.record('unit-completed', { unit: unit.id, warmup: unit.warmup, timings: body.timings, done: receipts.size, total: 9 });
          } else {
            const { type, ...fields } = body;
            if (type === 'hardware') {
              run.status.hardware = fields;
              await writeJsonAtomic(hardwareFile, fields);
            }
            if (type === 'unit-start') {
              run.status.progress.current = fields;
              run.status.progress.tokens = { done: 0, total: null, upperBound: fields.maxTokens, firstTokenMs: null };
            }
            if (type === 'token') {
              const firstTokenMs = run.status.progress.tokens.firstTokenMs ?? fields.elapsedMs;
              run.status.progress.tokens = { ...run.status.progress.tokens, done: fields.index + 1,
                firstTokenMs, lastTokenMs: fields.elapsedMs,
                tokensPerSecond: fields.elapsedMs > firstTokenMs ? fields.index * 1000 / (fields.elapsedMs - firstTokenMs) : null };
            }
            if (type === 'phase') run.status.stage = fields.phase;
            if (type === 'download') run.status.download = fields;
            await run.record(type, fields);
            if (type !== 'token' || fields.index % 10 === 0) await run.log(`${type} ${JSON.stringify(fields)}`);
            if (type === 'page-done') settle(null);
            if (type === 'page-failed') settle(new Error(fields.error));
            if (type === 'stopped') settle(stoppedError('Page stopped'));
          }
        });
        res.end('ok'); return;
      }
      if (url.pathname === '/control') { res.end(JSON.stringify({ stop: existsSync(run.stopFile) })); return; }
      if (url.pathname === '/config.json') { res.setHeader('Content-Type', 'application/json'); res.end(JSON.stringify(config)); return; }
      if (url.pathname === '/') { res.setHeader('Content-Type', 'text/html'); res.end('<!doctype html><script type="module" src="/page.js"></script>'); return; }
      const file = files.get(url.pathname);
      if (!file) { res.statusCode = 404; res.end(); return; }
      const info = await stat(file);
      const ext = path.extname(file);
      res.setHeader('Content-Type', ['.mjs', '.js'].includes(ext) ? 'text/javascript' : ext === '.wasm' ? 'application/wasm' : 'application/octet-stream');
      res.setHeader('Content-Length', info.size);
      const stream = createReadStream(file);
      stream.on('error', error => res.destroy(error)); res.on('close', () => stream.destroy()); stream.pipe(res);
    };
    server = http.createServer((req, res) => void requestHandler(req, res).catch(error => {
      res.statusCode = 400; res.end(String(error)); settle(error);
    }));
    await new Promise((resolve, reject) => { server.once('error', reject); server.listen(0, '127.0.0.1', resolve); });
    const origin = `http://127.0.0.1:${server.address().port}`;
    controlTimer = setInterval(() => {
      if (!existsSync(run.stopFile)) return;
      stoppingAt ??= Date.now(); run.status.state = 'stopping';
      // Decoder abort is cooperative; hung GPU/session setup has a bounded browser-process fallback.
      if (Date.now() - stoppingAt >= 5000) settle(stoppedError('STOP requested; browser shutdown bounds in-flight GPU work'));
    }, 250);
    watchdog = setInterval(() => {
      if (Date.now() - lastActivity > 180_000) settle(new Error('No real browser event for 180 seconds (opaque ORT session/inference stall)'));
    }, 1000);
    checkStop();
    browserServer = await chromium.launchServer({ headless: false, timeout: 30_000,
      args: ['--disable-background-networking', '--disable-component-update', '--disk-cache-size=1'] });
    checkStop();
    browser = await chromium.connect(browserServer.wsEndpoint(), { timeout: 10_000 });
    const context = await browser.newContext({ serviceWorkers: 'block' });
    await context.route('**/*', route => new URL(route.request().url()).origin === origin ? route.continue() : route.abort('blockedbyclient'));
    const page = await context.newPage();
    page.on('pageerror', error => settle(error));
    page.on('crash', () => settle(new Error('Browser renderer crashed')));
    page.on('console', message => { void run.log(`[browser:${message.type()}] ${message.text()}`); });
    run.status.state = 'running';
    await run.record('browser-open', { origin, executable: chromium.executablePath() });
    await page.goto(origin, { timeout: 15_000, waitUntil: 'domcontentloaded' });
    const error = await outcome;
    await writes;
    if (error) throw error;
  }
  checkStop();
  if (receipts.size !== measured.length) throw new Error(`Only ${receipts.size}/${measured.length} measured units completed`);
  const sums = [1, 2, 3].map(round => clips.reduce((sum, clip) => sum + receipts.get(`r${round}-${clip.name}`).timings.totalMs, 0));
  const median = [...sums].sort((a, b) => a - b)[1];
  const rows = [...receipts.values()];
  await writeJsonAtomic(path.join(out, 'result.json'), { latencyMs: median,
    metrics: { measuredUnits: rows.length, sweeps: 3, clipsPerSweep: clips.length, totalAudioSecondsPerSweep: clips.reduce((sum, clip) => sum + clip.duration, 0),
      minSweepMs: Math.min(...sums), maxSweepMs: Math.max(...sums),
      encoderMeanMs: rows.reduce((sum, r) => sum + r.timings.connectorMs, 0) / rows.length,
      prefillMeanMs: rows.reduce((sum, r) => sum + r.timings.prefillMs, 0) / rows.length,
      decodeTokensPerSecond: rows.reduce((sum, r) => sum + r.timings.decodeRuns, 0) / (rows.reduce((sum, r) => sum + r.timings.decodeMs, 0) / 1000),
      embeddingMaxAbs: Math.max(...rows.map(r => r.embedding.maxAbs)), embeddingMinCosine: Math.min(...rows.map(r => r.embedding.minRowCosine)), costUsd: 0 },
    correctness: { passed: true, exactTokenSequences: rows.length, exactTexts: rows.length, naturalStops: rows.length,
      embeddingLimits, referenceOrigin, identitySha256, receiptDir, timing: run.status.timing, sweepMs: sums, hardware: run.status.hardware ?? null,
      contention: run.status.contention, gpuSnapshot: run.status.gpuSnapshot ?? null } });
} catch (error) {
  run.failure = error;
} finally {
  clearInterval(controlTimer); clearInterval(watchdog);
  if (browserServer) {
    let timer;
    try {
      await Promise.race([browserServer.close(), new Promise((_, reject) => { timer = setTimeout(() => reject(new Error('Browser close exceeded 10 seconds')), 10_000); })]);
    } catch (error) {
      await run.record('browser-forced-shutdown', { error: String(error), risk: 'Uncommitted in-flight unit discarded; completed atomic receipts retained' });
      await browserServer.kill().catch(() => {});
    } finally { clearTimeout(timer); }
  }
  server?.closeAllConnections();
  if (server) await new Promise(resolve => server.close(resolve));
  await writes.catch(error => { run.failure ??= error; });
  await run.finish(run.failure ?? null);
  if (run.failure?.stopped) {
    process.exitCode = 75;
    await writeJsonAtomic(path.join(out, 'exit.json'), { state: 'stopped', exitCode: 75, finishedAt: new Date().toISOString() });
  }
}
