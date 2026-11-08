// Shared infrastructure of the dev-only LFM3 browser harnesses (run-lfm3-parity.mjs, run-lfm3-dev300.mjs; not shipped):
// observable run directory (console.log, events.jsonl, atomic status.json with heartbeat, exit.json), STOP-file graceful
// stop, Python stages streaming JSON-line progress, esbuild page bundles, and a headed-Chromium page session served from
// 127.0.0.1 with progress/control endpoints and GPU-memory sampling of Chromium's GPU process.
import { execFile, spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { createReadStream, existsSync, statSync } from 'node:fs';
import { appendFile, mkdir, readFile, rename, rm, writeFile } from 'node:fs/promises';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { build } from 'esbuild';
import { chromium } from 'playwright';
import { ortLfm3RuntimeAssets } from '@nominy/babel-lfm3/assets';
import { ortLfm3BuildPlugin } from '@nominy/babel-lfm3/build';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '../..');
const run$ = promisify(execFile);
const iso = () => new Date().toISOString();

export const readJson = async file => JSON.parse(await readFile(file, 'utf8'));
export async function writeJsonAtomic(file, value) {
  await writeFile(`${file}.tmp`, JSON.stringify(value, null, 1));
  await rename(`${file}.tmp`, file);
}
export const sha256File = file => new Promise((resolve, reject) => {
  const hash = createHash('sha256');
  createReadStream(file).on('data', chunk => hash.update(chunk)).on('error', reject).on('end', () => resolve(hash.digest('hex')));
});
export const stoppedError = message => Object.assign(new Error(message), { stopped: true });

/** Opens (or resumes) a run directory. exit.json marks the end of THIS invocation, so it is removed first. */
export async function openRun({ runDir, smoke = false }) {
  if (smoke && !/smoke/i.test(runDir)) throw new Error('--smoke runs must use a run dir containing "smoke"');
  await mkdir(runDir, { recursive: true });
  await rm(path.join(runDir, 'exit.json'), { force: true });
  const stopFile = path.join(runDir, 'STOP');
  const started = Date.now();
  const status = { state: 'running', stage: null, stages: {}, clip: null, tokens: null, lastEvent: null, error: null, runDir,
    smoke, stop: { file: stopFile, requested: false } };
  // Status/event writes are serialized: concurrent page/python callbacks must not race on the temp file or line order.
  let lastStatusWrite = 0, writes = Promise.resolve();
  const serialized = task => (writes = writes.then(task).catch(error => console.error('status write failed', error)));
  const writeStatus = (force = false) => {
    if (!force && Date.now() - lastStatusWrite < 500) return writes;
    lastStatusWrite = Date.now();
    return serialized(async () => {
      const target = path.join(runDir, 'status.json'), temporary = `${target}.${process.pid}.tmp`;
      await writeFile(temporary, JSON.stringify({ ...status, elapsedSeconds: Math.round((Date.now() - started) / 1000), heartbeatAt: iso() }, null, 2));
      await rename(temporary, target);
    });
  };
  const log = async line => {
    const stamped = `${iso()} ${line}`;
    console.log(stamped);
    await appendFile(path.join(runDir, 'console.log'), `${stamped}\n`);
  };
  const record = (type, fields = {}) => {
    status.lastEvent = { at: iso(), type, ...fields };
    const line = `${JSON.stringify({ at: iso(), stage: status.stage, type, ...fields })}\n`;
    serialized(() => appendFile(path.join(runDir, 'events.jsonl'), line));
    return writeStatus(type !== 'token');
  };
  const heartbeat = setInterval(() => {
    status.stop.requested = existsSync(stopFile);
    void writeStatus(true);
  }, 2000);
  const run = {
    runDir, stopFile, status, log, record, writeStatus,
    stopRequested: () => existsSync(stopFile),
    /** Per-clip token progress with an honest ETA (rate over the clip's own tokens; total = max_new_tokens upper bound). */
    tokenProgress(clip, index, maxNewTokens) {
      const now = Date.now();
      if (!status.tokens || status.tokens.clip !== clip) status.tokens = { clip, done: 0, max: maxNewTokens ?? null, firstAt: now };
      status.tokens.done = index + 1;
      const seconds = (now - status.tokens.firstAt) / 1000;
      status.tokens.tokensPerSecond = seconds > 0 ? +(index / seconds).toFixed(1) : null;
      status.tokens.etaSecondsUpperBound = status.tokens.tokensPerSecond && status.tokens.max
        ? Math.round((status.tokens.max - status.tokens.done) / status.tokens.tokensPerSecond) : null;
    },
    async stage(name, body) {
      if (existsSync(stopFile)) throw stoppedError('stop requested');
      status.stage = name; status.stages[name] = 'running'; status.clip = null; status.tokens = null; status.units = null;
      await record('stage-start', { name });
      await log(`== stage ${name}`);
      try {
        const result = await body();
        status.stages[name] = 'completed';
        await record('stage-done', { name });
        return result;
      } catch (error) {
        status.stages[name] = error.stopped ? 'stopped' : 'failed';
        throw error;
      }
    },
    /** Default handler for Python JSON-line progress: tokens update the token level, everything else is logged. */
    async pythonEvent(event) {
      const { event: type, at: _at, ...fields } = event;
      if (type === 'token') {
        run.tokenProgress(fields.clip, fields.index, fields.maxNewTokens);
        if (fields.index % 25 === 0) await log(`[${status.stage}] ${fields.clip} token ${fields.index + 1}/${fields.maxNewTokens}`);
        return record('token', { source: status.stage, clip: fields.clip, index: fields.index });
      }
      if (type === 'clip-start') status.clip = { name: fields.clip, index: fields.index, total: fields.total };
      if (type === 'unit') status.units = fields;
      await log(`[${status.stage}] ${type} ${JSON.stringify(fields)}`);
      return record(type, { source: status.stage, ...fields });
    },
    /** Terminal state, exit.json and process exit code (0 completed, 3 stopped, 1 failed). */
    async finish(error) {
      const stopped = Boolean(error?.stopped);
      status.state = error ? (stopped ? 'stopped' : 'failed') : 'completed';
      status.error = error && !stopped ? String(error.stack ?? error) : null;
      if (error) await log(stopped ? 'stopped on request; rerun the same command (after removing STOP) to resume' : `FAILED ${error.stack ?? error}`);
      clearInterval(heartbeat);
      await record('end', { state: status.state });
      await writeStatus(true);
      const exitCode = error ? (stopped ? 3 : 1) : 0;
      await writeJsonAtomic(path.join(runDir, 'exit.json'), { state: status.state, finishedAt: iso(), exitCode });
      await rm(`${path.join(runDir, 'status.json')}.${process.pid}.tmp`, { force: true });
      process.exitCode = exitCode;
    }
  };
  return run;
}

/** Runs a Python stage script; JSON lines on stdout go to `onEvent`, other output to the console log. Resolves the exit code. */
export function runPython(run, script, argv, { python, cwd = root, env = {}, onEvent = run.pythonEvent } = {}) {
  return new Promise((resolve, reject) => {
    const child = spawn(python, [path.join(here, script), ...argv],
      { cwd, env: { ...process.env, PYTHONUTF8: '1', PYTHONUNBUFFERED: '1', ...env }, stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
    let buffer = '';
    child.stdout.on('data', chunk => {
      buffer += chunk;
      let newline;
      while ((newline = buffer.indexOf('\n')) >= 0) {
        const line = buffer.slice(0, newline).trim(); buffer = buffer.slice(newline + 1);
        if (!line) continue;
        let parsed = null;
        try { parsed = JSON.parse(line); } catch { void run.log(`[py] ${line}`); continue; }
        void onEvent(parsed);
      }
    });
    child.stderr.on('data', chunk => { for (const line of String(chunk).split(/\r?\n/)) if (line.trim()) void run.log(`[py:err] ${line}`); });
    child.on('error', reject);
    child.on('close', code => resolve(code));
  });
}

/** Bundles a harness page with package-owned ORT resolution (extern WASM loaded from /ort/) and the package's ORT 1.30
 * build transforms (src/ort-transforms.mjs), as in application builds. */
export async function bundlePage(run, entry, outfile) {
  await build({ entryPoints: [path.join(here, entry)], outfile, bundle: true, format: 'esm', platform: 'browser',
    target: 'chrome120', conditions: ['onnxruntime-web-use-extern-wasm'], plugins: [ortLfm3BuildPlugin()], logLevel: 'warning', sourcemap: false });
  const sha256 = await sha256File(outfile);
  await run.log(`page bundle ${outfile} sha256 ${sha256}`);
  return { outfile, sha256 };
}

const powershell = async command => (await run$('powershell.exe', ['-NoProfile', '-Command', command], { windowsHide: true })).stdout.trim();

/** Dedicated GPU memory (MiB) of Chromium's GPU process: WDDM's per-process counter (nvidia-smi reports N/A per process).
 * The browser process is the one launched with this run's unique profile directory; its gpu-process child is sampled. */
async function gpuProcessMemoryMiB(profileToken) {
  const pid = await powershell(`$all = Get-CimInstance Win32_Process -Filter "Name='chrome.exe'"; ` +
    `$main = $all | Where-Object { $_.CommandLine -like '*${profileToken}*' -and $_.CommandLine -notlike '*--type=*' } | Select-Object -First 1; ` +
    `if ($main) { ($all | Where-Object { $_.ParentProcessId -eq $main.ProcessId -and $_.CommandLine -like '*--type=gpu-process*' } | Select-Object -First 1).ProcessId }`);
  if (!pid) return null;
  const value = await powershell(`((Get-Counter -Counter "\\GPU Process Memory(pid_${pid}_*)\\Dedicated Usage" -ErrorAction SilentlyContinue).CounterSamples | Measure-Object CookedValue -Sum).Sum`);
  return value ? Math.round(Number(value) / 2 ** 20) : null;
}

/**
 * Serves the bundled page and runs it in headed Chromium until it reports page-done / page-failed / stopped.
 * Endpoints: POST /event (progress), POST <path> for each `posts` handler (raw Buffer body), GET /control (stop flag),
 * GET /config.json, /page.js, /ort/<ORT 1.30 loader+WASM>, and static `routes` (prefix -> directory). `chromiumArgs` are
 * appended to the launch flags (e.g. --enable-webgpu-developer-features for unquantized GPU timestamps), followed by the
 * host's space-separated LFM3_BENCH_CHROMIUM_ARGS (e.g. Linux NVIDIA under Xvfb: --use-angle=vulkan --ignore-gpu-blocklist
 * --enable-dawn-features=vulkan_enable_f16_on_nvidia).
 */
export async function runPage(run, { bundle, config, routes = {}, posts = {}, watchdogMs = 600_000, chromiumArgs = [] }) {
  const ortFiles = new Map(ortLfm3RuntimeAssets.map(({ name, sourcePath }) => [name, sourcePath]));
  const types = { '.mjs': 'text/javascript', '.js': 'text/javascript', '.wasm': 'application/wasm', '.json': 'application/json' };
  const { status, log, record } = run;
  let finish, lastPageEvent = Date.now(), lastTokenLog = 0;
  const finished = new Promise(resolve => { finish = resolve; });
  const readBody = req => new Promise(resolve => { const chunks = []; req.on('data', chunk => chunks.push(chunk)); req.on('end', () => resolve(Buffer.concat(chunks))); });
  const server = http.createServer((req, res) => {
    const url = new URL(req.url, 'http://127.0.0.1');
    res.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
    res.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
    res.setHeader('Cache-Control', 'no-store');  // multi-GB model files must not be duplicated into the HTTP cache
    if (req.method === 'POST' && url.pathname === '/event') {
      void readBody(req).then(async body => {
        lastPageEvent = Date.now();
        res.end('ok');
        const { type, ...fields } = JSON.parse(body.toString('utf8'));
        if (type === 'token') {
          run.tokenProgress(fields.clip, fields.index, status.clip?.maxNewTokens);
          if (Date.now() - lastTokenLog > 5000) { lastTokenLog = Date.now(); await log(`[web] ${fields.clip} token ${fields.index + 1}/${status.clip?.maxNewTokens}`); }
          return record('token', { source: 'browser', clip: fields.clip, index: fields.index });
        }
        if (type === 'clip-start') status.clip = { name: fields.clip, index: fields.index, total: fields.total, maxNewTokens: fields.maxNewTokens };
        if (type === 'download') status.download = fields;
        else await log(`[web] ${type} ${JSON.stringify(fields).slice(0, 2000)}`);
        await record(type, { source: 'browser', ...fields });
        if (type === 'page-done' || type === 'page-failed' || type === 'stopped') finish(type);
      });
      return;
    }
    if (req.method === 'POST' && posts[url.pathname]) {
      void readBody(req).then(async body => {
        lastPageEvent = Date.now();
        try { await posts[url.pathname](url, body); res.end('ok'); } catch (error) { res.statusCode = 400; res.end(String(error)); void log(`[web] ${url.pathname} rejected: ${error}`); }
      });
      return;
    }
    if (url.pathname === '/control') { res.setHeader('Content-Type', 'application/json'); res.end(JSON.stringify({ stop: run.stopRequested() })); return; }
    if (url.pathname === '/config.json') { res.setHeader('Content-Type', 'application/json'); res.end(JSON.stringify(config)); return; }
    if (url.pathname === '/') { res.setHeader('Content-Type', 'text/html'); res.end('<!doctype html><meta charset="utf-8"><title>LFM3 harness</title><script type="module" src="/page.js"></script>'); return; }
    let file = null;
    if (url.pathname === '/page.js') file = bundle.outfile;
    else if (url.pathname.startsWith('/ort/') && ortFiles.has(url.pathname.slice(5))) file = ortFiles.get(url.pathname.slice(5));
    else for (const [prefix, dir] of Object.entries(routes)) {
      const relative = decodeURIComponent(url.pathname.slice(prefix.length));
      if (url.pathname.startsWith(prefix) && !relative.includes('..')) file = path.join(dir, relative);
    }
    if (!file || !existsSync(file) || !statSync(file).isFile()) { res.statusCode = 404; res.end(); return; }
    res.setHeader('Content-Type', types[path.extname(file)] ?? 'application/octet-stream');
    res.setHeader('Content-Length', statSync(file).size);
    createReadStream(file).pipe(res);
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const port = server.address().port;
  // A throwaway profile with a unique name: identifies this Chromium's process tree for GPU-memory sampling.
  const profile = path.join(run.runDir, 'page', `profile-${process.pid}-${Date.now()}`);
  const hostArgs = (process.env.LFM3_BENCH_CHROMIUM_ARGS ?? '').split(/\s+/).filter(Boolean);
  const context = await chromium.launchPersistentContext(profile, { headless: false,
    args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--disk-cache-size=1', ...chromiumArgs, ...hostArgs] });
  if (hostArgs.length) await log(`chromium host args (LFM3_BENCH_CHROMIUM_ARGS): ${hostArgs.join(' ')}`);
  status.gpu = { gpuProcessDedicatedMiB: null, peakMiB: null, samples: 0 };
  let sampling = true;
  const sampler = (async () => {
    while (sampling) {
      try {
        const mib = await gpuProcessMemoryMiB(path.basename(profile));
        if (mib !== null) {
          status.gpu = { gpuProcessDedicatedMiB: mib, peakMiB: Math.max(status.gpu.peakMiB ?? 0, mib), samples: status.gpu.samples + 1 };
          await record('gpu-memory', status.gpu);
        }
      } catch (error) { await log(`gpu memory sample failed: ${error}`); }
      for (let i = 0; i < 10 && sampling; i++) await new Promise(resolve => setTimeout(resolve, 1000));
    }
  })();
  try {
    const page = context.pages()[0] ?? await context.newPage();
    page.on('console', message => void log(`[page:${message.type()}] ${message.text().slice(0, 1000)}`));
    page.on('pageerror', error => void log(`[page:error] ${error.stack ?? error}`));
    page.on('crash', () => { void log('[page] renderer crashed'); finish('page-crashed'); });
    await record('browser-open', { port, profile });
    await page.goto(`http://127.0.0.1:${port}/`);
    // Stall watchdog: the page reports at least once per second while downloading/decoding.
    const outcome = await Promise.race([finished, new Promise(resolve => {
      const timer = setInterval(() => { if (Date.now() - lastPageEvent > watchdogMs) { clearInterval(timer); resolve('stalled'); } }, 5000);
      void finished.then(() => clearInterval(timer));
    })]);
    if (outcome === 'stopped') throw stoppedError('browser stopped');
    if (outcome !== 'page-done') throw new Error(`browser page ${outcome}`);
    return { gpu: { ...status.gpu } };
  } finally {
    sampling = false;
    await sampler;
    await context.close();
    await rm(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 500 });
    server.close();
  }
}
