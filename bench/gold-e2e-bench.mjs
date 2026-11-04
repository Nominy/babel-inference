// Real-model Gold integration benchmark. Explicit build/model/audio/Helper inputs; no synthetic inference.
// One cold+warm pair owns a browser runtime. Completed pairs are resumable; a partial pair must
// restart its cold runtime state, but each completed unit is also retained for diagnosis.
// STOP prevents new units, drains the active unit (bounded by install/sample/draft deadlines),
// and exits 75. Run through a detached psmux session and bench/supervise.mjs.
import { createHash } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { appendFileSync, createReadStream, existsSync, readFileSync, readdirSync, renameSync, writeFileSync, mkdirSync } from 'node:fs';
import { cpus, freemem } from 'node:os';
import { createServer } from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createAppliedNativeSurface } from './native-surface.mjs';

const RUN = path.dirname(fileURLToPath(import.meta.url));
const args = new Map();
for (let i = 2; i < process.argv.length; i += 2) args.set(process.argv[i].replace(/^--/, ''), process.argv[i + 1]);
for (const key of args.keys()) if (!['out', 'rounds', 'headed', 'only', 'builds', 'bundle', 'speech', 'helper', 'builds-root', 'workspace', 'port', 'volunteer-status'].includes(key)) throw new Error(`Unknown argument --${key}`);
for (const name of ['out', 'workspace', 'bundle', 'speech', 'helper', 'builds-root', 'builds']) if (!args.get(name)) throw new Error(`Missing --${name}`);
const workspace = path.resolve(args.get('workspace'));
const out = path.resolve(args.get('out'));
const rounds = Number(args.get('rounds') ?? 3);
const only = args.get('only') ? new Set(args.get('only').split(',')) : null;
const BUNDLE = path.resolve(args.get('bundle'));
const SPEECH = path.resolve(args.get('speech'));
const HELPER = path.resolve(args.get('helper'));
const VOLUNTEER_STATUS = args.get('volunteer-status') ? path.resolve(args.get('volunteer-status')) : null;
const PORT = Number(args.get('port') ?? 8799), SUPPLIER = `http://127.0.0.1:${PORT}/local-model`;
const ARMS = args.get('builds').split(',');
const BUILDS = Object.fromEntries(ARMS.map(v => {
  if (!/^\w{3}$/.test(v)) throw new Error(`Arm names have exactly 3 characters: ${v}`);
  return [v, path.join(path.resolve(args.get('builds-root')), v)];
}));
const LIMITS = { install: 30 * 60e3, sample: 10 * 60e3, draft: 30 * 60e3 };
if (!process.env.PSMUX_SESSION_NAME) throw new Error('Launch inside a named detached psmux session with PSMUX_SESSION_NAME set.');
mkdirSync(path.join(out, 'steps'), { recursive: true });
mkdirSync(path.join(out, 'unit-receipts'), { recursive: true });

const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const atomic = (name, value) => { const file = path.join(out, name), temporary = `${file}.tmp-${process.pid}`;
  writeFileSync(temporary, JSON.stringify(value, null, 2) + '\n');
  for (let attempt = 0; ; attempt++) {
    try { renameSync(temporary, file); break; } catch (error) {
      if (!['EPERM', 'EACCES', 'EBUSY'].includes(error.code) || attempt === 20) throw error;
      Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 50);
    }
  } };
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const started = Date.now();
const steps = ARMS.map(v => `setup-${v}`);
for (let round = 1; round <= rounds; round++) {
  const rotated = ARMS.map((_, i) => ARMS[(i + round - 1) % ARMS.length]);
  for (const v of round % 2 ? rotated : rotated.reverse()) steps.push(`r${round}-${v}`);
}
const selected = only ? steps.filter(step => only.has(step)) : steps;
let state = { status: 'initializing', session: process.env.PSMUX_SESSION_NAME, step: null, stepIndex: 0, totalSteps: selected.length,
  startedAt: new Date(started).toISOString(), completedSteps: 0, unit: null, phase: null, inFlight: null, out };
const event = value => {
  const at = new Date().toISOString(), entry = { at, elapsedSeconds: +((Date.now() - started) / 1000).toFixed(1), step: state.step, unit: state.unit, ...value };
  appendFileSync(path.join(out, 'events.jsonl'), JSON.stringify(entry) + '\n');
  if (value.type !== 'heartbeat') { const line = `${at} [${state.step ?? '-'}/${state.unit ?? '-'}] ${JSON.stringify(value)}`;
    appendFileSync(path.join(out, 'run.log'), line + '\n'); console.log(line.length > 400 ? line.slice(0, 400) + '…' : line); }
  state = { ...state, heartbeat: at, elapsedSeconds: entry.elapsedSeconds, freeMemGiB: +(freemem() / 2 ** 30).toFixed(2),
    ...(value.type !== 'heartbeat' ? { lastEvent: value.type } : {}) };
  atomic('status.json', state);
};
const stopRequested = () => existsSync(path.join(out, 'STOP'));
const admit = what => { if (stopRequested()) throw Object.assign(new Error(`STOP before ${what}`), { stop: true }); };

// GPU memory: whole-device used MiB (WebGPU allocations are not attributable per process).
const gpuSamples = [];
let cpuPrevious = cpus().map(cpu => cpu.times);
const sampleGpu = () => {
  const result = spawnSync('nvidia-smi', ['--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits'], { encoding: 'utf8', windowsHide: true });
  const [usedMiB, utilization] = (result.stdout ?? '').trim().split(',').map(Number);
  const now = cpus().map(cpu => cpu.times);
  let busy = 0, total = 0;
  now.forEach((t, i) => { const p = cpuPrevious[i] ?? t, d = k => t[k] - p[k]; const all = d('user') + d('nice') + d('sys') + d('idle') + d('irq'); total += all; busy += all - d('idle'); });
  cpuPrevious = now;
  let volunteer = null;
  try { const s = JSON.parse(readFileSync(VOLUNTEER_STATUS, 'utf8')); volunteer = { state: s.state, lastLease: s.lastLease ?? null, leases: s.leases ?? null }; } catch { /* not running */ }
  if (Number.isFinite(usedMiB)) { const value = { at: Date.now(), step: state.step, unit: state.unit, usedMiB, utilization, cpuBusyPct: total ? +(100 * busy / total).toFixed(1) : null, volunteer };
    gpuSamples.push(value); appendFileSync(path.join(out, 'gpu.jsonl'), JSON.stringify(value) + '\n'); }
};
const gpuTimer = setInterval(sampleGpu, 2000);
const heartbeat = setInterval(() => event({ type: 'heartbeat', phase: state.phase, inFlight: state.inFlight }), 5000);
const gpuPeak = (step, unit) => Math.max(...gpuSamples.filter(item => item.step === step && (!unit || item.unit === unit)).map(item => item.usedMiB), -Infinity);

// Static loopback model supplier (GET/HEAD with byte ranges): exactly the manifest files + the supplied sample WAV.
const manifestBytes = readFileSync(path.join(BUNDLE, 'manifest.json')), manifest = JSON.parse(manifestBytes);
const supplierFiles = new Map([['manifest.json', manifestBytes.length], ...manifest.files.map(file => [file.path, file.bytes]),
  ['sample-russian-15s.wav', readFileSync(path.join(BUNDLE, 'sample-russian-15s.wav')).length]]);
let servedBytes = 0;
const supplier = createServer((request, response) => {
  const relative = decodeURIComponent(new URL(request.url, SUPPLIER).pathname.replace(/^\/local-model\//, ''));
  const bytes = supplierFiles.get(relative);
  if (bytes === undefined || !['GET', 'HEAD'].includes(request.method)) { response.writeHead(404).end(); return; }
  let start = 0, end = bytes - 1, status = 200;
  const range = request.headers.range && /^bytes=(\d+)-(\d*)$/.exec(request.headers.range);
  if (request.headers.range && !range) { response.writeHead(416).end(); return; }
  if (range) { start = +range[1]; end = range[2] ? Math.min(+range[2], bytes - 1) : bytes - 1; status = 206;
    response.setHeader('Content-Range', `bytes ${start}-${end}/${bytes}`); }
  response.setHeader('Content-Length', end - start + 1); response.setHeader('Accept-Ranges', 'bytes');
  response.setHeader('Content-Type', relative.endsWith('.json') ? 'application/json' : relative.endsWith('.wav') ? 'audio/wav' : 'application/octet-stream');
  response.writeHead(status);
  if (request.method === 'HEAD') { response.end(); return; }
  const input = createReadStream(path.join(BUNDLE, relative), { start, end });
  input.on('data', chunk => { servedBytes += chunk.length; });
  input.on('error', () => response.destroy()); response.on('close', () => input.destroy()); input.pipe(response);
});

const speechManifest = JSON.parse(readFileSync(path.join(SPEECH, 'manifest.json'), 'utf8'));
function artifactFiles(directory, prefix = '') {
  return readdirSync(directory, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name)).flatMap(entry => {
    const relative = prefix + entry.name, file = path.join(directory, entry.name);
    if (entry.isDirectory()) return artifactFiles(file, relative + '/');
    if (!entry.isFile()) throw new Error(`Non-regular benchmark artifact: ${file}`);
    return [[relative, sha(readFileSync(file))]];
  });
}
const helperIdentity = { manifest: sha(readFileSync(path.join(HELPER, 'manifest.json'))), dist: artifactFiles(path.join(HELPER, 'dist')) };
const speechIdentity = speechManifest.tracks.map(track => [track.path, sha(readFileSync(path.join(SPEECH, track.path)))]);
const identities = Object.fromEntries(Object.entries(BUILDS).map(([v, dir]) => [v, sha(JSON.stringify({
  offscreen: sha(readFileSync(path.join(dir, 'dist/offscreen/local-model-host.js'))), content: sha(readFileSync(path.join(dir, 'dist/content/entry.js'))),
  options: sha(readFileSync(path.join(dir, 'dist/options/options.js'))), manifest: sha(manifestBytes),
  speech: sha(readFileSync(path.join(SPEECH, 'manifest.json'))), speechBytes: speechIdentity, helper: helperIdentity,
  surface: sha(readFileSync(path.join(RUN, 'native-surface.mjs'))), supplier: SUPPLIER,
  driver: sha(readFileSync(fileURLToPath(import.meta.url))) }))]));
const receiptPath = step => path.join(out, 'steps', `${step}.json`);
const done = (step, v) => { if (!existsSync(receiptPath(step))) return null;
  const value = JSON.parse(readFileSync(receiptPath(step), 'utf8'));
  if (value.identity !== identities[v]) throw new Error(`Checkpoint identity mismatch for ${step}; use a new run directory rather than mixing inputs or replaying completed work.`);
  return value; };

// CDP observer of the Gold offscreen document: stage-timing console records, console errors/warnings, exceptions and
// logpoints on the statements that commit a finished timing / draft-text result (0.4.1: `timings.set(r.taskId, r)`;
// 0.4.2: `rememberResult(timings|draftTexts, x.taskId, r)`), each reporting a compact summary of the actual result.
const SUMMARY = `(function(r, kind){ var m = r.models || {}, ex = m.execution || {}; return JSON.stringify({ kind: kind, taskId: r.taskId,
  release: m.release, pipelineModels: m.e2e && { llm: m.e2e.llm, architecture: m.e2e.architecture },
  execution: { provider: ex.provider, shaderF16: ex.shaderF16, observedNeuralCpuFallback: ex.observedNeuralCpuFallback,
    stageTimingsMs: ex.stageTimingsMs, textDecoder: ex.textDecoder, adapter: ex.adapter,
    audioInputs: ex.audioInputs && ex.audioInputs.map(function(a){ return { lane: a.lane, decoder: a.decoder, decodedSampleRate: a.decodedSampleRate }; }) },
  tracks: r.tracks.map(function(t){ var segs = t.e2e ? t.e2e.segments : [], chunks = [].concat.apply([], segs.map(function(s){ return s.chunks; }));
    var pieces = [].concat.apply([], chunks.map(function(c){ return c.pieces || []; }));
    return { lane: t.lane, tokens: t.tokens.length, segments: t.segments.length, pipeline: t.e2e && t.e2e.pipeline, e2eSegments: segs.length,
      chunks: chunks.length, textChunks: chunks.filter(function(c){ return typeof c.text === 'string' && c.text.trim(); }).length,
      uniform: chunks.filter(function(c){ return c.alignment === 'uniform'; }).length,
      approximateUnits: chunks.reduce(function(n, c){ return n + (c.approximateUnits ? c.approximateUnits.length : 0); }, 0),
      pieces: pieces.length, generatedTokens: pieces.reduce(function(n, p){ return n + p.generatedTokens; }, 0),
      lengthStopped: pieces.filter(function(p){ return p.stoppedBy === 'length'; }).length,
      firstTokens: t.tokens.slice(0, 3), lastToken: t.tokens[t.tokens.length - 1],
      semanticTracks: { tokens: t.tokens, segments: t.segments, e2e: t.e2e }, sampleText: chunks.slice(0, 2).map(function(c){ return c.text; }) }; }) }); })`;
async function observeOffscreen(cdpURL, extensionId, sink) {
  const version = await (await fetch(`${cdpURL}/json/version`)).json(), socket = new WebSocket(version.webSocketDebuggerUrl);
  const pending = new Map(), sessions = new Set(), attached = new Set(); let next = 0, failure = null;
  await new Promise((resolve, reject) => { socket.addEventListener('open', resolve, { once: true }); socket.addEventListener('error', reject, { once: true }); });
  const send = (method, params = {}, sessionId) => new Promise((resolve, reject) => {
    const id = ++next; pending.set(id, { resolve, reject }); socket.send(JSON.stringify({ id, method, params, ...(sessionId ? { sessionId } : {}) })); });
  const binding = '__goldE2EReceipt';
  const attach = async info => {
    if (attached.has(info.targetId) || !info.url.startsWith(`chrome-extension://${extensionId}/offscreen.html`)) return;
    attached.add(info.targetId);
    const { sessionId } = await send('Target.attachToTarget', { targetId: info.targetId, flatten: true });
    sessions.add(sessionId);
    await send('Runtime.addBinding', { name: binding }, sessionId); await send('Runtime.enable', {}, sessionId); await send('Debugger.enable', {}, sessionId);
    sink({ type: 'offscreen-attached', targetId: info.targetId });
  };
  const describe = async (arg, sessionId) => {
    if (arg.objectId) { try { const { result } = await send('Runtime.callFunctionOn', { objectId: arg.objectId,
      functionDeclaration: 'function(){ try { return JSON.stringify(this); } catch (e) { return String(this); } }', returnByValue: true }, sessionId);
      return result.value; } catch { /* released object */ } }
    return arg.value !== undefined ? String(arg.value) : arg.description ?? '';
  };
  socket.addEventListener('message', message => {
    const value = JSON.parse(String(message.data));
    if (value.id) { const wait = pending.get(value.id); pending.delete(value.id); if (wait) value.error ? wait.reject(new Error(value.error.message)) : wait.resolve(value.result); return; }
    if (['Target.targetCreated', 'Target.targetInfoChanged'].includes(value.method)) void attach(value.params.targetInfo).catch(error => { failure = error; });
    if (!sessions.has(value.sessionId)) return;
    if (value.method === 'Runtime.bindingCalled' && value.params.name === binding) {
      const payload = JSON.parse(value.params.payload);
      sink({ type: payload.kind === 'progress' ? 'progress' : 'result', at: Date.now(), ...payload });
    }
    if (value.method === 'Runtime.consoleAPICalled') {
      const { type, args: callArgs, timestamp } = value.params;
      const head = callArgs[0]?.value;
      if (head === 'Local inference stage timings (ms)') {
        void describe(callArgs[1], value.sessionId).then(text => sink({ type: 'stage-timings', at: Date.now(), timestamp, ...JSON.parse(text) }))
          .catch(error => sink({ type: 'observer-error', message: error.message }));
      } else if (type === 'error' || type === 'warning' || type === 'assert') {
        void Promise.all(callArgs.map(arg => describe(arg, value.sessionId))).then(parts => sink({ type: `console-${type}`, at: Date.now(), text: parts.join(' ').slice(0, 4000) }));
      }
    }
    if (value.method === 'Runtime.exceptionThrown') sink({ type: 'exception', at: Date.now(),
      text: (value.params.exceptionDetails.exception?.description ?? value.params.exceptionDetails.text ?? '').slice(0, 4000) });
    if (value.method === 'Debugger.scriptParsed' && /\/dist\/offscreen\/local-model-host\.js/.test(value.params.url)) {
      void (async () => {
        const { scriptSource: source } = await send('Debugger.getScriptSource', { scriptId: value.params.scriptId }, value.sessionId);
        const anchors = [...source.matchAll(/(?:timings\.set\(|rememberResult\((timings|draftTexts), )[\w$]+\.taskId, ([\w$]+)\);/gu)];
        if (!anchors.length || anchors.length > 2) throw new Error(`Offscreen result-commit anchors: ${anchors.length}`);
        for (const anchor of anchors) {
          const kind = anchor[1] === 'draftTexts' ? 'draftText' : 'timing', lineNumber = source.slice(0, anchor.index).split('\n').length - 1;
          const condition = `(globalThis[${JSON.stringify(binding)}](${SUMMARY}(${anchor[2]}, ${JSON.stringify(kind)})), false)`;
          await send('Debugger.setBreakpoint', { location: { scriptId: value.params.scriptId, lineNumber,
            columnNumber: source.split('\n')[lineNumber].indexOf(anchor[0]) }, condition }, value.sessionId);
        }
        const progressAnchors = [...source.matchAll(/void Promise\.resolve\([\w$]+\.onProgress\?\.\(message\(([\w$]+)\)\)\)/gu)];
        if (progressAnchors.length !== 1) throw new Error(`Offscreen progress anchors: ${progressAnchors.length}`);
        const progressAnchor = progressAnchors[0], progressLine = source.slice(0, progressAnchor.index).split('\n').length - 1;
        const progressCondition = `(globalThis[${JSON.stringify(binding)}](JSON.stringify({kind:"progress",progress:${progressAnchor[1]},observedAtMs:performance.now()})),false)`;
        await send('Debugger.setBreakpoint', { location: { scriptId: value.params.scriptId, lineNumber: progressLine,
          columnNumber: source.split('\n')[progressLine].indexOf(progressAnchor[0]) }, condition: progressCondition }, value.sessionId);
        sink({ type: 'offscreen-observer-ready', anchors: anchors.map(anchor => anchor[0]) });
      })().catch(error => { failure = error; });
    }
  });
  await send('Target.setDiscoverTargets', { discover: true });
  for (const info of (await send('Target.getTargets')).targetInfos) await attach(info);
  return { assertHealthy() { if (failure) throw failure; }, close() { socket.close(); } };
}

// Helper 1.0.317's startup gate (waits for timestamps) is off so every arm clicks Gold Draft under the night-run flow.
const helperSettings = { editorMode: 'native', features: { audioEnhancement: false }, zipEnhancer: { autoGenerate: false },
  startupCheck: { enabled: false, waitForTimestamps: false, waitForDenoising: false } };
async function openSurface(v) {
  const surface = await createAppliedNativeSurface({ workspace, labDir: path.join(out, `lab-${v}`), persistentLab: true, skipInitialReset: true,
    goldDirectory: BUILDS[v], helperDirectory: HELPER, headed: args.get('headed') === 'true', speechFixtures: SPEECH,
    modelSupplier: { baseUrl: SUPPLIER, files: [...manifest.files.map(file => file.path), 'sample-russian-15s.wav'] }, settings: helperSettings });
  event({ type: 'surface-open', gold: surface.evidence.gold, helper: surface.evidence.extension, cdpURL: surface.evidence.cdpURL });
  return surface;
}

async function waitOptionsStatus(options, label, predicate, timeoutMs) {
  const begin = Date.now(); let previous = null, lastProgress = 0;
  for (;;) {
    const text = (await options.locator('[data-role="local-model-status"]').textContent()) ?? '';
    if (text !== previous) { previous = text; event({ type: 'options-status', label, text: text.slice(0, 600) }); }
    if (Date.now() - lastProgress > 5000) {
      lastProgress = Date.now();
      const stored = await options.evaluate(async () => (await chrome.storage.local.get('babel_gold_local_model_bundle_status')).babel_gold_local_model_bundle_status ?? null);
      state.inFlight = { label, servedBytes, totalBytes: manifest.totalBytes, ...(stored ? { state: stored.state, completedBytes: stored.completedBytes, currentPath: stored.currentPath } : {}) };
      event({ type: 'options-progress', ...state.inFlight });
    }
    if (predicate(text)) return text;
    if (await options.locator('[data-role="local-model-status"][role="alert"]').count()) throw new Error(`${label}: ${text}`);
    if (Date.now() - begin > timeoutMs) throw new Error(`${label} timed out after ${timeoutMs / 1000}s: ${text}`);
    await sleep(1000);
  }
}

async function setupStep(step, v) {
  const surface = await openSurface(v), records = [];
  try {
    const observer = await observeOffscreen(surface.evidence.cdpURL, surface.babel.extensionIds.gold, value => { records.push(value); if (value.type !== 'result') event({ type: `offscreen-${value.type}`, ...value }); });
    const options = await surface.babel.options('gold');
    options.setDefaultTimeout(60000);
    await options.locator('#executionLocation').selectOption('local');
    state.unit = 'install'; state.phase = 'download'; admit('install');
    const installBegin = Date.now();
    await options.locator('[data-role="local-model-download"]').click();
    const installText = await waitOptionsStatus(options, 'install', text => /Download complete|Models ready/.test(text), LIMITS.install);
    const installSeconds = (Date.now() - installBegin) / 1000;
    state.unit = 'sample-test'; state.phase = 'sample'; admit('sample-test');
    const sampleBegin = Date.now();
    await options.locator('[data-role="local-model-supplied-test"]').click();
    const sampleText = await waitOptionsStatus(options, 'sample-test', text => /Test (?:passed|failed)/.test(text), LIMITS.sample);
    const sampleSeconds = (Date.now() - sampleBegin) / 1000;
    await options.screenshot({ path: path.join(out, `${step}-options.png`), fullPage: true });
    observer.assertHealthy(); observer.close();
    if (!/Test passed/.test(sampleText)) throw new Error(`Options sample test did not pass: ${sampleText}`);
    const stored = await options.evaluate(async () => (await chrome.storage.local.get(null)));
    const modelStatus = Object.fromEntries(Object.entries(stored).filter(([key]) => /local_model/.test(key)));
    return { installSeconds, installText, servedBytes, sampleSeconds, sampleText, modelStatus,
      offscreen: records.filter(item => item.type !== 'offscreen-attached'), gpuPeakMiB: gpuPeak(step), screenshot: `${step}-options.png` };
  } finally { await surface.close().catch(error => event({ type: 'teardown-failed', message: error.message })); }
}

const FIXED_TIME = '2026-01-01T00:00:00.000Z';
function taskIdFor(seed) {
  const hex = sha(seed);
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-4${hex.slice(13, 16)}-8${hex.slice(17, 20)}-${hex.slice(20, 32)}`;
}
async function draftUnit(surface, step, v, unit, observerRecords) {
  const page = surface.page, taskId = taskIdFor(`${step}-${unit}`);
  const annotations = speechManifest.annotations.map(row => ({ ...row, id: `${unit}-${row.id}`, reviewActionId: taskId, type: 'transcription',
    intensity: null, metadata: { source: 'explicit-local-speech-fixture', lowConfidenceResolved: true }, createdAt: FIXED_TIME, updatedAt: FIXED_TIME }));
  const firstRecord = observerRecords.length;
  const navBegin = Date.now();
  const scenario = await surface.babel.reset('baseline', { audio: { fixture: 'speech' }, action: { actionId: taskId, reviewActionId: taskId, annotations } });
  const navReady = Date.now();
  const snapshot = () => page.evaluate(() => window.__BABEL_E2E__.snapshot());
  for (const begin = Date.now(); !(await snapshot()).audio.ready;) { if (Date.now() - begin > 120000) throw new Error('waveforms not ready'); await sleep(250); }
  const audioReady = Date.now();
  const gate = page.getByRole('button', { name: 'Continue anyway', exact: true });
  for (const until = Date.now() + 8000; Date.now() < until && !(await gate.isVisible());) await sleep(250);
  if (await gate.isVisible()) { event({ type: 'helper-startup-gate', action: 'continue anyway' }); await gate.click(); }
  const wand = page.locator('#babel-gold-drafting-magic-button');
  await wand.waitFor({ state: 'visible', timeout: 60000 });
  const clickAt = Date.now();
  await wand.click();
  state.phase = 'drafting';
  const transitions = []; let last = null;
  for (;;) {
    const status = await page.evaluate(() => { const node = document.querySelector('#babel-gold-drafting-overlay .bgd-status');
      const button = document.querySelector('#babel-gold-drafting-magic-button');
      const timing = document.querySelector('.bgd-timing-hover-panel');
      return { text: node?.textContent ?? '', error: node?.dataset.error === 'true', button: button?.getAttribute('aria-label') ?? '', timing: timing?.textContent?.slice(0, 200) ?? '' }; });
    const key = `${status.text}|${status.button}|${status.error}`;
    if (key !== last) { last = key; const entry = { msFromClick: Date.now() - clickAt, ...status }; transitions.push(entry); state.inFlight = entry; event({ type: 'overlay', ...entry }); }
    if (status.error) throw Object.assign(new Error(`Gold Draft failed: ${status.text}`), { transitions });
    if (/Draft ready: \d+ segments/.test(status.text)) break;
    if (Date.now() - clickAt > LIMITS.draft) throw new Error('Gold Draft timed out');
    await sleep(250);
  }
  const readyAt = Date.now();
  // Wait on captured completion, not a fixed trailing delay.
  for (const deadline = Date.now() + 5000; !observerRecords.slice(firstRecord).some(item => item.type === 'result' && item.kind === 'draftText');) { if (Date.now() >= deadline) throw new Error('Missing draft-text completion receipt'); await sleep(50); }
  await page.screenshot({ path: path.join(out, `${step}-${unit}-overlay.png`), fullPage: true });
  const overlay = page.locator('#babel-gold-drafting-overlay');
  if (await overlay.isVisible()) await overlay.getByRole('button', { name: 'Close', exact: true }).click();
  const final = await snapshot(), drafted = final.annotations.filter(row => row.type === 'transcription');
  const ownRecords = observerRecords.slice(firstRecord);
  const rows = drafted.map(row => ({ id: row.id, lane: row.processedRecordingId, start: row.startTimeInSeconds, end: row.endTimeInSeconds, text: row.content }));
  const durations = rows.map(row => row.end - row.start);
  const draftedSummary = { rows: rows.length, lanes: Object.fromEntries([...new Set(rows.map(row => row.lane))].map(lane => [lane, rows.filter(row => row.lane === lane).length])),
    replacedOriginal: rows.every(row => !annotations.some(original => original.id === row.id)),
    emptyText: rows.filter(row => !row.text?.trim()).length, invalidTimes: rows.filter(row => !(row.end > row.start && row.start >= 0)).length,
    maxRowSeconds: Math.max(...durations), meanRowSeconds: durations.reduce((a, b) => a + b, 0) / Math.max(1, durations.length),
    words: rows.reduce((n, row) => n + (row.text?.split(/\s+/).filter(Boolean).length ?? 0), 0) };
  const errorsText = [...ownRecords.filter(item => /^console-|exception/.test(item.type)).map(item => item.text), ...transitions.map(item => item.text)].join('\n');
  return { taskId, scenarioActionId: scenario.action.actionId, navToReadyMs: readyAt - navReady, audioReadyToReadyMs: readyAt - audioReady,
    clickToReadyMs: readyAt - clickAt, navMs: navReady - navBegin, transitions, finalStatus: transitions.at(-1)?.text,
    stagePasses: ownRecords.filter(item => item.type === 'stage-timings').map(item => ({ msFromClick: item.at - clickAt, taskId: item.taskId, stageTimingsMs: item.stageTimingsMs })),
    results: ownRecords.filter(item => item.type === 'result').map(item => ({ msFromClick: item.at - clickAt, ...item })),
    offscreenErrors: ownRecords.filter(item => /^console-(error|assert)|exception/.test(item.type)),
    offscreenWarnings: ownRecords.filter(item => item.type === 'console-warning').slice(0, 20),
    invalidDecodeRecord: /Invalid e2e decode record/.test(errorsText), drafted: draftedSummary, rows,
    gpuPeakMiB: gpuPeak(step, unit), screenshot: `${step}-${unit}-overlay.png` };
}

async function benchStep(step, v) {
  const surface = await openSurface(v), records = [];
  try {
    const observer = await observeOffscreen(surface.evidence.cdpURL, surface.babel.extensionIds.gold, value => {
      records.push(value);
      if (value.type === 'stage-timings') event({ type: 'stage-timings', taskId: value.taskId, stageTimingsMs: value.stageTimingsMs });
      else if (value.type === 'progress') {
        const progress = value.progress, elapsed = (value.observedAtMs - progress.phaseStartedAtMs) / 1000;
        const throughput = elapsed > 0 ? progress.completed / elapsed : null;
        state.innerProgress = { ...progress, elapsedSeconds: Number.isFinite(elapsed) ? elapsed : null, throughput,
          totalKind: progress.unit === 'generated tokens' ? 'generation-cap' : 'reported-total',
          etaSeconds: progress.unit !== 'generated tokens' && throughput > 0 && progress.total > 0
            ? Math.max(0, progress.total - progress.completed) / throughput : null };
        event({ type: 'inference-progress', progress: state.innerProgress });
      }
      else if (value.type === 'result') event({ type: 'offscreen-result', kind: value.kind, taskId: value.taskId, fallback: value.execution?.observedNeuralCpuFallback,
        tracks: value.tracks?.map(track => ({ lane: track.lane, tokens: track.tokens, segments: track.segments, pipeline: track.pipeline, textChunks: track.textChunks })) });
      else event({ type: `offscreen-${value.type}`, ...value });
    });
    const units = {};
    for (const unit of ['cold', 'warm']) {
      state.unit = unit; state.phase = 'navigate'; admit(`${step}/${unit}`);
      units[unit] = await draftUnit(surface, step, v, unit, records);
      observer.assertHealthy();
      atomic(path.join('unit-receipts', `${step}-${unit}.json`), { identity: identities[v], step, unit, result: units[unit] });
      event({ type: 'unit-completed', clickToReadyMs: units[unit].clickToReadyMs, navToReadyMs: units[unit].navToReadyMs, rows: units[unit].drafted.rows,
        invalidDecodeRecord: units[unit].invalidDecodeRecord, passes: units[unit].stagePasses.length });
    }
    observer.close();
    return { units, nativeEvents: surface.events.slice(0, 200) };
  } finally { await surface.close().catch(error => event({ type: 'teardown-failed', message: error.message })); }
}

let exitCode = 1;
try {
  if (stopRequested()) throw Object.assign(new Error('STOP present at start; remove it to resume'), { stop: true });
  state.status = 'running';
  event({ type: 'start', steps: selected, identities, builds: BUILDS, bundle: BUNDLE, speech: SPEECH, freeMemGiB: freemem() / 2 ** 30 });
  await new Promise((resolve, reject) => { supplier.once('error', reject); supplier.listen(PORT, '127.0.0.1', resolve); });
  for (const [index, step] of selected.entries()) {
    const v = step.slice(-3);
    state.step = step; state.stepIndex = index + 1; state.unit = null; state.phase = 'starting'; state.inFlight = null;
    if (done(step, v)) { state.completedSteps++; event({ type: 'step-reused' }); continue; }
    if (step.startsWith('r') && !done(`setup-${v}`, v)) throw new Error(`${step} requires a completed setup-${v}`);
    admit(step);
    if (freemem() < 4 * 2 ** 30) throw new Error(`Only ${(freemem() / 2 ** 30).toFixed(1)} GiB RAM free; need 4 GiB before a model step`);
    const begin = Date.now();
    event({ type: 'step-start', version: v });
    const value = step.startsWith('setup') ? await setupStep(step, v) : await benchStep(step, v);
    atomic(path.join('steps', `${step}.json`), { identity: identities[v], step, version: v, seconds: (Date.now() - begin) / 1000, at: new Date().toISOString(), ...value });
    state.completedSteps++;
    event({ type: 'step-completed', seconds: (Date.now() - begin) / 1000 });
  }
  state.status = 'completed'; state.step = null; state.unit = null; exitCode = 0;
} catch (error) {
  exitCode = error.stop ? 75 : 1; state.status = error.stop ? 'stopped' : 'failed';
  atomic(`failure-${started}.json`, { message: error.message, stack: error.stack, step: state.step, unit: state.unit, transitions: error.transitions });
  event({ type: state.status, message: error.message });
} finally {
  clearInterval(heartbeat); clearInterval(gpuTimer);
  supplier.close();
  event({ type: 'terminal', status: state.status, exitCode, completedSteps: state.completedSteps, totalSteps: state.totalSteps });
  atomic('exit.json', { at: new Date().toISOString(), status: state.status, exitCode, completedSteps: state.completedSteps, totalSteps: state.totalSteps,
    session: process.env.PSMUX_SESSION_NAME });
  process.exit(exitCode);
}
