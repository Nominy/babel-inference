#!/usr/bin/env node
// Dev-only LFM3 decoder parity harness (not shipped): stock decoder_q4f16 greedy ids from native onnxruntime (Python)
// vs @nominy/babel-lfm3/runtime on ORT Web 1.30 WebGPU in headed Chromium, on fixed audio_features:
// pseudo-random clips (stress, incl. a > 1024-token prompt) and real speech embeddings from the stock LFM3 audio encoder.
// Native references: CUDA EP full-prompt prefill (primary), CPU EP, and CUDA EP with the browser's 1024-token chunks,
// so browser-vs-native disagreement can be read against native-vs-native disagreement on the same inputs.
//
// node bench/lfm3-parity/run-lfm3-parity.mjs --run-dir DIR --stock-dir DIR --assets-dir DIR [--smoke]
//   [--python EXE] [--lfm3-python EXE] [--lfm3-cwd DIR (or set BABEL_EXPERIMENT)]
//
// Run dir: console.log (timestamped), events.jsonl (append-only), status.json (atomic; stage, clip i/N, tokens n/max,
// rates, ETA, heartbeat), features/, reference*/ref-<clip>.json, browser/browser-<clip>.json, report.json, report.md.
// Graceful stop: create <run-dir>/STOP. Python checks it every decode step, the page every token (1 s poll) and before
// each clip, the harness between stages; the clip in flight is discarded (restart boundary = one clip, seconds),
// completed clips stay saved. Resume: rerun the same command; clips whose saved result is bound to identical
// model/assets/features (and page bundle for the browser) are skipped. Remove STOP before resuming.
import { existsSync } from 'node:fs';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { parseArgs } from 'node:util';
import { bundlePage, openRun, readJson, runPage, runPython, sha256File, stoppedError, writeJsonAtomic } from './run-common.mjs';

const { values: args } = parseArgs({ options: {
  'run-dir': { type: 'string' }, smoke: { type: 'boolean', default: false },
  'stock-dir': { type: 'string' },
  'assets-dir': { type: 'string' },
  python: { type: 'string', default: 'python' },
  'lfm3-python': { type: 'string' },
  'lfm3-cwd': { type: 'string' },
  'gpu-mem-gib': { type: 'string', default: '6' }
} });
if (!args['run-dir']) throw new Error('--run-dir is required');
const runDir = path.resolve(args['run-dir']);
const references = [  // [stage/dir, provider, prefill chunk (0 = whole prompt)]; the first is the primary reference
  ['reference', 'cuda', 0], ['reference-cpu', 'cpu', 0], ['reference-chunked', 'cuda', 1024]];
const dirs = { features: path.join(runDir, 'features'), browser: path.join(runDir, 'browser'), page: path.join(runDir, 'page'),
  ...Object.fromEntries(references.map(([name]) => [name, path.join(runDir, name)])) };
const stock = args['stock-dir'];
const assets = args['assets-dir'] ?? process.env.BABEL_LFM3_ASSETS;
const experiment = args['lfm3-cwd'] ?? process.env.BABEL_EXPERIMENT;
const missing = [
  [stock && path.resolve(stock, 'onnx/decoder_q4f16.onnx'), '--stock-dir (stock decoder)'],
  [assets && path.resolve(assets, 'lfm3-text.json'), '--assets-dir (LFM3 text assets)'],
  ...(existsSync(path.join(dirs.features, 'manifest-real.json')) ? [] :
    [[experiment && path.resolve(experiment, 'data/lfm3-x3-v1/validation.jsonl'), '--lfm3-cwd or BABEL_EXPERIMENT (validation corpus)']]),
].filter(([file]) => !file || !existsSync(file)).map(([, label]) => label);
if (missing.length) {
  console.error(`Skipping LFM3 decoder parity benchmark: missing local inputs: ${missing.join(', ')}`);
  process.exit(0);
}
const stockDir = path.resolve(stock), assetsDir = path.resolve(assets);
const modelPath = path.join(stockDir, 'onnx/decoder_q4f16.onnx');
const assetsPath = path.join(assetsDir, 'lfm3-text.json');
const run = await openRun({ runDir, smoke: args.smoke });
for (const dir of Object.values(dirs)) await mkdir(dir, { recursive: true });
const { log, record, stage } = run;
const python = (argv, options = {}) => runPython(run, 'lfm3_parity_reference.py', argv, { python: args.python, ...options });

try {
  const features = await stage('features', async () => {
    const smoke = args.smoke ? ['--smoke'] : [];
    if (!existsSync(path.join(dirs.features, 'manifest-synthetic.json'))) {
      const code = await python(['features', '--out-dir', dirs.features, ...smoke]);
      if (code !== 0) throw new Error(`features exited ${code}`);
    }
    if (!existsSync(path.join(dirs.features, 'manifest-real.json'))) {
      // CPU only (fp32 audio encoder + projector of the stock HF model): no GPU contention.
      const code = await python(['real-features', '--assets', assetsPath, '--out-dir', dirs.features, ...smoke],
        { python: args['lfm3-python'] ?? args.python, cwd: path.resolve(experiment), env: { CUDA_VISIBLE_DEVICES: '' } });
      if (code !== 0) throw new Error(`real-features exited ${code}`);
    }
    const [synthetic, real] = await Promise.all(['manifest-synthetic.json', 'manifest-real.json'].map(name => readJson(path.join(dirs.features, name))));
    const manifest = { ...synthetic, clips: [...synthetic.clips, ...real.clips] };
    await writeJsonAtomic(path.join(dirs.features, 'manifest.json'), manifest);
    return manifest;
  });

  const native = {};
  for (const [name, provider, chunk] of references) {
    native[name] = await stage(name, async () => {
      const code = await python(['reference', '--assets', assetsPath, '--model', modelPath, '--features-dir', dirs.features,
        '--out-dir', dirs[name], '--stop-file', run.stopFile, '--provider', provider, '--gpu-mem-gib', args['gpu-mem-gib'],
        '--prefill-chunk', String(chunk)]);
      if (code === 3) throw stoppedError(`${name} stopped`);
      if (code !== 0) throw new Error(`${name} exited ${code}`);
      const identity = await readJson(path.join(dirs[name], 'model-identity.json'));
      return { model: identity.identity, clips: Object.fromEntries(await Promise.all(features.clips.map(async clip =>
        [clip.name, await readJson(path.join(dirs[name], `ref-${clip.name}.json`))]))) };
    });
  }
  const reference = native.reference;

  const bundle = await stage('bundle', () => bundlePage(run, 'lfm3-parity-page.ts', path.join(dirs.page, 'page.js')));

  await stage('browser', async () => {
    const assetsSha256 = await sha256File(assetsPath);
    const identity = { model: reference.model, assetsSha256, bundleSha256: bundle.sha256 };
    const pending = [];
    for (const clip of features.clips) {
      const file = path.join(dirs.browser, `browser-${clip.name}.json`);
      if (existsSync(file)) {
        const saved = await readJson(file);
        if (JSON.stringify(saved.identity) === JSON.stringify(identity) && saved.featuresSha256 === clip.sha256 &&
            existsSync(path.join(dirs.browser, `logits0-${clip.name}.f32`))) {
          await record('clip-skip', { source: 'browser', clip: clip.name });
          continue;
        }
      }
      pending.push(clip);
    }
    if (pending.length === 0) return;
    const smallest = [...features.clips].sort((a, b) => a.rows - b.rows)[0];
    // Warm-up: the smallest clip at the minimum cap (16 tokens) compiles shaders before the timed clips.
    // The static-KV runtime needs a make_lfm3_capture_graph.py --static-kv graph (geometry as in text-decoder.json).
    const config = { clips: pending, warmup: { ...smallest, durationSeconds: 0 }, graph: '/model/onnx/decoder_q4f16.onnx',
      externalData: [{ path: 'decoder_q4f16.onnx_data', url: '/model/onnx/decoder_q4f16.onnx_data' }],
      staticKv: { maxPositions: 4096, localWindow: 256 } };
    const clipName = url => {
      const name = url.searchParams.get('clip') ?? '';
      if (!features.clips.some(clip => clip.name === name)) throw new Error(`unknown clip ${name}`);
      return name;
    };
    await runPage(run, { bundle, config,
      routes: { '/model/': stockDir, '/assets/': assetsDir, '/features/': dirs.features },
      posts: {
        '/logits': (url, body) => writeFile(path.join(dirs.browser, `logits0-${clipName(url)}.f32`), body),
        '/result': async (_url, body) => {
          const result = JSON.parse(body.toString('utf8'));
          await writeJsonAtomic(path.join(dirs.browser, `browser-${result.clip}.json`), { schema: 'babel-lfm3-parity-browser-v2', identity, ...result });
          await log(`[web] clip-done ${result.clip}: ${result.ids.length} tokens, ${result.stoppedBy}, prefill ${Math.round(result.timings.prefillMs)} ms, ` +
            `decode ${(result.timings.decodeRuns / (result.timings.decodeMs / 1000)).toFixed(1)} tok/s`);
          await record('clip-done', { source: 'browser', clip: result.clip, tokens: result.ids.length, stoppedBy: result.stoppedBy, timings: result.timings });
        }
      } });
  });

  await stage('compare', async () => {
    const browserMeta = (await readFile(path.join(runDir, 'events.jsonl'), 'utf8')).trim().split('\n').map(line => JSON.parse(line))
      .filter(event => event.source === 'browser' && ['page-start', 'session', 'warmup'].includes(event.type));
    const last = type => browserMeta.filter(event => event.type === type).at(-1) ?? null;
    /** First position where two greedy runs differ; a shared prefix with a different stop/length diverges at its end. */
    const compare = (a, b) => {
      const shared = Math.min(a.ids.length, b.ids.length);
      let divergence = -1;
      for (let i = 0; i < shared; i++) if (a.ids[i] !== b.ids[i]) { divergence = i; break; }
      if (divergence < 0 && (a.ids.length !== b.ids.length || a.stopId !== b.stopId)) divergence = shared;
      const matchedPrefix = divergence < 0 ? a.ids.length : divergence;
      return { exactMatch: divergence < 0, firstDivergence: divergence < 0 ? null : divergence, matchedPrefix,
        agreement: +(matchedPrefix / Math.max(a.ids.length, b.ids.length, 1)).toFixed(4) };
    };
    const pairs = [['browser', 'reference'], ['browser', 'reference-cpu'], ['browser', 'reference-chunked'],
      ['reference', 'reference-cpu'], ['reference', 'reference-chunked']];
    const suppressedIds = new Set((await readJson(assetsPath)).suppressIds);
    const readLogits = async file => new Float32Array(new Uint8Array(await readFile(file)).buffer);  // copy: Buffer offsets need not be 4-aligned
    const logits0 = { browser: {}, ...Object.fromEntries(Object.keys(native).map(name => [name, {}])) };
    for (const clip of features.clips) {
      logits0.browser[clip.name] = await readLogits(path.join(dirs.browser, `logits0-${clip.name}.f32`));
      for (const name of Object.keys(native)) logits0[name][clip.name] = await readLogits(path.join(dirs[name], `logits0-${clip.name}.f32`));
    }
    /** Step-0 raw logits of one run vs the primary reference over the selectable vocabulary. */
    const logitDifference = (a, b, suppressed) => {
      if (a.length !== b.length) throw new Error(`logit widths differ: ${a.length} vs ${b.length}`);
      let maxAbs = 0, sumAbs = 0, count = 0, topA = -1, topB = -1;
      for (let i = 0; i < a.length; i++) {
        if (suppressed.has(i)) continue;
        const diff = Math.abs(a[i] - b[i]);
        maxAbs = Math.max(maxAbs, diff); sumAbs += diff; count++;
        if (topA < 0 || a[i] > a[topA]) topA = i;
        if (topB < 0 || b[i] > b[topB]) topB = i;
      }
      return { maxAbs: +maxAbs.toFixed(4), meanAbs: +(sumAbs / count).toFixed(5), argmax: [topA, topB], diffAtReferenceArgmax: +(a[topB] - b[topB]).toFixed(4) };
    };
    const clips = [];
    for (const clip of features.clips) {
      const runs = { browser: await readJson(path.join(dirs.browser, `browser-${clip.name}.json`)),
        ...Object.fromEntries(Object.entries(native).map(([name, result]) => [name, result.clips[clip.name]])) };
      const ref = runs.reference, web = runs.browser;
      const primary = compare(web, ref);
      clips.push({ clip: clip.name, kind: clip.source ? 'real' : 'synthetic', rows: clip.rows, promptTokens: ref.promptTokens, maxNewTokens: ref.maxNewTokens,
        tokens: Object.fromEntries(Object.entries(runs).map(([name, item]) => [name, { count: item.ids.length, stoppedBy: item.stoppedBy }])),
        ...primary,
        pairs: Object.fromEntries(pairs.map(([a, b]) => [`${a}~${b}`, compare(runs[a], runs[b])])),
        referenceTop2GapAtDivergence: primary.exactMatch ? null : ref.top2Gaps[primary.firstDivergence] ?? null,
        browserTop2GapAtDivergence: primary.exactMatch ? null : web.top2Gaps[primary.firstDivergence] ?? null,
        referenceMinTop2GapBeforeDivergence: primary.matchedPrefix > 0 ? Math.min(...ref.top2Gaps.slice(0, primary.matchedPrefix)) : null,
        // Same context for every run at step 0: the logit error itself, independent of argmax ties.
        step0Logits: Object.fromEntries(['browser', 'reference-cpu', 'reference-chunked'].map(name => [`${name}~reference`,
          logitDifference(logits0[name][clip.name], logits0.reference[clip.name], suppressedIds)])),
        idsAtDivergence: primary.exactMatch ? null : { reference: ref.ids.slice(primary.firstDivergence, primary.firstDivergence + 5),
          browser: web.ids.slice(primary.firstDivergence, primary.firstDivergence + 5) },
        reference: { prefillMs: ref.timings.prefillMs, decodeMs: ref.timings.decodeMs },
        browser: { prefillMs: Math.round(web.timings.prefillMs), prefillRuns: web.timings.prefillRuns,
          firstTokenMs: web.timings.firstTokenMs && Math.round(web.timings.firstTokenMs),
          decodeMs: Math.round(web.timings.decodeMs), decodeRuns: web.timings.decodeRuns,
          decodeTokensPerSecond: web.timings.decodeRuns ? +(web.timings.decodeRuns / (web.timings.decodeMs / 1000)).toFixed(1) : null },
        browserText: web.text });
    }
    const report = { schema: 'babel-lfm3-parity-report-v2', createdAt: new Date().toISOString(), smoke: args.smoke, runDir,
      native: Object.fromEntries(Object.entries(native).map(([name, result]) => [name, Object.values(result.clips)[0]?.identity])),
      model: reference.model,
      browser: { adapter: last('page-start')?.adapter ?? null, session: last('session'), warmup: last('warmup'), bundleSha256: bundle.sha256 },
      clips, allExact: clips.every(clip => clip.exactMatch) };
    await writeJsonAtomic(path.join(runDir, 'report.json'), report);
    const cell = result => result.exactMatch ? 'exact' : `@${result.firstDivergence}`;
    const md = ['| clip | kind | rows | prompt | tokens web/cuda/cpu/cuda-chunked | web~cuda | web~cpu | web~chunked | cuda~cpu | cuda~chunked | top-2 gap at web~cuda divergence (cuda / web) | step-0 max abs logit diff vs cuda (web / cpu / chunked) | web prefill ms (runs) | web first token ms | web decode tok/s |',
      '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|',
      ...clips.map(c => `| ${c.clip} | ${c.kind} | ${c.rows} | ${c.promptTokens} | ` +
        `${['browser', 'reference', 'reference-cpu', 'reference-chunked'].map(name => `${c.tokens[name].count}${c.tokens[name].stoppedBy === 'length' ? 'L' : ''}`).join('/')} | ` +
        `${pairs.map(([a, b]) => cell(c.pairs[`${a}~${b}`])).join(' | ')} | ` +
        `${c.exactMatch ? '-' : `${c.referenceTop2GapAtDivergence?.toFixed(4)} / ${c.browserTop2GapAtDivergence?.toFixed(4)}`} | ` +
        `${['browser', 'reference-cpu', 'reference-chunked'].map(name => c.step0Logits[`${name}~reference`].maxAbs.toFixed(3)).join(' / ')} | ` +
        `${c.browser.prefillMs} (${c.browser.prefillRuns}) | ${c.browser.firstTokenMs ?? '-'} | ${c.browser.decodeTokensPerSecond ?? '-'} |`),
      '', 'Token counts exclude the stop id; L = stopped by the max-new-tokens cap. @n = first differing generated position.'];
    await writeFile(path.join(runDir, 'report.md'), `${md.join('\n')}\n`);
    await log(`report ${path.join(runDir, 'report.json')}\n${md.join('\n')}`);
  });
  await run.finish(null);
} catch (error) {
  await run.finish(error);
}
