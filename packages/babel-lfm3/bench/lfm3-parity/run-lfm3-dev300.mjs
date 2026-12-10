#!/usr/bin/env node
// Dev-only experiment-7 browser dev300 evaluation (not shipped): Python numpy log-mel features (lfm3_onnx_parity
// frontend) -> gigaam-connector.fp16.onnx on ORT Web 1.30 WebGPU -> @nominy/babel-lfm3/runtime with the exported
// merged decoder, in headed Chromium, one clip at a time; scored like lfm3_onnx_parity.py against PyTorch batch-1 and
// the CUDA ONNX run of the same precision.
//
// node bench/lfm3-parity/run-lfm3-dev300.mjs --run-dir DIR --main DIR --assets-dir DIR [--python EXE]
//   [--variants q8f16:browser,fp16:browser] precision:embeddings; embeddings = browser (WebGPU connector) | python (CUDA
//       connector rows, isolates the decoder). precision `<base>_acc<N>` = the base MatMulNBits graph with accuracy_level N
//       (graph copy in <run-dir>/graphs, original external data).
//   [--logits-clips 000,034,...] raw step-0 logits of these clips from the browser and from native ORT (CUDA, CPU)
//   [--limit N] [--smoke (5 clips; run dir must contain "smoke")]; set BABEL_EXPERIMENT to the corpus checkout.
//
// Run dir: console.log, events.jsonl, status.json (stage, clip i/N, tokens n/max, units done/total + ETA, GPU-process
// memory), exit.json; data/ (prep: manifest.jsonl, features/*.f16, embeddings/*.f32); <variant>/hypotheses.jsonl
// (one line per completed clip, bound to the variant identity), summary.json, shaders.json, logits0-*.f32;
// native-logits/<precision>-<ep>/; report.json, report.md (every variant directory with a summary).
// Graceful stop: create <run-dir>/STOP (prep checks between clips; the page aborts the clip in flight within ~1 s;
// completed clips stay). Resume: remove STOP, rerun the same command; recorded clips with the same identity are skipped.
import { createHash } from 'node:crypto';
import { existsSync } from 'node:fs';
import { appendFile, mkdir, readFile, readdir, stat, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { parseArgs } from 'node:util';
import { bundlePage, openRun, readJson, runPage, runPython, stoppedError, writeJsonAtomic } from './run-common.mjs';

const { values: args } = parseArgs({ options: {
  'run-dir': { type: 'string' }, smoke: { type: 'boolean', default: false }, limit: { type: 'string' },
  variants: { type: 'string', default: 'q8f16:browser' }, 'logits-clips': { type: 'string', default: '' },
  main: { type: 'string' }, 'assets-dir': { type: 'string' },
  python: { type: 'string', default: 'python' }
} });
if (!args['run-dir']) throw new Error('--run-dir is required');
const main = args.main ?? process.env.BABEL_LFM3_MAIN;
const assets = args['assets-dir'] ?? process.env.BABEL_LFM3_ASSETS;
const experiment = process.env.BABEL_EXPERIMENT;
const missing = [
  [main && path.resolve(main, 'reference/hypotheses.jsonl'), '--main (LFM3 model and references)'],
  [assets && path.resolve(assets, 'lfm3-text.json'), '--assets-dir (LFM3 text assets)'],
  [experiment && path.resolve(experiment, 'scripts/lfm3_onnx_parity.py'), 'BABEL_EXPERIMENT (corpus tools)'],
].filter(([file]) => !file || !existsSync(file)).map(([, label]) => label);
if (missing.length) {
  console.error(`Skipping LFM3 dev300 benchmark: missing local inputs: ${missing.join(', ')}`);
  process.exit(0);
}
const mainDir = path.resolve(main), assetsDir = path.resolve(assets);
const runDir = path.resolve(args['run-dir']);
const limit = args.smoke ? '5' : args.limit;
const onnxDir = path.join(mainDir, 'llm/exports/lfm3-eft-ONNX/onnx');
const graphDir = path.join(runDir, 'graphs');
const variants = args.variants.split(',').map(spec => {
  const [precision, embeddings = 'browser'] = spec.split(':');
  if (!['browser', 'python'].includes(embeddings)) throw new Error(`unknown embeddings source ${embeddings}`);
  const [, base, accuracy] = /^([a-z0-9]+)(?:_acc(\d))?$/.exec(precision) ?? [];
  if (!base) throw new Error(`bad precision ${precision}`);
  const graph = accuracy === undefined ? path.join(onnxDir, `decoder_${base}.onnx`) : path.join(graphDir, `decoder_${precision}.onnx`);
  return { precision, base, accuracy: accuracy === undefined ? null : Number(accuracy), graph, embeddings, name: `browser-${precision}-${embeddings}` };
});
const logitsClips = args['logits-clips'] ? args['logits-clips'].split(',') : [];
const dataDir = path.join(runDir, 'data');
const assetsPath = path.join(assetsDir, 'lfm3-text.json');
const run = await openRun({ runDir, smoke: args.smoke });
const { log, record, stage, status } = run;
const python = argv => runPython(run, 'lfm3_dev300.py', argv, { python: args.python, env: { BABEL_EXPERIMENT: path.resolve(experiment) } });
const readJsonl = async file => existsSync(file)
  ? (await readFile(file, 'utf8')).split('\n').flatMap(line => { try { return line ? [JSON.parse(line)] : []; } catch { return []; } }) : [];
const stamp = async file => { const info = await stat(file); return [path.basename(file), info.size, info.mtimeMs]; };
const readLogits = async file => new Float32Array(new Uint8Array(await readFile(file)).buffer);  // copy: Buffer offsets need not be 4-aligned

try {
  const clips = await stage('prep', async () => {
    const code = await python(['prep', '--out-dir', dataDir, '--main', mainDir, '--assets', assetsPath,
      '--stop-file', run.stopFile, ...(limit ? ['--limit', limit] : [])]);
    if (code === 3) throw stoppedError('prep stopped');
    if (code !== 0) throw new Error(`prep exited ${code}`);
    return (await readJsonl(path.join(dataDir, 'manifest.jsonl'))).sort((a, b) => a.index - b.index);
  });
  for (const name of logitsClips) if (!clips.some(clip => clip.name === name)) throw new Error(`--logits-clips: unknown clip ${name}`);

  const derived = variants.filter(variant => variant.accuracy !== null && !existsSync(variant.graph));
  if (derived.length) await stage('regraph', async () => {
    for (const variant of derived) {
      const code = await python(['regraph', '--graph', path.join(onnxDir, `decoder_${variant.base}.onnx`), '--out', variant.graph,
        '--accuracy-level', String(variant.accuracy)]);
      if (code !== 0) throw new Error(`regraph exited ${code}`);
    }
  });

  if (logitsClips.length) await stage('native-logits', async () => {
    for (const graph of [...new Set(variants.map(variant => variant.graph))]) {
      const precision = variants.find(variant => variant.graph === graph).precision;
      for (const provider of ['cuda', 'cpu']) {
        const out = path.join(runDir, 'native-logits', `${precision}-${provider}`);
        if (logitsClips.every(name => existsSync(path.join(out, `logits0-${name}.f32`)))) continue;
        const code = await python(['logits', '--graph', graph, '--data-dir', dataDir, '--assets', assetsPath, '--out-dir', out,
          '--provider', provider, '--clips', ...logitsClips]);
        if (code !== 0) await log(`native logits ${precision}/${provider} failed (exit ${code}); continuing without it`);
      }
    }
  });

  const bundle = await stage('bundle', () => bundlePage(run, 'lfm3-dev300-page.ts', path.join(runDir, 'page/page.js')));

  for (const variant of variants) {
    const dir = path.join(runDir, variant.name);
    await mkdir(dir, { recursive: true });
    await stage(variant.name, async () => {
      const dataFiles = (await readdir(onnxDir)).filter(name => name.startsWith(`decoder_${variant.base}.onnx_data`)).sort();
      if (dataFiles.length === 0) throw new Error(`no external data for decoder_${variant.base}.onnx`);
      const identity = { bundleSha256: bundle.sha256, embeddings: variant.embeddings,
        decoder: await Promise.all([variant.graph, ...dataFiles.map(name => path.join(onnxDir, name))].map(stamp)),
        connector: await stamp(path.join(mainDir, 'encoder/gigaam-connector.fp16.onnx')) };
      const identitySha256 = createHash('sha256').update(JSON.stringify(identity)).digest('hex');
      await writeJsonAtomic(path.join(dir, `identity-${identitySha256.slice(0, 12)}.json`), identity);
      const hypotheses = path.join(dir, 'hypotheses.jsonl');
      const done = new Set((await readJsonl(hypotheses)).filter(r => r.identitySha256 === identitySha256).map(r => r.clipId));
      const pending = clips.filter(clip => !done.has(clip.clipId));
      status.units = { variant: variant.name, done: done.size, total: clips.length, etaSeconds: null };
      await record('variant-start', { variant: variant.name, done: done.size, pending: pending.length });
      if (pending.length === 0) return;
      const pick = ({ clipId, name, duration, melFrames, audioTokens }) => ({ clipId, name, duration, melFrames, audioTokens });
      const graphUrl = variant.accuracy === null ? `/llm/${path.basename(variant.graph)}` : `/graphs/${path.basename(variant.graph)}`;
      const config = { variant: variant.name, embeddings: variant.embeddings, connector: '/encoder/gigaam-connector.fp16.onnx',
        // The static-KV runtime needs a make_lfm3_capture_graph.py --static-kv graph (geometry as in text-decoder.json).
        decoder: { graph: graphUrl, externalData: dataFiles.map(name => ({ path: name, url: `/llm/${name}` })), staticKv: { maxPositions: 4096, localWindow: 256 } },
        clips: pending.map(pick), warmup: pick(pending[0]), logitsClips };
      const started = Date.now();
      let fresh = 0;
      await runPage(run, { bundle, config, watchdogMs: 900_000,
        routes: { '/llm/': onnxDir, '/graphs/': graphDir, '/encoder/': path.join(mainDir, 'encoder'), '/assets/': assetsDir, '/data/': dataDir },
        posts: {
          '/logits': (url, body) => {
            const name = url.searchParams.get('clip') ?? '';
            if (!logitsClips.includes(name)) throw new Error(`unexpected logits clip ${name}`);
            return writeFile(path.join(dir, `logits0-${name}.f32`), body);
          },
          '/shaders': (_url, body) => writeFile(path.join(dir, 'shaders.json'), body),
          '/result': async (_url, body) => {
            const result = JSON.parse(body.toString('utf8'));
            await appendFile(hypotheses, `${JSON.stringify({ ...result, identitySha256 })}\n`);
            fresh++;
            const units = status.units;
            units.done++;
            units.etaSeconds = Math.round((Date.now() - started) / 1000 / fresh * (units.total - units.done));
            const t = result.timings;
            await log(`[web] ${units.done}/${units.total} ${result.clipId.slice(0, 13)} ${result.duration.toFixed(1)} s: connector ${Math.round(t.connectorMs)} ms, ` +
              `prefill ${Math.round(t.prefillMs)} ms, ${result.tokens} tok ${(t.decodeRuns / (t.decodeMs / 1000)).toFixed(1)} tok/s, ` +
              `emb maxAbs ${result.embedding.maxAbs.toFixed(4)} cos ${result.embedding.minRowCosine.toFixed(5)} | ${result.hypothesis.slice(0, 80)}`);
            await record('clip-done', { variant: variant.name, clipId: result.clipId, tokens: result.tokens, embedding: result.embedding, timings: t, units });
          }
        } });
    });
    await stage(`score-${variant.name}`, async () => {
      const code = await python(['score', '--variant-dir', dir, '--main', mainDir, '--precision', variant.base, ...(limit ? ['--limit', limit] : [])]);
      if (code !== 0) throw new Error(`score exited ${code}`);
    });
  }

  await stage('report', async () => {
    const events = await readJsonl(path.join(runDir, 'events.jsonl'));
    const suppressed = new Set((await readJson(assetsPath)).suppressIds);
    /** Raw step-0 logits vs a native reference over the selectable vocabulary. */
    const difference = (a, b) => {
      let maxAbs = 0, sumAbs = 0, count = 0, topA = -1, topB = -1;
      for (let i = 0; i < a.length; i++) {
        if (suppressed.has(i)) continue;
        const diff = Math.abs(a[i] - b[i]);
        maxAbs = Math.max(maxAbs, diff); sumAbs += diff; count++;
        if (topA < 0 || a[i] > a[topA]) topA = i;
        if (topB < 0 || b[i] > b[topB]) topB = i;
      }
      return { maxAbs: +maxAbs.toFixed(4), meanAbs: +(sumAbs / count).toFixed(5), argmaxAgrees: topA === topB };
    };
    const rows = [];
    for (const name of (await readdir(runDir)).filter(name => name.startsWith('browser-') && existsSync(path.join(runDir, name, 'summary.json'))).sort()) {
      const summary = await readJson(path.join(runDir, name, 'summary.json'));
      const peak = events.filter(event => event.type === 'gpu-memory' && event.stage === name).reduce((max, event) => Math.max(max, event.peakMiB ?? 0), 0);
      const precision = /^browser-(.+)-(?:browser|python)$/.exec(name)[1];
      const logits = {};
      for (const clip of logitsClips) {
        const cuda = path.join(runDir, 'native-logits', `${precision}-cuda`, `logits0-${clip}.f32`);
        const cpu = path.join(runDir, 'native-logits', `${precision}-cpu`, `logits0-${clip}.f32`);
        const web = path.join(runDir, name, `logits0-${clip}.f32`);
        if (!existsSync(cuda)) continue;
        const reference = await readLogits(cuda);
        logits[clip] = { browserVsCuda: existsSync(web) ? difference(await readLogits(web), reference) : null,
          cpuVsCuda: existsSync(cpu) ? difference(await readLogits(cpu), reference) : null };
      }
      rows.push({ name, summary, gpuProcessPeakMiB: peak || null, logits });
    }
    const pct = value => (100 * value).toFixed(1);
    const mean = values => values.length ? values.reduce((a, b) => a + b, 0) / values.length : null;
    const logitCell = (row, key) => {
      const items = Object.values(row.logits).map(item => item[key]).filter(Boolean);
      return items.length ? `${mean(items.map(item => item.meanAbs)).toFixed(4)} / ${Math.max(...items.map(item => item.maxAbs)).toFixed(3)} (${items.filter(item => item.argmaxAgrees).length}/${items.length})` : '-';
    };
    const md = ['| variant | clips | WER % | PyTorch WER % | Δ vs PyTorch (pts) | CUDA ONNX WER % | exact vs PyTorch % | exact vs CUDA ONNX % | (CUDA ONNX exact vs PyTorch %) | connector emb max abs / min cos vs CUDA | connector ms mean/median | prefill ms mean | decode tok/s | total ms per clip mean/p90 | RTF | GPU-process peak MiB | step-0 logits vs CUDA: browser mean/max (argmax agree) | CPU vs CUDA |',
      '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|',
      ...rows.map(row => { const s = row.summary; return `| ${row.name} | ${s.clips} | ${s.werPercent.toFixed(2)} | ${s.pytorchWerPercent.toFixed(2)} | ` +
        `${s.werDeltaVsPytorchPoints >= 0 ? '+' : ''}${s.werDeltaVsPytorchPoints.toFixed(2)} | ${s.cudaOnnxWerPercent.toFixed(2)} | ${pct(s.exactMatchVsPytorch)} | ` +
        `${pct(s.exactMatchVsCudaOnnx)} | ${pct(s.cudaOnnxExactMatchVsPytorch)} | ${s.embedding.maxAbs?.toFixed(4)} / ${s.embedding.minRowCosine?.toFixed(6)} | ` +
        `${s.timing.connectorMs ? `${s.timing.connectorMs.mean.toFixed(0)}/${s.timing.connectorMs.median.toFixed(0)}` : '-'} | ${s.timing.prefillMs.mean.toFixed(0)} | ` +
        `${s.timing.decodeTokensPerSecond.toFixed(1)} | ${s.timing.totalMsPerClip.mean.toFixed(0)}/${s.timing.totalMsPerClip.p90.toFixed(0)} | ${s.timing.realTimeFactor.toFixed(3)} | ` +
        `${row.gpuProcessPeakMiB ?? '-'} | ${logitCell(row, 'browserVsCuda')} | ${logitCell(row, 'cpuVsCuda')} |`; })];
    await writeJsonAtomic(path.join(runDir, 'report.json'), { schema: 'babel-lfm3-browser-dev300-v1', createdAt: new Date().toISOString(),
      main: mainDir, logitsClips, variants: rows });
    await writeFile(path.join(runDir, 'report.md'), `${md.join('\n')}\n`);
    await log(`report ${path.join(runDir, 'report.md')}\n${md.join('\n')}`);
  });
  await run.finish(null);
} catch (error) {
  await run.finish(error);
}
