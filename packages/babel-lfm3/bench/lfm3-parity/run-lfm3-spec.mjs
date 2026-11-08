#!/usr/bin/env node
// Dev-only browser bench of lossless speculative LFM3 decoding (not shipped): every row of a prepared validation set
// (babel_experiment/scripts/lfm3_spec_bench_prep.py) is decoded greedily and with CTC-drafted speculation on ORT 1.30
// WebGPU in headed Chromium; reports whether the outputs are identical and the decode speed per duration band.
//
// node bench/lfm3-parity/run-lfm3-spec.mjs --run-dir <dir> --data-dir <prep out> --decoder-dir <dir with graph + data>
//   [--decoder-graph decoder_q8f16.onnx] [--assets-dir <lfm3-text.json, lfm3-vocab.bin, lfm3-merges.bin>]
//   [--variant name] [--modes greedy,spec] [--max-draft 16] [--max-run 3] [--limit N]
//
// Run dir: console.log, events.jsonl, status.json (stage, rows done/total + ETA, current row tokens), exit.json,
// results.jsonl (one line per (row, mode), bound to the run identity), report.json, report.md.
// Graceful stop: create <run-dir>/STOP (the page aborts the row in flight within ~1 s; recorded rows stay).
// Resume: remove STOP, rerun the same command; recorded (row, mode) pairs with the same identity are skipped.
import { createHash } from 'node:crypto';
import { existsSync } from 'node:fs';
import { appendFile, readFile, readdir, stat, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { parseArgs } from 'node:util';
import { bundlePage, openRun, runPage, writeJsonAtomic } from './run-common.mjs';

const { values: args } = parseArgs({ options: {
  'run-dir': { type: 'string' }, 'data-dir': { type: 'string' }, 'decoder-dir': { type: 'string' },
  'decoder-graph': { type: 'string', default: 'decoder_q8f16.onnx' }, 'assets-dir': { type: 'string' },
  variant: { type: 'string', default: 'q8f16' }, modes: { type: 'string', default: 'greedy,spec' },
  'max-draft': { type: 'string', default: '16' }, 'max-run': { type: 'string', default: '3' }, limit: { type: 'string' },
  /** Row name: only measure run cost vs tokens fed (perfect drafts of k tokens) on that row. */
  'cost-curve': { type: 'string' }, ks: { type: 'string', default: '0,1,2,3,4,6,8,12,16,24' },
  /** Only the run-cost microbenchmark (tokens fed x same/growing shape) of the decoder. */
  'run-cost': { type: 'boolean', default: false },
  /** Only the graph-capture probe (lfm3-capture-page.ts): the static-KV graph under graph capture, teacher-forced
   * against reference.onnx in the decoder dir (the original graph), over a prefill of `prefill` tokens + `steps` steps. */
  capture: { type: 'boolean', default: false }, steps: { type: 'string', default: '64' }, prefill: { type: 'string', default: '600' },
  /** Static KV geometry of the decoder graph (make_lfm3_capture_graph.py --static-kv; text-decoder.json llm.staticKv). */
  'max-positions': { type: 'string', default: '4096' }, 'local-window': { type: 'string', default: '256' }
} });
for (const key of ['run-dir', 'data-dir', 'decoder-dir', 'assets-dir']) if (!args[key]) throw new Error(`--${key} is required`);
const staticKv = { maxPositions: Number(args['max-positions']), localWindow: Number(args['local-window']) };
const runDir = path.resolve(args['run-dir']), dataDir = path.resolve(args['data-dir']), decoderDir = path.resolve(args['decoder-dir']);
const modes = args.modes.split(',');
if (!modes.every(mode => mode === 'greedy' || mode === 'spec')) throw new Error('--modes: greedy and/or spec');
const run = await openRun({ runDir });
const { log, record, stage, status } = run;
const readJsonl = async file => existsSync(file)
  ? (await readFile(file, 'utf8')).split('\n').flatMap(line => { try { return line ? [JSON.parse(line)] : []; } catch { return []; } }) : [];
const stamp = async file => { const info = await stat(file); return [path.basename(file), info.size, info.mtimeMs]; };
const band = seconds => seconds < 2 ? '<2' : seconds < 20 ? '2-20' : seconds < 60 ? '20-60' : '>=60';

try {
  let rows = (await readJsonl(path.join(dataDir, 'manifest.jsonl'))).sort((a, b) => a.index - b.index);
  if (args.limit) rows = rows.slice(0, Number(args.limit));
  if (args['run-cost']) {
    await stage('run-cost', async () => {
      const page = await bundlePage(run, 'lfm3-runcost-page.ts', path.join(runDir, 'page/runcost.js'));
      const dataFiles = (await readdir(decoderDir)).filter(name => name.startsWith(`${args['decoder-graph']}_data`)).sort();
      const config = { variant: args.variant,
        decoder: { graph: `/decoder/${args['decoder-graph']}`, externalData: dataFiles.map(name => ({ path: name, url: `/decoder/${name}` })) } };
      await runPage(run, { bundle: page, config, watchdogMs: 900_000, routes: { '/decoder/': decoderDir },
        chromiumArgs: ['--enable-webgpu-developer-features'],
        posts: { '/runcost': async (_url, body) => {
          const result = JSON.parse(body.toString('utf8'));
          await writeJsonAtomic(path.join(runDir, 'runcost.json'), result);
          for (const [key, value] of Object.entries(result.kernels ?? {})) await log(`[run-cost] ${key}: ${JSON.stringify(value).slice(0, 600)}`);
        } } });
    });
    await run.finish();
    process.exit();
  }
  if (args.capture) {
    await stage('capture', async () => {
      const page = await bundlePage(run, 'lfm3-capture-page.ts', path.join(runDir, 'page/capture.js'));
      const dataFiles = (await readdir(decoderDir)).filter(name => name.startsWith(`${args['decoder-graph']}_data`)).sort();
      const config = { variant: args.variant, steps: Number(args.steps), prefill: Number(args.prefill),
        decoder: { graph: `/decoder/${args['decoder-graph']}`, externalData: dataFiles.map(name => ({ path: name, url: `/decoder/${name}` })) } };
      await runPage(run, { bundle: page, config, watchdogMs: 900_000, routes: { '/decoder/': decoderDir },
        posts: { '/capture': async (_url, body) => {
          const result = JSON.parse(body.toString('utf8'));
          await writeJsonAtomic(path.join(runDir, 'capture.json'), result);
          await log(`[capture] ${JSON.stringify(result)}`);
        } } });
    });
    await run.finish();
    process.exit();
  }
  const bundle = await stage('bundle', () => bundlePage(run, 'lfm3-spec-page.ts', path.join(runDir, 'page/page.js')));
  const results = path.join(runDir, 'results.jsonl');
  if (args['cost-curve']) {
    await stage('cost-curve', async () => {
      const row = rows.find(item => item.name === args['cost-curve']);
      if (!row) throw new Error(`--cost-curve: unknown row ${args['cost-curve']}`);
      const dataFiles = (await readdir(decoderDir)).filter(name => name.startsWith(`${args['decoder-graph']}_data`)).sort();
      const ks = args.ks.split(',').map(Number), curve = path.join(runDir, 'curve.jsonl');
      status.units = { done: 0, total: ks.length * 2 };
      const config = { variant: args.variant, rows: [], warmup: null, done: [], modes, maxDraftTokens: 1, maxRunTokens: 64,
        costCurve: { row, ks, repeats: 2 },
        decoder: { graph: `/decoder/${args['decoder-graph']}`, externalData: dataFiles.map(name => ({ path: name, url: `/decoder/${name}` })), staticKv } };
      await runPage(run, { bundle, config, watchdogMs: 900_000,
        routes: { '/decoder/': decoderDir, '/assets/': args['assets-dir'], '/data/': dataDir },
        posts: { '/curve': async (_url, body) => {
          const point = JSON.parse(body.toString('utf8'));
          await appendFile(curve, `${JSON.stringify({ ...point, variant: args.variant, row: row.name })}\n`);
          status.units.done++;
          const t = point.timings;
          await log(`[curve] k=${point.k} repeat ${point.repeat}: ${point.tokens} tok, ${t.decodeRuns} runs, ` +
            `${(t.decodeMs / Math.max(t.decodeRuns, 1)).toFixed(1)} ms/run, ${(point.tokens / (t.decodeMs / 1000)).toFixed(1)} tok/s, identical ${point.identical}`);
        } } });
    });
    await run.finish();
    process.exit();
  }
  await stage(`decode-${args.variant}`, async () => {
    const graph = path.join(decoderDir, args['decoder-graph']);
    const dataFiles = (await readdir(decoderDir)).filter(name => name.startsWith(`${args['decoder-graph']}_data`)).sort();
    if (!dataFiles.length) throw new Error(`no external data for ${graph}`);
    const identity = { bundleSha256: bundle.sha256, variant: args.variant, maxDraft: Number(args['max-draft']), maxRun: Number(args['max-run']),
      decoder: await Promise.all([graph, ...dataFiles.map(name => path.join(decoderDir, name))].map(stamp)),
      assets: await Promise.all(['lfm3-text.json', 'lfm3-vocab.bin', 'lfm3-merges.bin'].map(name => stamp(path.join(args['assets-dir'], name)))) };
    const identitySha256 = createHash('sha256').update(JSON.stringify(identity)).digest('hex');
    await writeJsonAtomic(path.join(runDir, `identity-${identitySha256.slice(0, 12)}.json`), identity);
    const done = new Set((await readJsonl(results)).filter(r => r.identitySha256 === identitySha256).map(r => `${r.clipId}|${r.mode}`));
    const total = rows.length * modes.length;
    status.units = { done: done.size, total, etaSeconds: null };
    if (done.size === total) return;
    const started = Date.now();
    let fresh = 0;
    const pick = ({ clipId, name, duration, audioTokens, ctc }) => ({ clipId, name, duration, audioTokens, ctc });
    const config = { variant: args.variant, rows: rows.map(pick), warmup: pick(rows[0]), done: [...done], modes, costCurve: null,
      maxDraftTokens: Number(args['max-draft']), maxRunTokens: Number(args['max-run']),
      decoder: { graph: `/decoder/${args['decoder-graph']}`, externalData: dataFiles.map(name => ({ path: name, url: `/decoder/${name}` })), staticKv } };
    await runPage(run, { bundle, config, watchdogMs: 900_000,
      routes: { '/decoder/': decoderDir, '/assets/': args['assets-dir'], '/data/': dataDir },
      posts: { '/result': async (_url, body) => {
        const result = JSON.parse(body.toString('utf8'));
        await appendFile(results, `${JSON.stringify({ ...result, identitySha256 })}\n`);
        fresh++;
        status.units.done++;
        status.units.etaSeconds = Math.round((Date.now() - started) / 1000 / fresh * (status.units.total - status.units.done));
        const t = result.timings;
        const twin = (await readJsonl(results)).find(r => r.identitySha256 === identitySha256 && r.clipId === result.clipId && r.mode !== result.mode);
        const same = twin ? (twin.ids.length === result.ids.length && twin.ids.every((id, i) => id === result.ids[i]) ? 'same' : 'DIFF') : '';
        await log(`[web] ${status.units.done}/${status.units.total} ${result.name} ${result.mode.padEnd(6)} ${result.duration.toFixed(1)} s: ` +
          `prefill ${Math.round(t.prefillMs)} ms, ${result.tokens} tok in ${Math.round(t.decodeMs)} ms ` +
          `(${(result.tokens / Math.max(t.decodeMs, 1) * 1000).toFixed(1)} tok/s, ${t.decodeRuns} runs, accepted ${t.acceptedTokens}/${t.draftedTokens}) ${same}`);
        await record('row-done', { clipId: result.clipId, mode: result.mode, tokens: result.tokens, timings: t, units: status.units });
      } } });
  });

  await stage('report', async () => {
    const all = await readJsonl(results);
    const latest = all.length ? all[all.length - 1].identitySha256 : null;
    const byKey = new Map(all.filter(r => r.identitySha256 === latest).map(r => [`${r.clipId}|${r.mode}`, r]));
    const bands = {};
    for (const row of rows) {
      const g = byKey.get(`${row.clipId}|greedy`), s = byKey.get(`${row.clipId}|spec`);
      for (const key of ['all', band(row.duration)]) {
        const b = bands[key] ??= { rows: 0, audioSeconds: 0, identical: 0, compared: 0,
          greedy: { tokens: 0, decodeMs: 0, prefillMs: 0, runs: 0 }, spec: { tokens: 0, decodeMs: 0, prefillMs: 0, runs: 0, drafted: 0, accepted: 0 } };
        b.rows++; b.audioSeconds += row.duration;
        if (g && s) { b.compared++; if (g.ids.length === s.ids.length && g.ids.every((id, i) => id === s.ids[i])) b.identical++; }
        for (const [mode, r] of [['greedy', g], ['spec', s]]) {
          if (!r) continue;
          const m = b[mode];
          m.tokens += r.tokens; m.decodeMs += r.timings.decodeMs; m.prefillMs += r.timings.prefillMs; m.runs += r.timings.decodeRuns;
          if (mode === 'spec') { m.drafted += r.timings.draftedTokens; m.accepted += r.timings.acceptedTokens; }
        }
      }
    }
    for (const b of Object.values(bands)) {
      for (const m of [b.greedy, b.spec]) {
        m.tokensPerSecond = m.decodeMs ? +(m.tokens / (m.decodeMs / 1000)).toFixed(1) : null;
        m.realtimeFactor = m.decodeMs + m.prefillMs ? +(b.audioSeconds / ((m.decodeMs + m.prefillMs) / 1000)).toFixed(2) : null;
        m.msPerRun = m.runs ? +(m.decodeMs / m.runs).toFixed(1) : null;
      }
      b.decodeSpeedup = b.greedy.decodeMs && b.spec.decodeMs ? +(b.greedy.decodeMs / b.spec.decodeMs).toFixed(2) : null;
      b.totalSpeedup = b.greedy.decodeMs && b.spec.decodeMs
        ? +((b.greedy.decodeMs + b.greedy.prefillMs) / (b.spec.decodeMs + b.spec.prefillMs)).toFixed(2) : null;
    }
    const report = { schema: 'babel-lfm3-spec-bench-v1', createdAt: new Date().toISOString(), variant: args.variant,
      maxDraftTokens: Number(args['max-draft']), maxRunTokens: Number(args['max-run']), identitySha256: latest, bands };
    await writeJsonAtomic(path.join(runDir, 'report.json'), report);
    const lines = ['| band | rows | audio s | identical | greedy tok/s | spec tok/s | decode speedup | total speedup | greedy x realtime | spec x realtime | accepted/drafted | ms/run greedy | ms/run spec |',
      '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'];
    for (const key of ['all', '<2', '2-20', '20-60', '>=60']) {
      const b = bands[key];
      if (!b) continue;
      lines.push(`| ${key} | ${b.rows} | ${b.audioSeconds.toFixed(0)} | ${b.identical}/${b.compared} | ${b.greedy.tokensPerSecond} | ${b.spec.tokensPerSecond} | ` +
        `${b.decodeSpeedup} | ${b.totalSpeedup} | ${b.greedy.realtimeFactor} | ${b.spec.realtimeFactor} | ${b.spec.accepted}/${b.spec.drafted} | ${b.greedy.msPerRun} | ${b.spec.msPerRun} |`);
    }
    await writeFile(path.join(runDir, 'report.md'), lines.join('\n') + '\n');
    await log('\n' + lines.join('\n'));
  });
  await run.finish();
} catch (error) {
  await run.finish(error);
}
