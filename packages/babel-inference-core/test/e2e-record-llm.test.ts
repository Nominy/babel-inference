import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { assembleLane, babelWordCount, createE2EModel, hydrateE2ETiming, isRunawayLlmText, llmRowChunk, llmRowText, renderLaneInterval,
  renderTimingRows, type E2EDraftRowRequest, type E2ERecordProvenance, type LaneScores } from '../src/e2e-record';
import { LocalTimingUnavailableError } from '../src/errors';
import { createE2ETargetEncoder } from '../src/e2e-encode';
import { alignE2ELiteral, e2eLiteralRow, e2eLiteralUnitTargets } from '../src/e2e-literal';
import { LLM_PIECE_TARGET_SECONDS, LLM_ROW_MAX_SAMPLES, llmPieceAudio, llmRowPieces, lowEnergyBoundaries, rowDecodeWindow,
  rowFrameSpan } from '../src/e2e-shared';
import { ASR_N_FFT } from '../src/asr-frontend';
import { float32ToFloat16 } from '../src/audio-dsp';
import type { E2ETextResources } from '../src/e2e-numerals';
import type { L0LlmChunk, L0TimingResponse } from '../src/contracts';

// LLM lanes (pipeline shared-encoder-learned-rows-llm-v1): verbatim LLM row text, units force-aligned on cached CTC frames.
const RATE = 16_000, STRIDE = 640, BUNDLE = 'declared-unit-model-bundle', DECLARATION_SHA256 = '7'.repeat(64);
const PROVENANCE: E2ERecordProvenance = { releaseId: 'unit-release', bundleIdentity: BUNDLE, runtimeBuildSha256: '5'.repeat(64),
  applicationSourceSha256: '6'.repeat(64), graphSha256: '1'.repeat(64), ctcDecodeConfigSha256: '2'.repeat(64),
  segmentationSha256: '3'.repeat(64), frontendSha256: '4'.repeat(64) };
const INPUT_AUDIO = { decoder: 'native-wav' as const, decodedSampleRate: RATE, exactNativeRate: true };
const document = JSON.parse(readFileSync(new URL('./fixtures/e2e-encode/ctc-targets.json', import.meta.url), 'utf8'));
const fixture = JSON.parse(readFileSync(new URL('./fixtures/e2e/e2e-tag.json', import.meta.url), 'utf8'));
// The LLM bundle's CTC head: the current vocabulary (atomic `--`/`...`, quote class) and no angle head.
const sidecar = { ...fixture, specialTokens: document.specialTokens, blankId: document.blankId, numClasses: document.numClasses,
  angleClasses: document.angleClasses, thresholds: Object.fromEntries(document.angleClasses.map((tag: string) => [tag, 0.5])),
  geometry: { sample_rate: RATE, frame_stride_samples: STRIDE } };
const targets = createE2ETargetEncoder(document);
const model = { ...createE2EModel(sidecar), audioEmbeddings: true, targets };
const V = model.config.vocabularySize, BLANK = model.config.blankId;
const resources: E2ETextResources = { numeralValues: {}, casefold: {}, morphology: { lookup: () => ({ lemma: '', yoForms: [], dateWord: false }) } };

/** CTC log-probs where each target id wins one frame, then one blank frame, after `lead` blank frames. */
function scoresFor(ids: readonly number[], lead: number, frames: number): Float32Array {
  const scores = new Float32Array(frames * V).fill(-30);
  for (let frame = 0; frame < frames; frame++) scores[frame * V + BLANK] = 0;
  ids.forEach((id, index) => {
    const frame = lead + 2 * index;
    scores[frame * V + BLANK] = -30;
    scores[frame * V + id] = 0;
  });
  return scores;
}

/** One LLM row decoded on a window starting `lead` frames before the row. */
function llmChunk(text: string, segment: { startSample: number; endSample: number }, lead = 4): L0LlmChunk & { segmentIndex: number } {
  const row = e2eLiteralRow(text, document), unitTargets = e2eLiteralUnitTargets(targets, row, resources);
  const frames = Math.ceil((segment.endSample - segment.startSample) / STRIDE) + lead;
  const aligned = alignE2ELiteral(scoresFor(unitTargets.ids.flat(), lead + 2, frames), frames, V, BLANK, unitTargets.ids, [lead, frames]);
  return { segmentIndex: -1, ...segment, frameOriginSample: segment.startSample - lead * STRIDE, frames, text, alignment: aligned.alignment,
    approximateUnits: unitTargets.approximate, pieces: [{ ...segment, generatedTokens: 40, stoppedBy: 'stop' }],
    units: row.units.map((unit, index) => ({ text: unit.surface, startFrame: aligned.frames[index]![0], endFrame: aligned.frames[index]![1] })) };
}

const TEXTS = [
  'и от этого у тебя сразу другое настроение. В этой стране, я так понимаю, там только 1 {СКАЗ: одна} погода, и отсутствие <смех-в-речи>солнца.</смех-в-речи> Ам, а как ты вот--',
  '[смешок]',
  'Да, <иностранная-речь="EN">drago fruit</иностранная-речь> как, энרגетикам "Зачем?"',
];

async function llmTiming(texts: readonly string[] = TEXTS) {
  const segments = [[1, 9], [10, 11], [12, 16], [17, 18]].map(([start, end]) => ({ startSample: start * RATE, endSample: end * RATE }));
  const chunks = texts.map((text, index) => ({ ...llmChunk(text, segments[index]!), segmentIndex: index }));
  const lane = await assembleLane('task', 'A', 'a'.repeat(64), segments, chunks, model, PROVENANCE, INPUT_AUDIO,
    { decodeConfigSha256: DECLARATION_SHA256 });
  const timing: L0TimingResponse = { taskId: 'task', tracks: [lane.track], summary: {}, models: { release: PROVENANCE.releaseId } };
  return { timing, lanes: new Map([['A', lane.cached]]), chunks };
}
const row = (startSeconds: number, endSeconds: number): E2EDraftRowRequest & { text: string } =>
  ({ rowId: `row-${startSeconds}`, speakerKey: 'A', startSeconds, endSeconds, text: 'human text is never an input' });

test('LLM rows force-align every literal unit, flag substitute targets, and keep the record verbatim', async () => {
  const { timing, chunks } = await llmTiming();
  const [track] = timing.tracks;
  assert.equal(track.e2e!.pipeline, 'shared-encoder-learned-rows-llm-v1');
  assert.equal(track.e2e!.decodeConfigSha256, DECLARATION_SHA256);
  assert.deepEqual(chunks.map(chunk => chunk.alignment), ['ctc', 'ctc', 'ctc']);
  // Hebrew letters lie outside the CTC alphabet: that unit aligns on its representable characters, flagged approximate.
  assert.deepEqual(chunks.map(chunk => chunk.approximateUnits), [[], [], [4]]);
  assert.equal(chunks[2]!.units[4]!.text, 'энרגетикам');
  assert.deepEqual(chunks[2]!.units.map(unit => unit.text), ['Да,', 'drago', 'fruit', 'как,', 'энרגетикам', '"Зачем?"']);
  assert.deepEqual(chunks[0]!.units.slice(16, 19).map(unit => unit.text), ['1 {СКАЗ: одна}', 'погода,', 'и']);
  assert.equal(track.tokens.length, chunks.reduce((count, chunk) => count + chunk.units.length, 0));
  assert.ok(track.tokens.every((token, index) => token.id === `task:A:${index}` && token.endSeconds > token.startSeconds));
  for (let index = 1; index < track.tokens.length; index++) {
    const previous = track.tokens[index - 1]!, token = track.tokens[index]!;
    assert.ok(token.startSeconds + token.endSeconds >= previous.startSeconds + previous.endSeconds, 'midpoints stay ordered');
  }
  // The fourth learned row decoded no text: it keeps its segment, no chunk.
  assert.deepEqual(track.e2e!.segments.map(segment => segment.chunks.length), [1, 1, 1, 0]);
});

test('LLM rows render verbatim (no CTC polish) and survive hydration in another worker', async () => {
  const { timing, lanes } = await llmTiming();
  const { rows, units } = renderTimingRows(timing, lanes, model);
  assert.deepEqual(rows.map(item => item.text), TEXTS);
  assert.equal(units, timing.tracks[0]!.tokens.length);
  const persisted = JSON.parse(JSON.stringify(timing)) as L0TimingResponse;
  const restored = hydrateE2ETiming(persisted, model);
  assert.equal(restored.get('A')!.signature, lanes.get('A')!.signature);
  assert.deepEqual(renderTimingRows(persisted, restored, model), renderTimingRows(timing, lanes, model));
  // Without the bundle's CTC-target vocabulary an LLM record cannot be re-derived.
  assert.throws(() => hydrateE2ETiming(persisted, { ...model, targets: undefined }), LocalTimingUnavailableError);
});

test('LLM interval drafts cut angle spans with balanced tags and never polish', async () => {
  const { timing, lanes } = await llmTiming();
  const lane = lanes.get('A')!, tokens = timing.tracks[0]!.tokens;
  const solnca = tokens.findIndex(token => token.text === 'солнца.'), drago = tokens.findIndex(token => token.text === 'drago');
  const mid = (index: number) => (tokens[index]!.startSeconds + tokens[index]!.endSeconds) / 2;
  assert.equal(renderLaneInterval(lane, mid(solnca - 1), mid(solnca + 1), model).text, 'отсутствие <смех-в-речи>солнца.</смех-в-речи>');
  assert.equal(renderLaneInterval(lane, mid(drago), mid(drago + 1), model).text, '<иностранная-речь="EN">drago</иностранная-речь>');
  // An interval spanning learned rows renders each row separately, joined by one space.
  const vot = tokens.findIndex(token => token.text === 'вот--');
  assert.equal(renderLaneInterval(lane, mid(vot) - 0.001, mid(drago) + 0.001, model).text,
    'вот-- [смешок] Да, <иностранная-речь="EN">drago</иностранная-речь>');
  const rendered = renderTimingRows(timing, lanes, model, [row(0.5, 9.5)]).rows[0]!.text;
  assert.equal(rendered, TEXTS[0]);
});

test('tampered LLM records are rejected instead of rendered', async () => {
  const { timing } = await llmTiming();
  const chunk = (value: L0TimingResponse) => value.tracks[0]!.e2e!.segments[0]!.chunks[0] as L0LlmChunk;
  const tampered: Array<[string, (value: L0TimingResponse) => void]> = [
    ['row text', value => { chunk(value).text = chunk(value).text.replace('солнца', 'солнце'); }],
    ['unit text', value => { chunk(value).units[0]!.text = 'И'; }],
    ['unit count', value => { chunk(value).units.pop(); }],
    ['alignment kind', value => { Reflect.set(chunk(value), 'alignment', 'guess'); }],
    ['approximate index', value => { chunk(value).approximateUnits = [999]; }],
    ['piece gap', value => { chunk(value).pieces[0]!.endSample -= 1; }],
    ['stop reason', value => { Reflect.set(chunk(value).pieces[0]!, 'stoppedBy', 'eos'); }],
    ['pipeline', value => { Reflect.set(value.tracks[0]!.e2e!, 'pipeline', 'shared-encoder-learned-rows-v1'); }],
  ];
  for (const [label, mutate] of tampered) {
    const value = structuredClone(timing);
    mutate(value);
    assert.throws(() => hydrateE2ETiming(value, model), LocalTimingUnavailableError, label);
  }
});

test('without a finite CTC alignment the units split the row evenly; a window with fewer frames than units leaves some empty', () => {
  const row = e2eLiteralRow('раз два три', document), ids = e2eLiteralUnitTargets(targets, row, resources).ids;
  const frames = ids.flat().length - 1, scores = new Float32Array(frames * V);
  assert.deepEqual(alignE2ELiteral(scores, frames, V, BLANK, ids, [1, frames]), {
    alignment: 'uniform', frames: [[1, 1 + Math.floor((frames - 1) / 3)], [1 + Math.floor((frames - 1) / 3), 1 + Math.floor(2 * (frames - 1) / 3)],
      [1 + Math.floor(2 * (frames - 1) / 3), frames]] });
  assert.deepEqual(alignE2ELiteral(new Float32Array(2 * V), 2, V, BLANK, ids, [0, 2]), { alignment: 'uniform', frames: [[0, 0], [0, 1], [1, 2]] });
  // A row of quotation marks only has no CTC target: it aligns on one blank frame.
  const quotes = e2eLiteralRow('"', document);
  assert.deepEqual(e2eLiteralUnitTargets(targets, quotes, resources), { ids: [[BLANK]], approximate: [0] });
});

test('a row with more words than window frames (a few-millisecond row) assembles and hydrates', async () => {
  const segment = { startSample: 10 * RATE, endSample: 10 * RATE + STRIDE }, chunk = { ...llmChunk('раз, два, три. Четыре', segment, 0), segmentIndex: 0 };
  assert.equal(chunk.frames, 1);
  assert.equal(chunk.units.length, 4);
  const lane = await assembleLane('crowded', 'A', 'a'.repeat(64), [segment], [chunk], model, PROVENANCE, INPUT_AUDIO,
    { decodeConfigSha256: DECLARATION_SHA256 });
  const timing: L0TimingResponse = JSON.parse(JSON.stringify({ taskId: 'crowded', tracks: [lane.track], summary: {}, models: { release: PROVENANCE.releaseId } }));
  assert.equal(hydrateE2ETiming(timing, model).get('A')!.units.length, 4);
  assert.ok(lane.track.tokens.every(token => token.startSeconds >= 10 && token.endSeconds <= 10.04 && token.endSeconds > token.startSeconds));
});

test('a quote left alone by its ИСКАЖ tag still gets one CTC target per row word', () => {
  for (const text of ['"{ИСКАЖ:слово} сорок-два', 'сорок-два "{ИСКАЖ:слово}', '"{ИСКАЖ:слово} <']) {
    const row = e2eLiteralRow(text, document), unitTargets = e2eLiteralUnitTargets(targets, row, resources);
    assert.equal(unitTargets.ids.length, row.units.length, text);
    assert.ok(unitTargets.ids.every(ids => ids.length > 0), text);
  }
});

test('LLM pieces shorter than one ASR frame (a row at the lane end) are zero-padded to one frame', () => {
  const lane = new Float32Array(1000).fill(0.25);
  for (const [start, end] of [[900, 1000], [1000, 1000], [0, 1000]]) {
    const audio = llmPieceAudio(lane.subarray(start), 0, end - start);
    assert.equal(audio.length, Math.max(ASR_N_FFT, end - start));
    assert.equal(audio.slice(0, end - start).every(value => value === 0.25) && audio.slice(end - start).every(value => value === 0), true);
  }
});

test('LLM rows over 20 s split at the quietest 120 ms window into pieces of at most 18 s', () => {
  assert.deepEqual(llmRowPieces(new Float32Array(LLM_ROW_MAX_SAMPLES)), [[0, LLM_ROW_MAX_SAMPLES]]);
  const samples = new Float32Array(47 * RATE).fill(0.5);
  samples.fill(0, Math.round(15.2 * RATE), Math.round(15.5 * RATE)); // quiet near the first 16 s target
  const pieces = llmRowPieces(samples);
  assert.equal(pieces[0]![1] >= 15.2 * RATE && pieces[0]![1] <= 15.5 * RATE - 0.12 * RATE, true);
  assert.ok(pieces.every(([start, end]) => end - start <= (LLM_PIECE_TARGET_SECONDS + 2) * RATE));
  assert.deepEqual(pieces.map(([start]) => start).slice(1), pieces.map(([, end]) => end).slice(0, -1));
  assert.equal(pieces.at(-1)![1], samples.length);
  // Ties keep the earliest window (Python min); never cut before 12 s.
  assert.deepEqual(lowEnergyBoundaries(new Float32Array(30 * RATE), RATE, 16), [0, 14 * RATE, 30 * RATE]);
});

test('LLM pieces of a row whose padded end passes the lane end still tile the whole row', () => {
  const available = Math.round(2.97 * RATE), row = 3 * RATE;
  assert.deepEqual(llmRowPieces(new Float32Array(available), row), [[0, row]]);
  const long = llmRowPieces(new Float32Array(40 * RATE).fill(0.5), 40 * RATE + 720);
  assert.equal(long.at(-1)![1], 40 * RATE + 720);
  assert.deepEqual(long.map(([start]) => start).slice(1), long.map(([, end]) => end).slice(0, -1));
});

test('a declared whole-row limit keeps rows up to it as one LLM run and pieces only longer rows', () => {
  const limit = 190 * RATE, speech = (seconds: number) => new Float32Array(seconds * RATE).fill(0.5);
  assert.deepEqual(llmRowPieces(speech(60), 60 * RATE, RATE, limit), [[0, 60 * RATE]]);
  assert.deepEqual(llmRowPieces(speech(190), 190 * RATE, RATE, limit), [[0, limit]]);
  const over = llmRowPieces(speech(191), 191 * RATE, RATE, limit);
  assert.ok(over.length > 1 && over.every(([start, end]) => end - start <= (LLM_PIECE_TARGET_SECONDS + 2) * RATE));
  // Without a declaration the 20 s piece limit stays.
  assert.ok(llmRowPieces(speech(60), 60 * RATE, RATE).length > 1);
});

test('Babel word counts drop tags and edge punctuation; a runaway row has more words than 1.2x its CTC text plus 4', () => {
  assert.equal(babelWordCount('Ну, <смех-в-речи>да-да</смех-в-речи> [смешок] -- 3 {СКАЗ: три} что-то п- "вот"...'), 6);
  assert.equal(babelWordCount(' [смешок] -- ... '), 0);
  const words = (count: number) => Array.from({ length: count }, () => 'да').join(' ');
  assert.equal(isRunawayLlmText(words(16), words(10)), false);
  assert.equal(isRunawayLlmText(words(17), words(10)), true);
  // A row where the CTC head heard nothing keeps up to four LLM words.
  assert.equal(isRunawayLlmText(words(4), ''), false);
  assert.equal(isRunawayLlmText(words(5), '[смешок]'), true);
});

test('contract C-TEXT-2: an LLM row keeps the decoder text under the ё rule; a runaway row is stored as the row CTC text and counted', async () => {
  const heard = 'и там не- неохота искать в пдфе [смешок] 3 {СКАЗ: три} раза.';
  const frames = 400, row = { startSample: 0, endSample: frames * STRIDE }, window = rowDecodeWindow(row, frames)!;
  const ids = e2eLiteralUnitTargets(targets, e2eLiteralRow(heard, document), resources).ids.flat();
  const own: LaneScores = { frames, logProbs: Uint16Array.from(scoresFor(ids, 4, frames), float32ToFloat16), angleLogits: null };
  const diagnostic = { ctcFallbackRows: 0 }, pieces: L0LlmChunk['pieces'] = [{ ...row, generatedTokens: 240, stoppedBy: 'length' }];
  // As long as the CTC text: only the ё rule applies (no stutter, comma or tag-spacing polish) and nothing is counted.
  assert.equal(llmRowText('Ещё раз, там всё-таки не-- неохота её искать,ёлки [смешок]', own, row, 0, window, model, resources, diagnostic),
    'Ещё раз, там всё-таки не-- неохота ее искать,елки [смешок]');
  assert.equal(diagnostic.ctcFallbackRows, 0);
  const loop = `и там ${'п- '.repeat(40)}п-`, replaced = llmRowText(loop, own, row, 0, window, model, resources, diagnostic);
  assert.equal(replaced, heard);
  assert.equal(diagnostic.ctcFallbackRows, 1);
  // The CTC text is stored, aligned and rendered like any LLM row text.
  const chunk = llmRowChunk(0, window, rowFrameSpan(row, frames), own.logProbs, replaced, pieces, model, resources);
  assert.equal(chunk.alignment, 'ctc');
  const lane = await assembleLane('runaway', 'A', 'a'.repeat(64), [row], [chunk], model, PROVENANCE, INPUT_AUDIO,
    { decodeConfigSha256: DECLARATION_SHA256 });
  const timing: L0TimingResponse = { taskId: 'runaway', tracks: [lane.track], summary: {}, models: { release: PROVENANCE.releaseId } };
  assert.deepEqual(renderTimingRows(timing, new Map([['A', lane.cached]]), model).rows.map(item => item.text), [heard]);
  // A loop over a row where the CTC head heard nothing leaves the row without text.
  const silent: LaneScores = { frames, logProbs: Uint16Array.from(scoresFor([], 4, frames), float32ToFloat16), angleLogits: null };
  assert.equal(llmRowText(loop, silent, row, 0, window, model, resources, diagnostic), '');
  assert.equal(diagnostic.ctcFallbackRows, 2);
  assert.deepEqual(llmRowChunk(0, window, rowFrameSpan(row, frames), silent.logProbs, '', pieces, model, resources).units, []);
});
