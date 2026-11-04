import test from 'node:test';
import assert from 'node:assert/strict';
import { semanticTracks } from './semantic-tracks.mjs';

const track = (lane, text) => ({ lane, semanticTracks: {
  tokens: [{ id: `${lane}-token`, text, startSeconds: 0, endSeconds: 1 }],
  segments: [{ id: `${lane}-row`, startSample: 0, endSample: 16000, startSeconds: 0, endSeconds: 1, sampleRate: 16000 }],
  e2e: { pipeline: 'shared-encoder-learned-rows-llm-v1', frameStrideSamples: 640,
    inputAudio: { decoder: 'native-wav', decodedSampleRate: 16000, exactNativeRate: true },
    segments: [{ chunks: [{ startSample: 0, endSample: 16000, frameOriginSample: 0, frames: 25, text,
      units: [{ text, startFrame: 0, endFrame: 25 }], alignment: 'ctc', approximateUnits: [],
      pieces: [{ startSample: 0, endSample: 16000, generatedTokens: 1, stoppedBy: 'stop' }] }] }] }
} });

test('capture arrival order does not change lane-keyed semantic output', () => {
  const first = track('speaker-1', 'first'), second = track('speaker-2', 'second');
  assert.deepEqual(semanticTracks({ tracks: [first, second] }), semanticTracks({ tracks: [second, first] }));
});

test('lane canonicalization retains token, alignment, piece and audio-clock differences', () => {
  const original = track('speaker-1', 'first');
  const mutations = [
    value => { value.semanticTracks.tokens[0].text = 'different'; },
    value => { value.semanticTracks.tokens[0].endSeconds = 0.9; },
    value => { value.semanticTracks.e2e.segments[0].chunks[0].units[0].startFrame = 1; },
    value => { value.semanticTracks.e2e.segments[0].chunks[0].pieces[0].generatedTokens = 2; },
    value => { value.semanticTracks.e2e.inputAudio.decodedSampleRate = 48000; }
  ];
  for (const mutate of mutations) {
    const changed = structuredClone(original); mutate(changed);
    assert.notDeepEqual(semanticTracks({ tracks: [changed] }), semanticTracks({ tracks: [original] }));
  }
});

test('duplicate lane identity and summary-only receipts cannot pass semantic comparison', () => {
  assert.throws(() => semanticTracks({ tracks: [track('speaker-1', 'first'), track('speaker-1', 'second')] }), TypeError);
  assert.throws(() => semanticTracks({ tracks: [{ lane: 'speaker-1', tokens: 1 }] }), TypeError);
});
