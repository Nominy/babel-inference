const withoutId = ({ id, ...value }) => value;

/** Track order follows capture arrival; lane identity and all within-lane inference data are semantic. */
export function semanticTracks(result) {
  const seen = new Set();
  return result.tracks.map(track => {
    if (seen.has(track.lane)) throw new TypeError(`Duplicate inference lane: ${track.lane}`);
    seen.add(track.lane);
    const raw = track.semanticTracks;
    if (!raw) throw new TypeError('Full semantic track receipts are required; summaries cannot establish equivalence.');
    return {
      lane: track.lane,
      tokens: raw.tokens.map(withoutId),
      segments: raw.segments.map(withoutId),
      e2e: raw.e2e && { pipeline: raw.e2e.pipeline, segments: raw.e2e.segments,
        inputAudio: raw.e2e.inputAudio, frameStrideSamples: raw.e2e.frameStrideSamples }
    };
  }).sort((a, b) => a.lane < b.lane ? -1 : a.lane > b.lane ? 1 : 0);
}
