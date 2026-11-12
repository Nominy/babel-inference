import { MAX_SPEAKER_LANES } from './contracts';

/** Lanes SegmentationHead v1 (the shared learned rows and their edge head) times as trained: its own lane and ONE peer
 * lane (`other_features` and the other_* energy/dB channels, e2e-shared.ts parseSegmentationModel). More lanes need an
 * explicit multi-peer mode (contracts MultiPeerMode, e2e-segmentation segmentationPeer). */
export const LEARNED_SEGMENTATION_MAX_LANES = 2;

/** The task has more speaker lanes than the learned segmentation model times without a multi-peer mode. */
export class LearnedSegmentationLaneLimitError extends Error {
  constructor(laneCount: number) {
    super(`This task has ${laneCount} speakers. Gold’s timestamp model works with at most ${LEARNED_SEGMENTATION_MAX_LANES} ` +
      'speakers per task while “3+ speaker drafts” is off in Gold settings.');
    this.name = 'LearnedSegmentationLaneLimitError';
  }
}

/** More speaker lanes than any lane list, upload or record accepts; lanes are never silently dropped. */
export class SpeakerLaneLimitError extends Error {
  constructor(laneCount: number) {
    super(`This task has ${laneCount} speaker lanes; Gold handles at most ${MAX_SPEAKER_LANES}. No lanes were dropped.`);
    this.name = 'SpeakerLaneLimitError';
  }
}
