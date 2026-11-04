# Babel Inference

GPU inference packages shared by Babel Gold (offscreen host, volunteer, private backend). Packages are TypeScript ESM source consumed through local `file:` dependencies (bundled by esbuild, run by `tsx` in tests); there is no separate compile step.

Requires Node.js 22.14+. From this directory:

```sh
npm ci
npm run typecheck
npm test
```

Consumers (for example `drafting/gold-drafting-extension`) depend on `file:../../shared/babel-inference/packages/<name>` and install after this workspace.

## Packages

### `@nominy/babel-inference-core`

No ONNX Runtime import anywhere in this package. Explicit subpath exports only (no barrel):

| Subpath | Contents |
|---|---|
| `/contracts` | Inference DTOs: progress, model verification, timing/draft responses, e2e decode records (CTC and LLM rows). |
| `/errors` | Canonical `LocalTimingUnavailableError`, `LocalDraftTextUnavailableError`. |
| `/audio-dsp` | Float16 conversion, polyphase resampling. |
| `/asr-frontend`, `/asr-frontend-protocol`, `/asr-frontend-client`, `/asr-frontend-worker` | GigaAM log-mel frontend, worker DTOs, worker client (the caller supplies the worker factory), and the self-installing worker script. |
| `/e2e-shared`, `/e2e-segmentation`, `/e2e-edge-frontend` | Encoder window/lattice geometry, learned-row segmentation and edge frontends. |
| `/e2e-decoder`, `/e2e-lm`, `/e2e-tag`, `/e2e-text`, `/e2e-numerals`, `/e2e-encode`, `/e2e-literal` | Constrained CTC decoding, word LM, tag rendering, text/SKAZ rendering, numerals, CTC target encoder, literal LLM-row alignment. |
| `/e2e-record` | Decode-record assembly (`assembleLane`), row chunks, hydration (`hydrateE2ETiming`) and rendering (`renderTimingRows`, `renderLaneInterval`). Release provenance is passed in by the caller. |
| `/morphology-dawg`, `/morphology-analyzer`, `/morphology-resources` | Frozen Russian morphology lookup (resource loading through an injected `loadFile`). |
| `/policy/polish` | Babel editorial polish of CTC rows (policy, not decoding). |
| `/enhancement-dsp`, `/enhancement-worker-protocol`, `/enhancement-worker`, `/enhancement-worker-client` | ZipEnhancer STFT/WAV DSP, worker DTOs, worker handler and worker client (the caller supplies the worker). |
| `/test-fixtures/*` | Test fixtures shared with consumer tests. |

Long seeded fuzz of the decode-record pipeline (the test suite runs seeds 1–250):

```sh
npm run fuzz:record --workspace @nominy/babel-inference-core -- --seed 1 --cases 20000 --out <run dir>
```

`<run dir>/status.json` is the live state, `events.jsonl` the event log; create `<run dir>/STOP` to stop after the current case; rerunning the same command resumes.

## Contracts

See [CONTRACTS.md](CONTRACTS.md) and [AGENTS.md](AGENTS.md).
