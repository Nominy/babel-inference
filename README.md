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

### `@nominy/babel-ort-webgpu`

Owns the pinned ONNX Runtime 1.29 JSEP backend, its matching loader/WASM pair,
source-hash guards and shader transforms. It does not own the separate native
ORT 1.30 decoder runtime.

| Subpath | Contents |
|---|---|
| `/build` | Esbuild source alias and guarded JSEP transforms; optional private profiling. |
| `/identity`, `/assets` | Verified backend-byte inventory and package-relative runtime assets. |
| `/runtime` | The 1.29 runtime implementation; do not import it for types-only/UI consumers. |
| `/kernels`, `/transforms` | FP32 accumulation, binary addressing and guarded vendor-source transformations. |
| `/placement`, `/queue` | Neural dispatch audit and shared GPU admission across acoustic/Zip work. |
| `/profiling`, `/private-source` | Structural profiler types and build-time resolution of pinned JSEP internals. |

Kernel optimization lives in `packages/babel-ort-webgpu/src/webgpu-*.ts` and
`build/ort-kernel-transforms.mjs`. From this workspace, inside an observable
detached psmux session with `PSMUX_SESSION_NAME` set:

```sh
npm run stress --workspace @nominy/babel-ort-webgpu -- --out /absolute/run-directory --seed 1 --cases 256 --families layernorm,matmul,gemm,conv,binary,connector,naive
npm run test:webgpu-normalization --workspace @nominy/babel-ort-webgpu -- --out /absolute/normalization-run-directory
```

The stress tool generates actual ONNX operators and compares GPU results with
float64 references. Its default is 2,000 cases; `--bench N` records per-dispatch
GPU timing. The broader `matmulnbits` family includes known unsupported fp16
cases outside the shipped acoustic allowlist; do not represent their exclusion
as universal kernel coverage. Normalization runs its checked-in float16/float32
fixtures directly against this package, without an extension/backend bundle.
Both tools persist per-case receipts, input bindings, events and terminal status.
`STOP` drains the current case; rerunning the identical command resumes receipts.
Use `bench/supervise.mjs` to retain raw stdout/stderr and unexpected child exits.
The driver must persist a current terminal `status.json` (`completed`, `failed`
or `stopped`, in `status`, `state` or `phase`). Freshness accepts `updatedAt`,
`heartbeat`, `lastActivityAt`, `lastActivity` or `at`; an absent/stale receipt
is not certified by process exit alone.

### `@nominy/babel-lfm3`

Owns the LFM3 decoder and separately pinned ORT 1.30 native-WebGPU runtime.
Do not deduplicate it into the patched ORT 1.29 JSEP backend.

| Subpath | Contents |
|---|---|
| `/helpers` | Pure asset validation, prompt/token helpers and detokenizer; no ORT evaluation. |
| `/runtime` | `createLfm3Decoder`, serialized generation, GPU KV/convolution state and disposal. |
| `/ort-webgpu` | Explicit 1.30 runtime bridge with matching aliased common types. |
| `/assets`, `/identity` | Node-only loader/WASM paths and prebuilt/runtime-resolution byte inventory. |

Decoder optimization is in `packages/babel-lfm3/src/runtime.ts`; pure token and
prompt processing is in `src/helpers.ts` in that package. Native/browser parity
drivers and Python reference tools live under `packages/babel-lfm3/bench/lfm3-parity`.
The `bench:parity` and `bench:dev300` workspace scripts retain their per-clip
checkpoints and token progress. Supply the model/assets directories, private
Python environments and reference-source directory explicitly on other machines;
model weights and private recordings are not part of this package.

Greedy token selection reduces the native GPU logits buffer to one token index
before readback. Integer IEEE-754 comparisons preserve first-index ties,
suppression, NaNs, signed zero and subnormals. Supplying `onLogits` retains the
fresh full-array diagnostic path and CPU selection. Decoder-owned reduction
buffers are released with the serialized decoder; GPU failures propagate.
`test/gpu-greedy.browser.ts` supplies real-GPU edge parity cases in addition to
the normal helper tests.

### `@nominy/babel-zipenhancer`

Owns the static WebGPU engine, attention/Swoosh kernels, specialization, audio
pipeline, FP32 model plan/weights/source ONNX and their licenses. Gold retains
Chrome worker URLs, local/swarm selection and its one-pair cache policy.

| Subpath | Contents |
|---|---|
| `/runtime`, `/plan`, `/types` | `createZipWebGpuEngine`, static graph types and GPU diagnostics. |
| `/pipeline` | Audio enhancement with a caller-supplied worker factory or batch-owned client. |
| `/attention`, `/swoosh`, `/specialize` | Custom kernels and fixed-shape shader specialization. |
| `/descriptor`, `/validation`, `/assets` | Model metadata, runtime FP32 admission and package-owned build assets. |

Native exporters/optimization helpers are in `packages/babel-zipenhancer/tools`;
browser profiling and benchmarks are in its `bench` directory. Python reference
environments/checkpoints and private recordings are external, explicitly supplied
inputs. The primary browser model remains full FP32.

`bench/benchmark-zipenhancer-webgpu.mjs` requires a named detached psmux session,
`--plan`, `--out`, and one `--audio`/`--reference` pair per complete lane.
`--record-baseline` instead records real engine output without pretending it has
a quality reference. Optional `--engine-source`/`--pipeline-source` select explicit
comparison implementations. Use `--runs` for cold/warm passes and `--executable`
for a known isolated Chromium binary.

The benchmark streams window/kernel/transfer progress and writes bound run
receipts, WAVs, status and events. `STOP` drains the current paired-audio pass;
each pass and numerical check has a five-minute watchdog. Resume the identical
command to validate/reuse completed passes. A partial pass restarts, with partial
files retained under `incomplete/`; the first fresh pass after resume is labeled
`cold-after-resume`, not falsely reported as warm. Silent/quiet-window numerical
checks are separate from timed passes. Use the repository's `bench/supervise.mjs`
to retain raw process output and unexpected exit evidence.

The direct Zip backend caches uniform-free bind groups by kernel, artifact,
pipeline and actual ordered GPUBuffer identities. Each entry retains only the
last resource tuple, with a 4,096-entry cap and explicit disposal. Uniform-bound
dispatches take the uncached path. This does not cache inference outputs or
change dispatches, timestamps, capture settings, validation scopes or audits.

Eligible FP32 anchored normalization chains are structurally fused into three
audited GPU stages: mean with saved anchor, centered variance, and affine output.
The original model plan and storage lifetimes are validated first. Fusion requires
contiguous matching operations, immutable epsilon/affine parameters, and no
external use of an intermediate; unsupported chains retain their original schedule.
An in-place final stage binds the reused activation only once and reads the saved
anchor, avoiding cross-thread overwrite races. FP32 reduction order changes are
admitted only through numerical parity and the frozen waveform-error gates.
If that normalized value is private to a supported PReLU, the affine stage also
applies the activation, eliminating its separate output write/read and dispatch.

Constant column-bias additions can use the pinned packed MatMul epilogue, with
the original batched-vector reshape and tile geometry. Fusion refuses a final
buffer that overlaps any matrix input. Eligible PReLU compare/multiply/select
chains use one FP32 dispatch with scalar or channel-broadcast slopes. Both
passes reject externally used intermediates and preserve ordered source coverage;
their real-GPU smokes cover tails, broadcasts, storage reuse and IEEE edge cases.

Real-GPU regression entries live in package `test/` directories:
`packages/babel-lfm3/test/gpu-greedy.browser.ts`,
`packages/babel-ort-webgpu/test/bind-group-cache.browser.mjs`, and ZipEnhancer's
`normalization.browser.ts`, `linear.browser.mjs`, and `prelu.browser.ts`.
They compare actual readbacks, including alias/tail/IEEE edge cases, and expose
per-case progress callbacks. Bundle the Zip/JSEP entries with
`createOrtJsepBuildOptions()` and invoke their exported smoke functions from a
loopback browser page under the observable psmux runner. The LFM entry takes an
existing hardware GPUDevice; the other entries own and dispose their backend.
These browser checks are separate from the Node-only `npm test` suites.

### `@nominy/babel-inference-runtime`

`/runtime` exports `createInferenceRuntime(dependencies)`. `/host` defines the
injected model-store, release/provenance, WASM-location and worker-factory
contracts. `/types` contains diagnostics/results without importing GPU execution.

An instance owns model sessions/resources, its serialized pipeline, two timing
tasks, two draft-text tasks and the latest retained encoder state. It exposes
`transcribe`, `generateTiming`, `generateDraftText`, `resolveDraftTextMode`,
`isTimingCurrent`, `isDraftTextCurrent`, `renderSegment`, `renderDraft` and `dispose`.
Task IDs are explicit. Timing/draft calls accept a lazy track source so a cached
encoder result does not unnecessarily prepare or reload audio.

Peer lanes: the learned row head reads a lane and one peer lane. One or two lanes
use the other lane (or none) unchanged. Three to eight lanes need an explicit
`{ multiPeer }` option (`MultiPeerMode`, else `LearnedSegmentationLaneLimitError`):
`'silent'` packs every lane exactly as a lane timed alone; `'loudest'`
(experimental) uses `loudestSegmentationPeer` from `/e2e-segmentation`: per 40 ms
frame the other lane with the highest `other_max` (max of its four 10 ms dBFS
frames, ties to the earlier lane) supplies `other_features` and the `other_*`
energy, and the edge peer dB is the per-10 ms max over the other lanes.

Create one instance per host realm. Gold's `src/core/inference-host.ts` composes
it once for the offscreen host and volunteer; private/Studio browser realms use
the same implementation with their own instance. The shared ORT queue remains
common to acoustic and enhancement dispatches. `dispose()` rejects new work,
drains admitted inference, metadata and rendering operations, then releases owned sessions/frontend/cache state;
it does not destroy a backend GPU device potentially shared with another owner.

No Chrome, extension-settings or editor DTO import belongs in this package.
Model installation and its existing validation policy remain host responsibilities.

## Autoresearch inference harness

From the parent Babel checkout, `bash autoresearch.sh` launches
`bench/autoresearch.mjs` in a detached psmux session. Use Git Bash on Windows.
The printed run directory retains aggregate status/events/raw process output and
separate `lfm3/` and `zipenhancer/` checkpoints. The controller prints metrics
only after both adapters complete their fixed inventory and correctness gates.

| Metric/workload | Measurement | Quality gate |
|---|---|---|
| `lfm3_ms` | Median of three sweeps over real clips `000`, `001`, `005` (0.806/3.156/16.585 s), after three shape-specific warmups; connector plus prefill/decode | Exact frozen token IDs/text/natural termination; CUDA embedding max error ≤0.125, mean error ≤0.01, row cosine ≥0.999 |
| `zipenhancer_ms` | Median of three complete 104.1-second mono enhancement passes after one full warmup; WAV decode through encoded enhanced WAV | Frozen waveform relative RMSE ≤0.001 and max sample error ≤0.001; exact sample rate/frame count |
| `inference_ms` | Sum of the two medians above; lower is better | Both model gates must pass |

LFM3 uses the current shared JSEP connector backend and the separate native
ORT 1.30 decoder, not a stale consumer build. Its frozen log-mel inputs exclude
audio frontend time. ZipEnhancer bundles the current shared kernels, engine and
DSP worker. Loading, reference comparisons and result persistence are untimed.
These are representative kernel-development workloads, not a full recording
corpus or Gold UI end-to-end latency.

Set `BABEL_LFM3_MAIN`, `BABEL_LFM3_ASSETS`, and `BABEL_LFM3_DATA` to the local
model, text assets, and feature/reference directories. Set `BABEL_ZIP_SOURCE`
and `BABEL_ZIP_REFERENCE` to the frozen input and output WAVs. The benchmark
skips when the local inputs are missing; it never rebaselines from a candidate.
Browser inference requests are restricted to the local asset server.

Use `node shared/babel-inference/bench/autoresearch.mjs --out RUN --stop` from
the parent checkout, then `bash autoresearch.sh --out RUN --resume`.
Stop reaches adapters within five seconds. LFM3 declares a further 45-second
setup/abort/teardown bound; ZipEnhancer drains the active chunk and requests
browser shutdown after 31 seconds if needed. A force kill can lose an
uncommitted unit and skip browser teardown. Atomic completed clip/pass receipts
are validated on resume; interrupted units restart and fresh engines warm up.
Changed source or incompatible inputs require a new run directory. The
`--stop-after lfm3` control exercise exits 75 at the model boundary.

GPU contention is recorded, never resolved by killing unrelated workloads.
Do not treat contention-affected validation timings as evidence of speedup.
All model execution is local; cumulative paid inference cost is zero.

## Local-only data

- `packages/babel-inference-core/test/fixtures/e2e/{cases.json,polish-v2.json,polish-v2.f16}` and `packages/babel-inference-core/test/fixtures/e2e-encode/golden.json.gz`: client transcript goldens for CTC/tag/LM parity. Dependent tests skip when absent.
- `packages/babel-lfm3/test/fixtures/lfm3-text-golden.json`: tokenizer and processor parity with validation excerpts. Dependent tests skip when absent.
- `bench/autoresearch-lfm3-fixtures.mjs`: frozen real-clip inputs and text expectations. The autoresearch benchmark skips without it.

## Real-model integration benchmark

`bench/gold-e2e-bench.mjs` runs built Gold and Helper artifacts against the native
editor fixture with actual local model files. It does not emulate model execution.
Supply `--workspace`, `--bundle`, `--speech`, `--helper`, `--builds-root`,
`--builds` (comma-separated three-character arm names), and `--out`.
Each arm is a built extension directory directly under `--builds-root`.
Build Gold with `BABEL_DEV_LOCAL_MODEL_URL=http://127.0.0.1:8799/local-model`
to match the benchmark supplier; `--port` can override that port.

Run the driver through `bench/supervise.mjs RUN_DIRECTORY DRIVER [ARGS...]` inside
a detached, uniquely named psmux session, with `PSMUX_SESSION_NAME` set to that
name. The supervisor retains stdout/stderr in `process.log` and the terminal exit
in `supervisor-status.json`, including a child that exits without its own receipt.
The driver writes `status.json`, timestamped `events.jsonl`, `run.log`, GPU/CPU
samples in `gpu.jsonl`, and full timing/draft output receipts under `steps/`.
Progress includes inference phases and reported per-lane/window/token counters.
Generated-token totals are generation caps, not known completion counts; no ETA
is invented for them. Phase elapsed time is separate from whole-run elapsed time.
`--volunteer-status` optionally records contention from an existing volunteer;
the benchmark never stops that volunteer.

Create `RUN_DIRECTORY/STOP` for graceful cancellation. The active unit drains,
bounded by 30 minutes for installation/drafting and 10 minutes for the sample
test; no new unit starts. Remove `STOP` and rerun the identical command to resume
completed setup/round checkpoints. A cold/warm pair needs one live runtime:
an interrupted pair restarts, while completed unit receipts remain available
under `unit-receipts/`. Force-killing the session can bypass browser teardown.
Use `--only setup-ARM` for a bounded install/sample smoke before the full run.
Checkpoints bind built Gold bytes, Helper bytes, speech bytes, the model manifest,
supplier URL and driver/surface code. A mismatch fails before inference; use a new
run directory for changed inputs. This does not add cryptographic verification of
model files beyond the model installer's existing checks.

`node bench/compare.mjs BASELINE_RUN CANDIDATE_RUN` compares complete drafted rows,
tokens, learned segments and CTC/LLM chunk data across three cold/warm rounds.
Generated row IDs and build/cache provenance are not semantic comparison fields.
Tracks are matched by lane identity because capture arrival order can vary;
final drafted-row order and every within-lane timing/text value remain exact.
One repeated two-lane fixture is not a multi-recording quality benchmark.
The JSEP placement audit covers acoustic graphs, not the separate native ORT
LFM3 runtime; its shape-op placement warnings are retained in comparison reports.

## Contracts

See [CONTRACTS.md](CONTRACTS.md) and [AGENTS.md](AGENTS.md).
