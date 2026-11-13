# Contracts — Babel Inference

User-facing rules this repo guarantees. Every rule names the tests that guard it; those tests are named `contract <ID>: …` and fail if the rule breaks.
Changing, weakening or deleting a rule or its contract tests needs the user's explicit approval in the conversation (see AGENTS.md).

This repo has no rules of its own yet. Its packages implement behaviour that consumer rules guarantee; those rules and their contract tests live in the consumer repo and must keep passing against every change here:

## Consumer rules implemented here

### Gold (`drafting/gold-drafting-extension/CONTRACTS.md`)
- **C-LEASE-1 — A render-only lease works whatever the volunteer already cached.** Record hydration and rendering (`@nominy/babel-inference-core/e2e-record`: `hydrateE2ETiming`, `renderTimingRows`) restore a leased record in place of a different cached one.
  Guarded by Gold `tests/local-model-runtime-llm.test.ts` — `contract C-LEASE-1: a render-only lease replaces a different cached draft text of its task instead of failing`.
  Cache ownership/replacement now lives in `@nominy/babel-inference-runtime/runtime`;
  core supplies record validation and rendering. The rule and its guarding assertions are unchanged.
- **C-TEXT-2 — A runaway LLM draft row is replaced by its CTC text, and counted.** The stored text of every LLM row comes from `@nominy/babel-inference-core/e2e-record` `llmRowText` (runaway test `isRunawayLlmText`, numeral consistency `e2eLlmNumeralText` from `e2e-text`, the "Unnecessary ё" rule `unnecessaryYoText`); `@nominy/babel-inference-runtime/runtime` passes it the pipeline's text-decoder diagnostic, which reports `ctcFallbackRows`.
  Guarded by Gold `tests/local-model-runtime-llm.test.ts` — `contract C-TEXT-2: a runaway LLM row is drafted from its CTC text and counted; other rows keep the decoder text under the ё rule and numeral consistency`
  and here by `packages/babel-inference-core/test/e2e-record-llm.test.ts` — `contract C-TEXT-2: an LLM row keeps the decoder text under the ё rule; a runaway row is stored as the row CTC text and counted` and `packages/babel-inference-core/test/e2e-llm-numerals.test.ts`.

### Note — 3+ speaker peer rule (experimental, not a contract rule)
`@nominy/babel-inference-core/e2e-segmentation` `segmentationPeer` keeps the one/two-lane peer unchanged (packed head
and edge inputs byte-identical, tested in `test/e2e-segmentation.test.ts`) and, for three or more lanes, applies the
caller's explicit `MultiPeerMode`: `'silent'` (each lane as if timed alone) or `'loudest'` (per-frame loudest other
lane). Gold exposes it as the “3+ speaker drafts” setting; see the README.

A change here that breaks a consumer contract test is a defect here, not in the consumer test.
