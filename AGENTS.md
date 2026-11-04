# Agent rules — Babel Inference

## Contracts (CONTRACTS.md)

- CONTRACTS.md lists this repo's numbered user-facing rules (`C-…`) and the consumer rules implemented here; each names the tests that guard it, named `contract <ID>: …`.
- Never change, weaken, skip, or delete a `contract` test or a CONTRACTS.md rule without the user's explicit approval in the conversation. A failing contract test means the code is wrong until the user says otherwise; "make the tests pass" is not approval.
- If a bug fix or feature conflicts with a rule, stop and ask the user before changing behaviour. Do not narrow a rule or its test to fit a fix.
- Every behaviour change lists the affected rules in its commit message (`Contracts: C-LEASE-1`, or `Contracts: none`).
- A new user-facing guarantee is added as a rule plus a `contract` test in the same commit.

## Behaviour-preserving moves

- Code moved here from a consumer keeps its exact semantics: record JSON key order, sample/frame clocks, token ids, error classes and messages. Real-model A/B (timing and draft outputs byte-identical) gates every pure move.
- `@nominy/babel-inference-core` never imports ONNX Runtime or browser extension APIs (`chrome.*`); callers inject worker factories, release provenance and resource loaders.
