# Reusable SlimSAM session

The explicit `createSlimSamSession` API retains one loaded pinned model/processor and one immutable Blob's encoder output. Same-object repeat selections reshape the new prompt and invoke only the mask decoder; replacement Blob releases old embeddings and re-encodes. The one-shot public API wraps a fresh session and disposes it. No model loads at import. The caller serializes requests, disposes idle sessions and terminates dedicated workers for cancellation. Input, output and embedding tensors have explicit ownership/disposal; no claim of measured browser heap plateau.

RED-first tests cover repeat/replace/dispose, input and output tensor disposal, invalid prompts before loading, busy rejection and partial initialization failure. Package 23 tests passed, package typecheck and full pnpm verify passed (including packed external consumer, architecture boundaries, qualification and build).

Real Chromium synthetic 128x128 image experiment; first separate run and checked-in Node Playwright smoke both passed:

| Operation | Run 1 ms | Run 2 ms |
|---|---:|---:|
| Initial session select | 11146 | 13830 |
| Same image/point | 144 | 161 |
| Same image/new point | 136 | 144 |
| Replacement image | 5887 | 6256 |
| Repeat replacement | 129 | 131 |
| Independent same point | 6388 | 7387 |
| Independent alternate point | 6243 | 6523 |
| Independent replacement | 6429 | 6453 |

All corresponding candidate masks (per-mask SHA-256, dimensions, scores and nonzero counts) matched between session and independent calls. First square also matches previous Veyax one-shot evidence. The independent calls include load and disposal; warm repeated selections skip encoder and load, but timings include postprocessing. These are two desktop CPU/WASM synthetic trials, not a benchmark for all artwork or device types. Source Blob identity is intentional; repeated structured-clone messages need a worker-held Blob rather than assuming clone identity. No downstream runtime adoption, GPU comparison, memory stress or offline startup claim at this provider checkpoint.

Repro: `node scripts/slimsam-session-browser-smoke.mjs` from repo root.
