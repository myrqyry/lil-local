# Priority enhancement qualification — 2026-12-10

The ten selected MVPs from the enhancement catalog are implemented. This
record qualifies the stated slices, not all 100 catalog entries, all models
or all target devices. The original implementation checkpoints and detailed
handoffs remain in [ACTIVE_WORK](../../ACTIVE_WORK.md).

| ID | Implementation checkpoint | Evidence | Remaining boundary |
| --- | --- | --- | --- |
| E-21 | `e02f392` scoped tensor ownership | Six new regressions; actual CREPE Chromium inference and CSV | Not every adapter/backend or a native memory benchmark |
| E-41 | `d0702fd` incremental SHA-256 | 62 inference-core / 20 browser-cache tests at checkpoint; independent SHA-256 comparison, corruption rejection | No multi-GB memory benchmark; optional injected factory |
| E-51 | `aed742a` verified checkpoint persistence | 31 storage / 62 pipeline tests; native Cache Storage fixture, 2,097,165 bytes; reload without repeat network; corrupted stream not committed | LFM Instruct/Thinking integration; no real large LFM inference, OPFS streaming or Gemma persistence qualification |
| E-01 | `d5267c5` unified v2 receipts | Generic LiteRT, Pix2Pix, D1 UI integration; actual CREPE JSON export | Not all dedicated panels; no new real Pix2Pix/D1 inference |
| E-81 | `d5267c5` environment and provenance | 17 receipt/proof and 10 capability tests at checkpoint; actual CREPE graph digest, WASM capabilities; telemetry rollover handling | Page adapter availability is not GPU placement; auxiliary artifacts and D1 digest may be unknown |
| E-22 | `de8256f` classic worker offload | Three RPC / seven runtime context tests at checkpoint; actual CREPE worker/direct inference, same-page cached reload and responsiveness | Explicit WASM audio/text production routing; not every eligible model, GPU/WebNN/vision or Vite dev worker path |
| E-31 | `542bca0` bounded microphone audio | Four new regression tests; 19 package tests at checkpoint; count/sample limits, reserved flush and overflow reporting | No new real microphone overload test; rejection can make transcript incomplete |
| E-32 | `9002ba8` workspace residency | Five gate tests / 18 managed-runtime tests at checkpoint; delayed Gemma worker protocol fixture into real CREPE | Four covered workspaces, not all panels; no VRAM measurement or physical reclamation proof |
| E-52 | `139d738` storage inventory | 24 browser-cache / 32 storage tests; actual Chromium Cache Storage and OPFS fixtures, quota, confirmation, scoped removal, mobile width | Metadata sizes, not disk measurement; no large-model inventory or cross-tab writer benchmark |
| E-100 | `47f4724` cooperative inference cancellation | 56 inference-core tests at checkpoint; pre-abort, forwarded signal, late result suppression and settlement-aware disposal | No native preemption guarantee |

Each checkpoint passed full `pnpm verify` during implementation. Counts
above refer to the corresponding checkpoint, not the cumulative test suite.

## Real CREPE browser verification

Production Chromium 158 on Linux, explicit WASM, actual 44,526,768-byte
`crepe_full_fp16.tflite` from
[litert-community/CREPE-pitch-LiteRT](https://huggingface.co/litert-community/CREPE-pitch-LiteRT).
Independent SHA-256:
`0d83823c1a538ae7454d04bc872bab92bcb9b20f731145d95203c37121cdc077`.
Matching installed LiteRT.js 2.6.0 WASM/JS served via test interception.
No fake CREPE model or inference.

The 0.30-second tone/silence fixture produced 30 contour frames, 12 voiced,
17 graph invocations and 440.2071 Hz at the middle sample. CSV and schema-v2
receipt matched expectations; the observed graph digest matched the
independent SHA-256. WASM SIMD/JSPI available, threads unavailable;
headless WebGPU adapter unavailable. Both worker and direct paths
unloaded/reloaded in the same page with only one model download.
The Gemma-to-CREPE retirement test uses a controlled Gemma worker protocol
fixture, not actual Gemma inference.

Ten seconds of actual audio yielded 1,000 contour frames:

| Measurement | First run | Repeat |
| --- | ---: | ---: |
| Wall time (ms) | 73,619.5 | 65,556.4 |
| Animation-frame intervals | 4,409 | 3,933 |
| p95 interval (ms) | 16.8 | 16.8 |
| Maximum interval (ms) | 50.0 | 16.8 |
| Strict maximum under 50 ms | Fail | Pass |

The first run coincided with verification and other machine work; repeat
ran without our simultaneous verification build. This is UI responsiveness
evidence, not inference throughput improvement or real-time audio inference.
The longer run exceeds the telemetry ring and the receipt correctly marks
the observed suffix incomplete. No aggregate inference timing is invented.

## Reproduce

From the repository root, install dependencies, run the full verification
gate and provide the actual independently verified model file:

```sh
pnpm verify
CHROMIUM_PATH=/usr/bin/chromium node scripts/crepe-browser-smoke.mjs /path/to/crepe_full_fp16.tflite
CREPE_RESPONSIVENESS=1 node scripts/crepe-browser-smoke.mjs /path/to/crepe_full_fp16.tflite
CREPE_DIRECT=1 CREPE_RELOAD=1 node scripts/crepe-browser-smoke.mjs /path/to/crepe_full_fp16.tflite
CREPE_ADMISSION=1 CREPE_RELOAD=1 node scripts/crepe-browser-smoke.mjs /path/to/crepe_full_fp16.tflite
CHROMIUM_BINARY=/usr/bin/chromium node scripts/playground-ui-smoke.mjs
CHROME_PATH=/usr/bin/chromium node scripts/streaming-model-cache-browser-smoke.mjs
```

Browser storage smoke tests use isolated browser contexts and deterministic
fixtures. They do not delete user browser data. The large CREPE checkpoint
is not included in Git. See [current local execution](../local-execution.md)
for supported behavior and remaining boundaries.
