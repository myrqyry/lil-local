# Jeveration candidate — 2026-12-10

Status: reusable package and production playground worker with local
text-to-image qualification using sequential ONNX graph loading. Not a
persistent-resident, real-time or OBS pipeline.

## Source and assets

- [Paper](https://arxiv.org/abs/2611.24738) and [official inference code](https://github.com/Carol-lyh/Jeveration).
- [ONNX export](https://huggingface.co/linoyts/Jeveration-int8-ONNX/tree/687b4fe9993ade3525b54056708406152333bd27) and [WebGPU worker source](https://huggingface.co/spaces/linoyts/Jeveration-WebGPU/tree/58726ce39396d4ea1f3d516c62319e6c441cb7e3).
- [Pinned publisher asset inventory](2026-12-10-jeveration-onnx-assets.json): 35 files, 6,257,180,430 bytes (5.83 GiB). LFS SHA-256 and small-file Git blob IDs are publisher metadata, not local hash verification. Git blob IDs are not raw file SHA-1 digests.
- [GGUF port](https://huggingface.co/Meshwa/Jeveration-GGUF/tree/d1dc311e14c59ea7cb520d8aa4d8849c17c0ec99): Q4_K_M backbone alone 2,741,241,920 bytes; custom llama.cpp helper plus Python/decoder, not a standard chat GGUF or a verified native GPU pipeline.
- Apache-2.0 is declared by the official repository and ONNX export; review component notices (Qwen, TA-TiTok, CLIP) before redistribution.

## Actual browser source observations

The ONNX export supports text-to-image only. It uses Qwen token embedding,
128 seeded decision-token embeddings, eight sequential backbone graph chunks,
image-code logits and sampling, plus CLIP guidance and TA-TiTok RGB decoding.
All exported graph interfaces use FP32 per the model card; weights mix INT8,
INT4 and FP16. Output is fixed 512 x 512 RGB. No image input, depth conditioning
or dense prediction graph is present in this export.

Upstream browser worker uses ONNX Runtime Web 1.31.1 via a CDN and explicitly
requires WebGPU shader-f16. It constructs all graph sessions eagerly, retains
them for generation, and queues only the newest pending prompt. It does not
implement acknowledged unload, cancellation, or explicit session release.
Its asset resolver defaults to mutable main; its runtime and tokenizer imports
use CDN URLs. Its xoshiro random-state initializer maps seed 0 and seed 1 to
the same state. The exporter reports CPU code agreement with PyTorch on four
prompts, not measured WebGPU performance on our GPU.

## Integration decision and qualification gates

Use the existing Lil Local explicit local asset acquisition, worker lifecycle,
workspace admission, and receipt mechanisms. Do not add a model-list entry
claiming runtime support until it works. Do not embed the upstream hosted demo
or silently fall back to cloud/CPU. Pin all asset and runtime revisions, host
runtime/tokenizer locally, validate graph external-data paths and verify file
integrity before use. Preserve seed semantics explicitly; document any
difference from upstream or PyTorch. Bound load and generation requests, reject
stale outputs, retire all sessions and tensors on error/unload.

The observed desktop RTX 2070 SUPER had 8192 MiB VRAM, 5777 MiB free at
inspection. The serialized weight footprint alone is larger than that free
memory; actual residency can differ and is unmeasured. Do not infer a VRAM
requirement from disk bytes alone. The source loads all sessions eagerly.
Qualify shader-f16, buffer limits, actual execution provider and cold/warm
latencies, peak VRAM/RAM, real nonconstant image output, seed repeatability,
prompt change, cancellation, offline reload and retirement. If eager loading
fails, measure sequential chunk residency or additional quantization rather
than automatically retrying on another backend. Stage test weights on a
user-approved spacious drive; do not fill the system disk.

For LLL.Sight, the existing VisionEngine / LatentEngine factory and image
generator worker provide the integration seam. A separate Jeveration backend
would expose only supported capabilities (no arbitrary resolution, diffusion
steps or CFG). Do not route through Stable Diffusion or mislabel the T2I graph
as an image-to-image model. The official PyTorch pipeline supports depth/edge
conditioning and dense prediction, but those require separate conversion and
qualification. Its depth maps use bright = near; validate polarity against
Sight before connecting any future conditional graph. Keep inference off
the render thread and retain the last valid texture on error.

## Real Chromium component qualification (subsequent pass)

On NVIDIA RTX 2070 SUPER / Turing, Chromium reported non-fallback WebGPU,
shader-f16, maxBufferSize 4,294,967,292 and maxStorageBufferBindingSize
2,147,483,644. Used the existing local ONNX Runtime Web 1.31.1 from
decision-onnx. The test served only explicit assets/runtime files over
loopback and blocked external browser requests. Four files (533 MB)
were downloaded to temporary Windows-drive storage and verified against
the pinned SHA-256 manifest. All temporary model files were removed.

| Component | Load ms | First run ms | Warm repeat ms | Changed-input ms |
| --- | ---: | ---: | ---: | ---: |
| Decision embedding alone | 619.8 | 101.8 | 13.9 | 10.8 |
| Decision embedding with first chunk loaded | 698.3 | 176.3 | 10.3 | 8.6 |
| Backbone chunk 0, 160 tokens | 2008.4 | 638.9 | 101.1 | 100.6 |

Decision output shape [1,128,2560]; backbone output [1,160,2560].
The backbone input combines 32 synthetic prompt embeddings with 128
actual decision embeddings. Both outputs were finite and nonconstant;
identical inputs gave max absolute delta 0, changed state gave delta
3.0390625 for decision and 42.56768798828125 for backbone. No page errors
or external requests. ORT reported Sin/Cos constant-folding warnings and
some nodes not assigned to the preferred provider: WebGPU was requested
and real hardware identified, but per-node GPU placement is not proven.
Timings include output readback; do not extrapolate the complete model or
compare directly to the paper. No model image, worker execution, peak
residency, CPU comparison, or offline persistent cache verified.

Reproduce with the four exact manifest files at their listed relative paths:
`node scripts/jeveration-component-browser-smoke.mjs /path/to/assets backbone`.
Decision-only mode requires just its graph and external data. Script performs
local size/SHA-256 checks before starting the browser, rejects missing files,
checks repeatability/input sensitivity, and releases its sessions. No
production package or dependency changes. Next qualify the remaining seven
chunks and decoder/head with bounded residency and actual tokenizer inputs,
then require real image output before registering a runtime candidate.


## Complete local image generation (sequential sessions)

Downloaded and individually verified all 35 manifest files (6,257,180,430
bytes) and the pinned upstream orchestration script (Git blob
e841e23f57f1631f6da5c96c3ef82a701110d0a3). Retained the verified asset cache
on a spacious secondary drive to avoid repeated multi-GB downloads; no
weights or generated image added to Git.

Run `node scripts/jeveration-image-browser-smoke.mjs <asset-directory>
<new-output.png> [prompt]` with the pinned upstream `jeveration.js` beside
the assets. The script verifies file sizes and publisher SHA-256 or Git
blob hashes before opening Chromium. It uses the existing local ORT Web
1.31.1 and Tokenizers 0.2.0, and serves only allowlisted files via loopback.
The upstream pinned source is adapted in memory: replace eager graph
session creation with per-graph load/run/readback/release and replace
the tokenizer CDN import with its exact local package. No upstream
math or seed change. Missing assets rejected before browser startup.

Actual prompt: "a small red cabin beside a turquoise lake, mountains and
pine trees, digital illustration", seed 42. On identified NVIDIA Turing
WebGPU with shader-f16, all 13 graph invocations completed; the 512 x 512
RGB output used all 256 intensity values and all 128 sampled codes were
in [0,8191]. Opened the PNG visually: coherent stylized cabin, turquoise
lake, pines and snowy mountains matching the prompt. PNG integrity checked
with Pillow; 597,362 bytes, SHA-256
1338a9e5bc180e91a74e0bfd93fcc0bdc0459d9fe7686db249528fccb8467528.

| Stage | ms |
| --- | ---: |
| Seed decision embedding | 724.7 |
| Text inputs | 1134.6 |
| Eight backbone chunks, including load/release | 16800.9 |
| Image head | 2726.4 |
| Sample | 3.8 |
| CLIP + image decoder | 3340.7 |
| Total generation | 24739.2 |

Wall time including hashing/browser setup and teardown: 35.86 s. One
live graph session at a time; CPU readback between graph sessions, not a
guarantee of native GPU memory reclamation or quantified peak residency.
No page errors or external browser requests. ORT reported provider
placement and constant-folding warnings; actual per-node placement is
not proven. This is one genuine image, not a repeatability, quality
benchmark or prompt-edit consistency test. No full repo verify run
(only standalone syntax, missing-assets rejection, real browser smoke,
PNG verification and diff checks); no production package or dependency
changes. Next: reusable adapter with explicit worker lifecycle,
cancellation and admission, plus measured optional resident groups to
reduce the dominant graph-loading cost. Separately qualify the official
conditional graphs before Sight image-to-image integration.


## Reusable package qualification

Added `@lil-local/jeveration` with explicit caller-owned asset reader,
35-file pinned integrity manifest, exact ORT and tokenizer dependencies,
public session API and cooperative single-job cancellation/disposal.
Every asset read checks its size and digest. No model acquisition on
construction and no automatic alternate backend. Source math preserves
upstream browser sampling (including seed 0/1 alias). Inspection of
the real graph ABI and initial failing full-package attempt corrected
the last backbone chunk's 128-token slice and CLIP's 768-channel output.
Seven focused tests pass (lifecycle, sampling, asset manifest and
integrity). The package mode of the full-image smoke bundles the actual
public TypeScript entrypoint; it injects locally hosted ORT 1.31.1
and blocks all non-loopback requests.

`JEVERATION_PACKAGE=1 node scripts/jeveration-image-browser-smoke.mjs
<asset-directory> <new-output.png>`

Real package execution on the same hardware generated the same
prompt/seed 42 in 27,397.7 ms (33.01 s including external preflight).
All 13 graph sessions reported release. 128 sampled codes matched
the reference exactly; Pillow RGB comparison and PNG SHA-256 both
matched exactly. No page errors or external browser requests; ORT
constant folding and placement warnings remain. Cancellation is
unit-tested, not verified during an actual native graph run; worker
and playground integration are still pending. No residency/peak
VRAM benchmark or broader quality evaluation. Retained model/image
artifacts on the secondary drive, not in Git.

Full `pnpm verify` exited 0, including packed external-consumer import,
peer metadata, typecheck, contract tests and build for Jeveration.


## Playground worker and local directory integration

Added Jeveration under Vision & image / Generate images. The directory
picker requires the 35 expected files and exact sizes before enabling
generation; individual bytes are hashed during inference by the package.
File handles are cloned to a dedicated module worker without reading
all weight buffers on the UI thread. ORT Web 1.31.1 WASM variants are
self-hosted at an isolated runtime path. No automatic model downloads
or new dependency versions. Each job holds the existing page-local
workspace admission lease until its worker reports that the session
has retired; a crash or unacknowledged retirement poisons admission
until reload. Cancellation is cooperative, and the last successful
image remains visible. A three-minute job deadline fails closed.
Directory selection is not persisted, and model acquisition remains
manual; choose the pinned directory again after navigating/reloading.

Production Chromium smoke against the actual cached checkpoint:
catalog search, directory selection, real worker started only by
Generate, cancellation clicked after a backbone running progress event,
acknowledged retirement and no cancelled image, then successful
regeneration of the default seed-42 cabin prompt. All 13 graphs
completed, preview PNG and downloaded PNG matched reference SHA-256
1338a9e5bc180e91a74e0bfd93fcc0bdc0459d9fe7686db249528fccb8467528.
Two actual worker instances, no external browser requests or uncaught
page errors. Total smoke wall time 30.52 s, including both jobs and
browser setup. Exact native-operation interruption is not proven;
the running event is emitted immediately before session.run and
cooperative cancellation waits for cleanup. ORT placement/constant-
folding warnings remain. Unit tests cover directory mapping, missing/
duplicate/wrong sizes, admission blocked until cancellation acknowledgement,
and fail-closed crash handling. Catalog registration test added.
Full pnpm verify passed, including packed compatibility and production
build. Reproduce after build:

`node scripts/jeveration-playground-browser-smoke.mjs <asset-directory> <reference.png>`

No resident graph optimization, GPU peak residency measurement,
browser persistence/download integration, native Sight or conditional
generation yet.


## Residency negative result and bounded host read-ahead

On the RTX 2070 SUPER, the initial sequential package benchmark completed
in 27,128.2 ms. Tried an explicitly selected two-backbone-graph resident set
(under 1 GiB serialized weight budget) in the same browser after the
baseline. It failed at chunk 5 with VK_ERROR_OUT_OF_DEVICE_MEMORY.
Tried only chunk 0 resident in a fresh browser; it failed during the head
stage with the same Vulkan error. Device-wide nvidia-smi sampled every
200 ms recorded peak 7,782 MiB used, minimum 16 MiB free (139 samples).
After closing the experimental browser, free memory recovered to 5,751 MiB.
These are device-wide samples, not per-process allocations or guaranteed
peaks; serialized weights are not GPU memory requirements. The first
experiment may also include residual allocator state from the baseline.
Do not ship resident graphs on this evidence. The rejected prototype was
removed from the runtime; its exact experimental patch is preserved outside
Git on the secondary drive (relative to commit 3f1c20e):
`2026-12-10-residency-experiment.patch` (locally retained evidence, not distributed)
SHA-256 edb2db76f92604b796d5f76ebe1f9c581c07137977ab8249a819c7fc27fa969d.

Instead added opt-in `prefetchBackbone: true` to the package API: one
verified next backbone graph read concurrently with the current session's
load/run/release. Never overlaps GPU sessions, stages no prediction head or
decoder, limits extra serialized staged bytes to 512 MiB, and drains the
pending read on error/abort before retirement. The asset reader must be
concurrency-safe; no change to the playground default. Unit tests cover
schedule, one pending read, failure propagation, drain and disabled mode.

Actual local package Chromium smoke with read-ahead: 26,103.9 ms generation,
31.66 s overall process wall time. All 13 sessions released, no page errors
or external requests, PNG exactly matches reference SHA-256
1338a9e5bc180e91a74e0bfd93fcc0bdc0459d9fe7686db249528fccb8467528.
Compared with the single sequential observation of 27.128 s this is a
1.024 s (3.8%) reduction, not a controlled repeated benchmark or evidence
of peak memory improvement. Reproduce with:

`JEVERATION_PACKAGE=1 JEVERATION_PREFETCH=1 node scripts/jeveration-image-browser-smoke.mjs <asset-directory> <new-output.png>`

Further work: measure per-stage load/compile/dispatch, test multiple prompts
and actual read-ahead cancellation in worker, and investigate smaller native
quantized graphs for Sight. Do not increase GPU residency based on file size.

Full `pnpm verify` passed after the read-ahead changes (11 package tests,
packed consumer checks, runtime qualification suite and production builds).


## Native CUDA qualification (standalone; not yet a Sight backend)

The existing Sight installation supplies ONNX Runtime 1.30.0 with a
working CUDA 13 provider. Its installed shared library was used directly,
with the checkout's ORT 1.17.1 C++ headers (the C API version negotiation
worked for this test). No installed library or Sight checkout was modified.
The GGUF port remains a separate option: its custom llama.cpp two-pass
helper and Python decoder pipeline are not drop-in GGUF inference. The
same verified ONNX export is sufficient for native text-to-image.

Added a reproducible standalone native C++ qualification and input
preparation using the existing browser package's exact RNG and tokenizer.
All 35 pinned model assets are verified before execution. One graph
session at a time, explicit CUDA provider, 4 GiB CUDA arena configuration
(not a total memory limit), CPU readback between sessions, no alternate
whole-pipeline retry. ORT profiling confirms actual CUDA node execution
in every one of the 13 graphs; the eight backbone graphs also execute
CPU nodes (289 recorded events each). The other five graphs show only
CUDA provider node events in the recorded profiles. Provider event counts
are not a measure of time or total GPU utilization.

| Run | Native generation |
| --- | ---: |
| Cabin, seed 42 | 4.506 s |
| Cabin, same seed/input, fresh process | 4.586 s |
| Octopus playing piano on the moon, seed 42 | 4.517 s |
| Reproducible wrapper, cabin | 4.720 s |

The first three generation measurements exclude input tokenization, asset
hashing, compilation and process setup, and include graph loads, runs,
readback, profiling and retirement. Compared with the earlier 27.128 s
browser sequential observation, the first native run is about 6.0x faster;
not a controlled repeated browser-vs-native benchmark. On the repeat,
39 device-wide memory samples showed peak 2,891 MiB used and minimum
4,907 MiB free. Sampling may miss peaks; this is not process-specific
allocation accounting. Both native repeats and wrapper output have
identical RGB bytes and all 128 codes. The changed prompt produced distinct,
visually coherent output. Native cabin visually matched the intended
scene but is NOT pixel-identical to the browser output: mean absolute
RGB channel difference 7.476/255. Cross-provider exact parity is not
claimed. The prior browser reference remains valid.

Reproduce with explicit local paths (Node 24, C++17 compiler, Python/Pillow
and existing installed ORT/CUDA dependencies):

`scripts/qualify-jeveration-native.sh MODEL_DIR ORT_INCLUDE_DIR ORT_LIBRARY NEW_OUTPUT_DIR [PROMPT]`

The wrapper rejects malformed input before running, verifies model assets,
compiles the standalone harness, checks CUDA provider events for every
graph and emits a PNG, raw RGB/codes, profiles and receipt. All actual
native runs passed. Scratch work was staged on the secondary drive,
and the original evidence is retained under
the local qualification output directory (not distributed).
No new package versions, network model downloads, production runtime
changes, plugin installation or push. Full pnpm verify was not rerun:
only new standalone qualification scripts were added; real native
compilation, negative input checks, repeatability, changed-prompt output,
wrapper, profile verification and diff checks passed.

Next: separate production native engine using the existing Sight worker
and factory seams, with tokenizer/RNG support and explicit capability
gating for fixed 512x512 T2I. Validate native cancellation, cleanup,
admission and packaging before exposing it in OBS. Existing dirty Sight
worktree was left untouched. Conditional generation still needs a
different verified export; this is not an image-to-image or real-time
effect backend.
