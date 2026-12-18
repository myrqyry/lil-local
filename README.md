# Lil Local

**Small footprint. Real local inference.**

A local-first browser inference lab, model launcher, runtime qualification workspace, and reusable LiteRT.js ecosystem.

Lil Local is both the interactive browser app in `apps/playground` and the
reusable `@lil-local/*` library family. The app and packages are two faces of
the same project.

The goal is simple: **prove a capability once, package it once, and consume it
everywhere** instead of rebuilding browser inference plumbing in every app.

Lil Local is built around a deliberately boring workflow:

1. browse models without triggering a download
2. explicitly acquire the model you want, then load it or open its workspace
3. see which backend really resolved
4. run preflight and real inference
5. capture enough evidence to reuse that working path elsewhere

The workspace covers text, retrieval, speech, audio, vision, OCR, image
embeddings, video classification, and related local inference workloads.

## Model workspaces and qualification

The model catalog includes reusable MediaPipe, LiteRT, ONNX and task-specific
workspaces. Source integration and catalog registration do not establish
real-device inference qualification.

| Workspace / capability | Evidence |
| --- | --- |
| **Live Vision** | Opt-in webcam / still-image UI with nine MediaPipe frame processors (including Selfie Segmenter) and Depth Anything V2 Small as a tenth option. Real Chromium output verified for Selfie and Q8 depth. |
| **Depth Anything V2 Small** | Pinned ONNX, Q8/WASM: real browser depth output. One observed CPU frame took **2,636 ms**; FP16/WebGPU is selectable but unqualified. |
| **Interactive masks** | MediaPipe MagicTouch V2 browser-qualified for still-image strokes; separate optional quantized SlimSAM-77 library path with real browser mask output. Neither is a verified real-time segmentation tracker. |
| **Audio / text / retrieval** | Reusable MediaPipe, LiteRT and ONNX packages with per-model qualification records; Audio8 is a **candidate manifest**, not a ready TTS engine. |

**Gemma 4** uses the local LiteRT-LM 0.19.0 classic worker with matching
self-hosted WASM. Full E2B (2.59 GB) and E4B GPU (3.31 GB) have recorded
text, image and WAV inference with GPU vision and CPU audio; the distinct
2.01 GB E2B Web and 2.97 GB E4B Web artifacts are text-only. The full
E4B (3.66 GB) artifact is experimental: recorded browser loading aborts.
The panel provides chat history, a New chat control, optional thinking
and native token counts; zero speed readings are reported as unavailable.
See [Gemma variant evidence](docs/README.md#gemma-4-browser-integration)
for device/input limits. Catalog acquisition and local-file loading are
separate paths; downloading a checkpoint does not qualify inference.

### Jeveration: local image generation and scene analysis

Use **Download** on the Jeveration catalog row to acquire the 35 pinned
base files (6,257,180,430 bytes), or open its workspace and select a matching
local model directory. A complete base download supplies the generation
worker without a directory selection in split-folder mode. Conditional
editing requires the additional local conditional assets; segmentation,
depth and normal prediction require the dense assets and shared vision
encoder. The complete 74-file bundle is an alternative local import path.
See the [Jeveration package guide](packages/jeveration/README.md#playground-acquisition)
for exact folder requirements and evidence limits.

### Jeveration: optional pixel-art restoration

Open Jeveration and use the Pixel art restoration panel to recover a pixel grid from a local still PNG/JPEG or select the last generated RGB image. Choose automatic detection or fixed dimensions, review the separate preview, and save the native PNG. A cancellable local worker preserves the original image and numerical scene maps. Uploaded-image restoration needs no model download or cloud service. Exact 48×48 sprite recovery and PNG export passed in real Chromium; full `pnpm verify` passed. Animated restoration and live model generation-to-restoration remain unqualified. [Evidence and limits](docs/verification/2026-12-13-pixel-restoration.md).

### MediaPipe Universal Embedder + Semantic Retriever

The opt-in `@lil-local/retrieval-mediapipe` package turns the
[official MediaPipe Web Samples](https://github.com/google-ai-edge/mediapipe-samples-web)
Universal Embedder and Semantic Retriever into **one reusable, cold-loaded
model session**. It supports real text/image/audio embedding and a local
in-memory semantic index, using one shared native provider rather than a
separate model per task. The playground accepts an explicit `.litertlm`
file or URL; the pinned official 165 MB text model has been qualified
in Chromium with **768-dimensional text embeddings** and native text
search. Image/audio model execution requires separately selected
Text-Vision/Omnimodal weights and is not claimed qualified.
See [usage](packages/retrieval-mediapipe/README.md) and
[source-to-substrate verification](docs/verification/2026-11-04-mediapipe-samples-retrieval.md).

### MediaPipe Audio as a reusable substrate

The opt-in `@lil-local/audio-mediapipe` package provides real MediaPipe
Tasks Audio APIs for pinned **YAMNet** sound classification, existing
**Parakeet** speech transcription, and optional caller-selected LiteRT-LM
**TTS**. The playground now consumes the shared Parakeet loader and can
run local YAMNet classification; its real-browser inference is covered by
`pnpm test:audio:browser`. Other projects import the same package rather
than duplicating the task SDK. Neither Parakeet nor TTS are claimed to have
passed large-model real inference yet. See
[usage](packages/audio-mediapipe/README.md) and
[verification](docs/verification/2026-11-04-mediapipe-audio-substrate.md).

### Language identification as a reusable text substrate

`@lil-local/text-mediapipe` adds Google's **315 KB SHA-256-verified
MediaPipe Language Detector** with scored, native language codes.
It uses a separate opt-in text playground, without automatic
translation, TTS voice selection, transcript modification or
camera permissions. Real Chromium classified English (`en`),
Spanish (`es`) and Japanese (`ja`) samples correctly, using
the actual model and the MediaPipe WebGL delegate. **WebGL is not
WebGPU**, and three passages do not establish language-recognition
accuracy in general. The native detector is cold until explicit
load, and an external packed consumer uses the same public API.

See [package usage](packages/text-mediapipe/README.md) and
[actual model/browser qualification](
docs/verification/2026-11-04-mediapipe-language-detection.md).

### Live Vision — reusable browser conditioning models

**Depth Scene:** after a still-image Depth Anything V2 analysis, choose
the relative depth ordering and build an interactive colored 3D surface.
Orbit, zoom, inspect points or triangles, and export a self-contained GLB
for downstream 3D tools. Uses the exact source/depth pair without additional
inference. The geometry is single-view and nonmetric, not a generated
full world. [Guide and verified Image Blaster import](docs/verification/2026-12-12-depth-scene.md).


The **Live Vision** playground reuses Lil Local's existing opt-in webcam,
still-image input, model selection, bounded frame scheduling, and cleanup.
It was not replaced by a copied ControlNet Live app.

`@lil-local/vision-mediapipe` supplies **nine MediaPipe frame processors**:
face landmarks/blendshapes, hand gestures, body pose/world landmarks,
EfficientDet-Lite0 objects, EfficientNet-Lite0 classification, holistic
face/body/hands, DeepLab V3 semantic *class IDs*, lightweight BlazeFace
face boxes/keypoints, and the **249,537-byte, SHA-256-verified Selfie Segmenter**.
Selfie Segmenter returns caller-owned float foreground confidence, **not**
DeepLab category IDs or instance masks. MediaPipe's optional GPU delegate is
**WebGL**, not WebGPU.

The **tenth Live Vision option** uses `@lil-local/depth-estimation` and pinned
**Depth Anything V2 Small** ONNX. It returns a reusable normalized `DepthFrame`,
not measured distance; the grayscale canvas is only a preview. **Q8/WASM**
produced real 640×640 depth output in Chromium, but the recorded CPU frame
took **2,636 ms**. Explicit **FP16/WebGPU** selection is available but
remains unqualified. Matching ONNX Runtime JavaScript/WASM is copied from the
installed dependency and self-hosted by the playground build. Model weights
still require an opt-in download, with no hidden cloud inference fallback.

The existing camera sampler has an **8.3 FPS ceiling**, not a guaranteed
processing rate. Neither model is claimed to be real-time on Android.

**Still-image experiment workbench:** Every successful opt-in still-image run
can now leave an in-session record (last four runs) with actual load/inference
timing, task/backend, a bounded source thumbnail and result summary. Selfie
and depth outputs retain sampled float values for grayscale previews and an
A/B image split; Selfie confidence cutoffs can be adjusted **without running
the model again**. The source thumbnail is *not* the SDK's internal input
tensor, sampled output floats are *not* the full raw tensor, and camera frames
are never recorded. [Browser qualification and limits](docs/verification/2026-11-08-vision-experiment-workbench.md).
The completed workbench's first slice and other parked candidate work are
[explicitly classified as finished or archived](docs/archive/2026-11-08-experiment-dispositions.md),
not silently left as active experiments.
For the public APIs and reproducible tests see
[Vision package usage](packages/vision-mediapipe/README.md),
[depth implementation](packages/depth-estimation/src/depthAnythingV2.ts),
[ControlNet model browser evidence](docs/verification/2026-11-07-controlnet-models.md),
[original Vision qualification](docs/verification/2026-11-04-mediapipe-vision-substrate.md),
and the [Vision and depth reference](docs/README.md).

### MagicTouch V2 — stateful interactive selection

The opt-in **MagicTouch V2** path in `@lil-local/vision-mediapipe`
uses one 30.5 MB SHA-verified native model to **encode a still image
once, then repeatedly refine its soft mask with include/exclude/lasso
strokes**. A separate playground workbench provides direct on-image
drawing, cumulative strokes, Undo, Clear and model Unload. Unlike
SAM 2.1's existing one-shot point-prompted function, this exposes
a persistent native image session; it **does not replace SAM** or
promise better accuracy. Real Chromium changed selection coverage
from **42.4%** to **8.0%** after a negative stroke, but CPU/WASM
took **several seconds per stroke**. No webcam, app integrations,
hidden model downloads or GPU performance claims.

See [usage](packages/vision-mediapipe/README.md) and
[qualified model/real browser receipt](
docs/verification/2026-11-04-mediapipe-interactive-segmentation.md).

### Small quantized segmentation candidate: SlimSAM-77

`@lil-local/image-segmentation` also exports `selectSlimSamPoint` using
pinned `Xenova/slimsam-77-uniform` Q8 ONNX weights (about **13.15 MiB**
for encoder and decoder combined). Real Chromium returned masks through
the shared package on a game-intro image. That does **not** establish
accurate native SNES sprite extraction, low-latency video segmentation,
or a finished Octobit integration. It remains an opt-in library capability,
not a new Live Vision selector entry.

See the [actual SlimSAM browser qualification](docs/verification/2026-11-07-slimsam77-quantized-browser.md).

For repeated point prompts, `createSlimSamSession` retains the model and
one immutable image Blob's embeddings. The default remains Q8/WASM.
An explicit experimental FP16/WebGPU session requires a hardware adapter
with shader-f16; it never silently retries CPU. See the
[session evidence](docs/verification/2026-11-28-slimsam-session.md) and
[WebGPU qualification](docs/verification/2026-11-28-slimsam-webgpu.md).
The GPU evidence is limited to one tested desktop configuration and
synthetic fixtures; mask ranking can differ between backends.

## What it provides

The execution, integrity, evidence, storage and responsiveness contracts
cover the workspaces specified in their qualification records. See the [current execution and
storage guide](docs/local-execution.md) and [dated qualification matrix](docs/verification/2026-12-10-priority-enhancements.md)
for exact coverage and outstanding qualification.

### Lil Local model library

The catalog separates model inspection, asset acquisition and inference.

- Browse, search, filter and favorite models without initiating a download.
- **Download** acquires required model files without initializing inference
  for ordinary LiteRT graphs, the six LFM variants, four Gemma variants
  and Jeveration's base bundle. **Resume** reuses completed files after
  interruption; **Cancel download** stops the active acquisition. A partial
  managed download does not count as a complete download.
- **Open** selects a workspace; downloaded ordinary graphs offer **Load**
  and loaded ordinary graphs offer **Unload**. Dedicated pipelines without
  an acquisition plan retain their own load/import workflow. Unavailable
  entries remain inspectable but cannot be loaded.
- The **Downloaded** filter uses managed completion state where a plan is
  available; catalog evidence labels describe qualification, not cache state.
- Browser Cache Storage tracks acquired model assets separately from compiled
  in-memory state. Storage inspection covers model-library, OPFS and
  Transformers caches, including unknown sizes and confirmed scoped removal.
- Production explicit-WASM audio/text adapters use a classic worker for model
  execution and preprocessing; other backend/adapter paths and development
  or no-Worker environments retain direct execution.
- Generic LiteRT, Gemma 4, Pix2Pix, D1 and Jeveration share page-local
  residency admission; the guard waits for covered work to retire and does
  not guarantee physical GPU memory reclamation.
- Generic LiteRT, Pix2Pix and D1 export unified schema-v2 session JSON
  after inference; the original LiteRT v1 export remains available. Receipts
  do not promote durable qualification or establish GPU placement.

The [local execution and storage guide](docs/local-execution.md#catalog-acquisition)
explains exact download coverage, cache identity, pinned integrity checks,
quota handling, LFM's **Save verified download** option and specialized
pipeline limitations.

### Workspace appearance

The header offers **Workspace density** (Compact, Normal, Comfortable) and
**Workspace text size** (100%, 110%, 120%). Normal and 100% are the defaults;
preferences persist in local browser storage. Density coordinates catalog
controls, icons and spacing, while text size scales the workspace's text
roles independently. Model-family colors follow the selected tool, with
state-specific contrast fitting and a quiet workspace surface treatment.
Favorites reveal on pointer hover or keyboard focus and remain visible when
starred or on touch devices. Primary actions remain visible. Covered touch
controls retain a 44px minimum height; the Gemma composer responds to focus.
See the [styling contract](apps/playground/src/styles/expressive-ui/README.md)
for implementation scope and verification.

### Lil Local guide

The Tart mascot is bound to real runtime state rather than a separate assistant layer
state machine. It reacts to model selection, download/compile progress, backend
resolution, fallback events, preflight, real inference, and runtime errors.

When enough evidence exists, the UI can show a current-session runtime receipt/path
proof separately from the adapter's durable verification level. A successful session
does **not** silently promote repository verification metadata.

The longer-term product direction is for Tart to turn a proven local runtime path into
an "add this to my app" recipe without guessing from UI state.

### Browser inference substrates

Lil Local is growing beyond LiteRT: `inference-core` now exposes a
`BrowserSubstrateRunner` interface for explicitly loaded browser engines.
The existing real D1 ONNX Runtime Web panel uses it; the established LiteRT
runner remains unchanged. GGUF and other engines remain unqualified candidates,
not silently added dependencies or models.

See [browser inference substrates](docs/web-substrates.md) for implementation
boundaries, evidence requirements, and further paths.

### Portable character playback

[PSD2Live player](packages/psd2live-player/README.md) provides local WebGL/WASM playback of trusted portable rigs, with same-origin embedded speech, vowel, expression, gaze and layered gesture cues. It is a reusable player for host applications, not a model download or character-generation feature in the playground. No character assets are bundled; hardware performance and native OBS CEF remain unqualified.

### Shared LiteRT runtime

`@lil-local/runtime-litert` wraps `@litertjs/core` with the lifecycle and
runtime behavior needed by real applications:

- WebGPU, WebNN, and WASM capability probing
- probed WebGPU feature/subgroup facts feeding pure WGSL kernel-tier routing (`selectWebGpuKernelTier`); routing only, not an execution provider or inference claim
- automatic backend order: **WebGPU → WebNN → WASM**
- strict behavior when a backend is explicitly requested
- compiled-model caching
- concurrent load deduplication
- caller-specific cancellation for deduplicated loads
- safe invalidation of pending loads during model disposal
- named-signature inference
- model preflight with bounded synthetic inputs
- automatic cleanup of temporary preflight tensors and outputs
- shared inference coordination for serialized accelerator work, with independent teardown admission barriers
- awaitable LiteRT-LM worker retirement distinguishing acknowledged cleanup from bounded forced termination ([verification](docs/verification/2026-11-28-worker-retirement.md)); not a GPU memory reclamation guarantee
- compile, inference, fallback, and preflight telemetry
- bounded telemetry history
- tensor helpers and GPU-buffer capability probing
- safe model/runtime disposal, including awaitable detached compilation retirement via `disposeAsync()`
- opt-in reuse of an initialized realm-wide LiteRT module for sequential managed sessions

The existing lightweight `RuntimeContext` contract remains usable by model
packages that only need `loadModel`, `loadNpy`, and `fetchBuffer`. The managed
runtime is additive rather than a replacement for those package contracts.

### Playground dogfooding

The React playground uses `@lil-local/runtime-litert` itself. It does not
maintain a separate private LiteRT loader.

That means runtime behavior exercised in Lil Local is the same behavior intended for
downstream consumers. The UI exposes:

- requested vs. resolved accelerator
- compile timing
- fallback count
- model preflight
- preflight timing and output count
- recent runtime/inference events
- current-session runtime path proof
- durable adapter verification evidence separately from current-session runtime state

Changing the requested accelerator unloads the current model. Lil Local does not
silently recompile or download a different path behind the user's back; loading is an
explicit action.

## Architecture

```mermaid
flowchart TD
    core["@lil-local/inference-core\ncontracts · assets · receipts · validation"]
    runtime["@lil-local/runtime-litert\nLiteRT lifecycle · backends · preflight · telemetry"]
    cache["@lil-local/browser-cache\nOPFS + verified Cache Storage helpers"]
    text["@lil-local/text-gen\nLiteRT-LM / Transformers text generation"]
    encoder["@lil-local/encoder\ntext embeddings · classification"]
    retrieval["@lil-local/retrieval\nColBERT · reranking"]
    kokoro["@lil-local/kokoro\nverified browser TTS"]
    qwen["@lil-local/qwen3-tts\nphased LiteRT TTS"]
    vision["@lil-local/vision-mediapipe\nMediaPipe frame processors"]
    depth["@lil-local/depth-estimation\nONNX depth + DepthFrame"]
    masks["@lil-local/image-segmentation\nSlimSAM / SAM / foreground masks"]
    playground["Lil Local\napps/playground"]
    consumers["external consumers\nPodQast · Live Streamer · future apps"]

    core --> runtime
    core --> cache
    core --> text
    core --> encoder
    core --> retrieval
    core --> kokoro
    core --> qwen
    core --> vision
    core --> depth
    core --> masks
    runtime --> qwen

    vision --> playground
    depth --> playground
    masks --> playground
    runtime --> playground
    cache --> playground
    text --> playground
    encoder --> playground
    retrieval --> playground
    kokoro --> playground
    qwen --> playground

    runtime -. shared inference .-> consumers
    cache -. shared inference .-> consumers
    text -. shared inference .-> consumers
    encoder -. shared inference .-> consumers
    retrieval -. shared inference .-> consumers
    kokoro -. shared inference .-> consumers
    qwen -. shared inference .-> consumers
```

The dependency direction is intentionally generic → specific. Product concepts
such as episodes, stream state, OBS control, game logic, or UI semantics belong
in consuming applications rather than in the shared runtime packages.

## Workspace layout

| Path | Package | Purpose |
|------|---------|---------|
| `apps/playground` | `playground` | **Lil Local** — React + Vite + Tailwind model launcher and qualification UI |
| `packages/inference-core` | `@lil-local/inference-core` | Model manifests, asset resolvers, receipts, capability selection, pure WGSL kernel-tier routing, validation, errors, shared contracts |
| `packages/runtime-litert` | `@lil-local/runtime-litert` | Managed LiteRT.js runtime, capability probing, backend selection, compiled-model lifecycle, preflight, coordination, telemetry |
| `packages/browser-cache` | `@lil-local/browser-cache` | OPFS asset resolvers plus verified URL-keyed Cache Storage downloads (`/verified`) |
| `packages/kokoro` | `@lil-local/kokoro` | Kokoro TTS through `kokoro-js` using q8/WASM |
| `packages/qwen3-tts` | `@lil-local/qwen3-tts` | Phased Qwen3-TTS pipeline over talker, MTP, and codec LiteRT graphs |
| `packages/text-gen` | `@lil-local/text-gen` | `LiteRtLmTextPipeline` over `@litert-lm/core` plus LFM2.5, Gemma 4, and Qwen3 manifests |
| `packages/text-mediapipe` | `@lil-local/text-mediapipe` | Small SHA-verified MediaPipe language-ID model, native text/WASM lifecycle and scored ISO codes |
| `packages/retrieval` | `@lil-local/retrieval` | `ColBertPipeline`, multi-vector embeddings, and late-interaction scoring |
| `packages/encoder` | `@lil-local/encoder` | Text embeddings and token-classification pipelines |
| `packages/image-embedding` | `@lil-local/image-embedding` | Reusable image-embedding package |
| `packages/video-classification` | `@lil-local/video-classification` | Browser video-classification support and runtime checks |
| `packages/depth-estimation` | `@lil-local/depth-estimation` | Canonical `DepthFrame`; existing depth pipelines plus pinned Depth Anything V2 Q8/WASM and experimental FP16/WebGPU |
| `packages/image-segmentation` | `@lil-local/image-segmentation` | Face parsing, SAM 2.1, opt-in quantized SlimSAM-77 point selection and U²-Net foreground-matte candidate |
| `packages/decision-onnx` | `@lil-local/decision-onnx` | Opt-in D1 Omni ONNX WebGPU text-decision slice |
| `packages/jeveration` | `@lil-local/jeveration` | Opt-in 512×512 text-to-image and conditional generation, still-image scene analysis, sequential ONNX WebGPU-requested execution |
| `packages/pix2pix-webgpu` | `@lil-local/pix2pix-webgpu` | Opt-in Rust/Wasm custom WebGPU Pix2Pix U-Net 256 image translation |
| `packages/embedding-litertlm` | `@lil-local/embedding-litertlm` | Opt-in LiteRT-LM EmbeddingGemma 2 WebGPU text embeddings |
| `packages/react-litert` | `@lil-local/react-litert` | React bindings for the managed LiteRT runtime |
| `packages/moderation` | `@lil-local/moderation` | Opt-in Apache-2.0 content-safety classifier (Transformers.js ONNX, WebGPU/WASM) |
| `packages/vision-mediapipe` | `@lil-local/vision-mediapipe` | Nine opt-in frame processors including Selfie person confidence mask, plus separate MagicTouch interactive segmentation |
| `packages/audio-mediapipe` | `@lil-local/audio-mediapipe` | Optional MediaPipe Audio substrate (sound classification, ASR, TTS) |
| `packages/retrieval-mediapipe` | `@lil-local/retrieval-mediapipe` | Optional MediaPipe shared universal embeddings and semantic retrieval |
| `packages/audio8-tts` | `@lil-local/audio8-tts` | Pinned Audio8 Realistic Air asset/provenance profiles; not inference-ready |
| `packages/phonon` | `@lil-local/phonon` | Browser-first ONNX Phonon TTS adapter synthesizing 24 kHz PCM |
| `packages/psd2live-player` | `@lil-local/psd2live-player` | Local portable rig playback, static export and embedded performance cues |
| `packages/nemotron-asr` | `@lil-local/nemotron-asr` | Shared Nemotron 3.5 ONNX browser ASR worker, audio features and public client |
| `packages/privacy-filter` | `@lil-local/privacy-filter` | Opt-in browser-local PII detector (OpenAI Privacy Filter, ONNX) |
| `packages/sharp-onnx` | `@lil-local/sharp-onnx` | Experimental browser-only ONNX/WebGPU SHARP 3D Gaussian splat adapter |
| `examples/minimal-kokoro` | `@lil-local/example-kokoro` | Minimal standalone Kokoro browser example |
| `examples/minimal-qwen3-tts` | `@lil-local/example-qwen3-tts` | Minimal Qwen3-TTS example and compatibility harness |

Workspace globs cover `apps/*`, `packages/*`, and `examples/*`.

## Quick start

Requirements:

- Node.js 22+
- pnpm 11+

```bash
pnpm install
pnpm dev
```

The development command starts Lil Local from `apps/playground`.

### Native LiteRT-LM tool proposals

The existing shared browser worker exposes native function calling through
`generateWithTools`. This uses the SDK's tool declarations and constrained
decoding rather than teaching a model to emit an arbitrary JSON action plan.

```ts
import {
  createClassicLiteRtLmWorkerClient,
  type LiteRtLmWorkerTool,
} from '@lil-local/text-gen/litertlm'

const client = createClassicLiteRtLmWorkerClient()
try {
  await client.load(localModelFile, {
    engine: 'litert-lm',
    wasmBase: new URL('/vendor/litert-lm-0.19.0/', location.href).href,
  })
  const tools: LiteRtLmWorkerTool[] = [{
    name: 'record_answer',
    parameters: {
      type: 'object',
      properties: { answer: { type: 'string' } },
      required: ['answer'],
    },
  }]
  const result = await client.generateWithTools('What is 17 times 19?', tools, undefined, {
    enableThinking: false,
    enableConstrainedDecoding: true, // default for native tools
  })
  console.log(result.text, result.toolCalls)
} finally {
  client.dispose()
}
```

Use the already-qualified full E2B or GPU E4B checkpoint. The result is a
completed proposal batch, with `toolCalls: []` for an ordinary text reply.
The shared worker rejects undeclared names and non-object arguments, and
does not expose partial or cancelled call batches. The consumer must still
validate argument schema, semantic constraints and authorization before
executing anything. Native constraint controls are not a general arbitrary
JSON Schema response guarantee. Tools are one-shot; retained chat sessions,
tool-result continuation and streaming tool deltas are not implemented on
this API. Ordinary `generate()` stays a text stream and returns a string.

The Gemma playground offers **Generation settings → Native tool proposals**
for the two qualified artifacts, including editable tool declarations.
It displays the result object without executing proposed functions.
Turning that mode on/off starts a fresh chat. The text-pipeline API also
forwards the SDK constraint option and requires an `onToolCall` handler
when tools are declared; unsupported arbitrary `jsonSchema` is rejected
instead of silently ignored. See
[the verification record](docs/verification/2026-11-18-gemma4-native-tools.md)
for the exact tested hardware and limitations.

### MediaPipe worker engine

`@lil-local/text-gen` also exposes a shared worker surface with an
explicit `mediapipe` engine for structured text/image/audio prompts. Image
Blobs are decoded to worker-native `ImageBitmap` sources; audio crosses the
worker boundary as PCM `Float32Array` samples plus an explicit sample rate.
The client intentionally preserves caller ownership of PCM arrays, so worker
`postMessage` structured-clones that audio buffer once instead of detaching it;
consumers should account for that copy when sending long clips.

Blob-backed model loads use object identity by default. Consumers that may
recreate the same cached Blob while a load is already in flight can provide a
stable `loadKey` in the worker load options to opt into safe deduplication;
Lil Local does not guess model identity from Blob size/MIME metadata.
The worker's `advertisedEngines` list is a build-time statement only; consumers
must treat a successful `load()` as the runtime availability check for the
chosen browser, model, WebGPU environment, and host policy. Direct worker
protocol consumers receive a terminal `cancelled` response. The bundled
`LiteRtLmWorkerClient` instead rejects its own `AbortSignal` immediately and
treats the later worker cancellation acknowledgement as informational, so
caller abort latency does not depend on native worker teardown.

By default, the MediaPipe engine resolves its pinned `@mediapipe/tasks-genai`
WASM files from jsDelivr. Offline, air-gapped, or strict-CSP consumers should
self-host those WASM assets and pass their own `mediaPipe.wasmBaseUrl` during
`load()`. Sampling/context options supported by MediaPipe are likewise set at
load time; the worker rejects per-generation config rather than silently
dropping unsupported caller intent.

Before merging runtime or package changes, run:

```bash
pnpm verify
```

`pnpm verify` is also the authoritative deterministic CI gate. Real browser
qualification is a separate evidence-producing step; see [Verification philosophy](#verification-philosophy).

## Commands

| Command | Runs |
|---------|------|
| `pnpm install` | Install workspace dependencies |
| `pnpm dev` | Start the playground dev server |
| `pnpm build` | Build all workspace projects |
| `pnpm preview` | Preview the playground production build |
| `pnpm test` | Run tests in all workspace projects |
| `pnpm test:boundaries` | Verify package dependency and architecture boundaries |
| `pnpm test:vision:browser` | Real Chromium regression for the eight existing MediaPipe Vision tasks and camera cleanup |
| `pnpm test:controlnet-models:browser` | Production-build Chromium smoke of Selfie Segmenter and pinned Depth Anything V2 Q8 through Live Vision |
| `pnpm test:interactive:browser` | Real-browser MediaPipe MagicTouch interactive segmentation qualification |
| `pnpm test:slimsam:browser <image> <x> <y>` | Opt-in real-browser SlimSAM point-mask probe on caller-supplied image |
| `pnpm test:audio:browser` | MediaPipe YAMNet browser inference smoke |
| `pnpm test:compatibility` | Pack and consume the supported external package surface |
| `pnpm test:phonon-external` | Packed external-consumer check for `@lil-local/phonon` |
| `pnpm test:privacy-filter-external` | Packed external-consumer check for `@lil-local/privacy-filter` |
| `pnpm test:sharp-external` | Packed external-consumer check for `@lil-local/sharp-onnx` |
| `pnpm test:conversion-assets` | Validate pinned conversion recipes and candidate-evidence boundaries |
| `pnpm test:qualification` | Run deterministic runtime-qualification contract tests |
| `pnpm test:webgpu-kernel-probe` | Test WebGPU matmul workgroup-selection heuristics (fail closed on inaccurate output) |
| `pnpm qualify` | Run real browser qualification cases and write evidence results |
| `pnpm probe:webgpu-matmul` | Opt-in real-Chromium WebGPU matmul microkernel probe; measurement only, not an execution provider |
| `pnpm test:watch` | Watch-mode tests for the playground |
| `pnpm typecheck` | Type-check all workspace projects |
| `node scripts/catalog-download-browser-smoke.mjs` | Catalog acquisition, persistence and invalid pinned-response rejection in Chromium using small fixtures |
| `node scripts/workspace-style-browser-smoke.mjs` | Chromium workspace geometry, contrast and interaction checks |
| `pnpm verify` | Typecheck + tests + WebGPU kernel probe + boundaries + compatibility + conversion assets + qualification contracts + builds |

The two catalog/workspace smoke scripts require a locally served build and
Chromium; see [browser smoke commands and environment variables](docs/local-execution.md#catalog-and-workspace-browser-checks).

Conversion inputs and candidate evidence live under `conversion/`. Android
CompiledModel observations can guide what Lil Local tries next, but they do not
promote browser verification metadata; browser claims still require Lil Local's
own recorded qualification evidence.

GitHub Actions runs the deterministic `pnpm verify` gate for pull requests. The
`Runtime qualification` workflow runs `pnpm qualify` on demand and uploads its
evidence artifacts.

## Runtime example

Inside the workspace, a managed LiteRT runtime can be created from the shared
asset resolver and runtime packages:

```ts
import { createHttpAssetResolver } from '@lil-local/inference-core'
import { createLiteRtRuntime } from '@lil-local/runtime-litert'

const context = await createLiteRtRuntime({
  backend: 'auto',
  assets: createHttpAssetResolver('https://example.com/models/'),
})

const model = await context.liteRt.loadModel('model.tflite')

console.log(context.backend)
console.log(context.liteRt.getModelInfo('model.tflite'))
```

Hosts can optionally supply their own Fetch-compatible transport as the second argument to `createHttpAssetResolver(baseUrl, transport)`. Both buffered and streamed downloads use that transport and forward the request abort signal; omitting it preserves ordinary fetch. This does not expose arbitrary browser proxy sockets or bypass browser network policy.

Model qualification can use the same runtime:

```ts
const result = await context.liteRt.preflight('model.tflite')

console.log({
  backend: result.resolvedBackend,
  compileMs: result.compileDurationMs,
  inferenceMs: result.inferenceDurationMs,
  outputs: result.outputCount,
})
```

Preflight-generated input tensors and discarded output tensors are owned and
cleaned up by the runtime. Inputs supplied through a custom `createInputs`
callback remain caller-owned.

## TTS capability status

| Capability | Backend | Status |
|------------|---------|--------|
| **Kokoro** | Browser WASM (`kokoro-js`, q8) | **Verified** audible browser synthesis at 24 kHz mono |
| **Qwen3-TTS** | Native/local LiteRT runtime | **Classified native/local** rather than practical browser-WASM |

### Kokoro

Kokoro is the current verified browser TTS path. The package has produced real
audible browser output, not merely a successful build or mocked inference call.

`@lil-local/kokoro` also serves as the first real external shared-package
consumer path from this repository.

### Qwen3-TTS

Qwen3-TTS is represented as three host-orchestrated LiteRT graphs:

1. talker
2. MTP
3. codec

The current model set exceeds the practical browser WASM/JavaScript memory
budget during prefill, even after experiments with MTP quantization, prompt and
codec residency, reduced KV capacity, and browser-memory variants.

The playground graph-set selector defaults to the published `fp32` assets.
The `browserMemory` manifest variant is explicitly labeled experimental and
requires `talker_int4.tflite` plus the local `mtp_folded_int8.tflite`; it is
not silently substituted for the published default. That reduced-memory variant
and short-KV talker exports remain useful compatibility probes for future
LiteRT.js/runtime improvements. The package architecture remains valuable for
native/local LiteRT consumers even where browser-WASM is not practical.

## Verification philosophy

A build passing does **not** mean a model works.

The repository separates:

- package/type correctness
- runtime compilation
- real inference
- output validation
- manual audible/visual verification where appropriate

Lil Local makes the same distinction in adapter metadata. Every adapter has
an evidence level; available adapters without an explicit `verification` record display
`registered` rather than implicitly claiming working inference. Unavailable
entries suppress the catalog evidence label.

The levels are monotonic claims about captured evidence:

| Evidence level | Meaning |
|----------------|---------|
| `registered` | Adapter/model wiring exists; no runtime claim is implied |
| `compile-verified` | The model compiled on the recorded backend |
| `inference-verified` | Real inference completed on the recorded backend |
| `output-verified` | Inference completed and output passed model-specific validation |
| `manually-verified` | Human-observable output was checked where semantic quality cannot be established mechanically (for example audible TTS or visual output) |

An adapter verification record may also name the backend(s), verification date,
and a repository path or URL containing the evidence. Current-session UI state
such as “Ready”, compile timing, or a successful preflight never upgrades this
durable evidence level by itself.

`pnpm verify` validates code, contracts, tests, package boundaries, and builds. It
does **not** by itself prove every registered adapter has successfully run its
real model. Use `pnpm qualify` (or the manually dispatched `Runtime qualification`
workflow) for browser-observed qualification cases, and only promote an adapter's
verification level when the corresponding evidence exists.

Real-model and audio findings are kept under `docs/verification/`. No capability
should be promoted to “working” from build output alone. The browser scripts
above are **separate** from `pnpm verify`: a green deterministic gate alone
is not a GPU placement, live-camera throughput, or model-quality claim.

## Package boundaries

The repository includes boundary tests to keep the shared layer genuinely
shared. In particular:

- examples should consume public package entrypoints
- `inference-core` must remain independent of model-specific packages
- the playground must consume `runtime-litert` instead of recreating LiteRT
  loading directly
- runtime policy must remain product-independent

A useful extraction rule is:

> If the code still makes sense when none of the consuming products exist, it is
> probably a package candidate.

## External consumption

Consuming applications should pin every shared inference package to one **Lil
Local** Git SHA. The canonical repository is `myrqyry/lil-local`; the package
namespace is `@lil-local/*`. The project and package namespace were renamed from
Lil Tart / `@litert-playground/*` together, so the repository rename does not
create a gratuitous package-API migration.

See [Package revision policy](docs/package-revision-policy.md) for the exact
pinning rules and the supported compatibility surface.

The downstream local-inference stack is exercised as an actual packed
external consumer, not merely as workspace imports. See
[Package revision policy](docs/package-revision-policy.md) for the exact
set of packages and subpaths the compatibility harness packs, installs,
type-checks, and builds.

Packages remain `private: true` because they are not registry releases. They are
still intentionally consumable through SHA-pinned Git `path:` dependencies;
`pnpm test:compatibility` packs, installs, type-checks, and builds that external
surface. Product-specific worker orchestration, playback, UI state, and
persistence stay in the consuming application.

## Project direction

Lil Local is intended to be the qualification and shared-infrastructure home for
reusable local inference capabilities:

```text
prove model/runtime behavior
        ↓
add verification + receipts
        ↓
generalize the reusable layer
        ↓
publish/expose a package boundary
        ↓
consume it from applications
        ↓
feed generic improvements back into playground
```

The result should be fewer copied runtimes, fewer product-specific inference
forks, and a much clearer answer to the important question: **does this model
actually work in this environment, on this backend, with evidence?**

## License

Shared packages are licensed as declared by their package manifests
(mostly Apache-2.0; `@lil-local/nemotron-asr` and
`@lil-local/psd2live-player` are MIT).

## GPU verification

Optional [native Pix2Pix shader verification](tools/vgpu/README.md) checks the nine Rust-selected WGSL entry points, reflection contracts and real Dawn compilation independently of the production workspace. Compiling shaders does not qualify checkpoint inference or performance.

### Shared verified asset acquisition

`@lil-local/browser-cache/verified` is a narrow, runtime-independent entrypoint. `createHuggingFaceCache()` verifies publisher-pinned files incrementally with SHA-256 into the existing `transformers-cache` URL namespace; it supports inspection, cancellation, scoped repository/revision removal and publisher revision lookup. `createVerifiedPackInstaller()` handles complete small runtime packs with caller-owned cache and completion-marker identities. The additive metadata inventory and scoped deletion APIs preserve existing OPFS resolvers and persistent keys. See the [browser-cache API reference](packages/browser-cache/README.md).

The model-specific catalog entrypoints `@lil-local/depth-estimation/asset-catalog` and `@lil-local/image-segmentation/asset-catalog` expose pinned repository revisions, file sizes and digests without importing an inference engine. Catalog availability does not certify every model variant on every backend. Octobit is the first downstream consumer of these narrow entrypoints. See `docs/verification/2026-11-26-shared-asset-acquisition.md`.

- [Optional Bark Small native speech bridge](docs/bark-native.md) — reuse the local Voxa/Sound worker; loopback-only, explicit opt-in.

- [GTCRN local speech enhancement](docs/gtcrn-wasm.md) — optional Sherpa WASM, before/after playback and WAV export; no native bridge or cloud inference.

- [Supertonic 3 INT8 browser-local synthesis](docs/supertonic-wasm.md) — optional Sherpa WASM, ten voices, multilingual controls and WAV export.
