# Lil Local documentation

Lil Local is both the browser model lab (`apps/playground`) and the reusable
`@lil-local/*` inference packages. **A passing build is not proof that a
checkpoint runs on a particular backend.** Use the evidence for the exact
model, source, input, browser and device that were tested.

## Start here

| Need | Reference |
| --- | --- |
| Overview, setup, package inventory and everyday commands | [Project README](../README.md) |
| Supported public package APIs and single-revision Git pinning | [Package revision policy](package-revision-policy.md) |
| Substrate architecture and backend qualification boundaries | [Web substrates](web-substrates.md) |
| Worker execution, session evidence, storage and retirement | [Local execution guide](local-execution.md) |
| Download, resume, cache reuse and pipeline-specific acquisition | [Catalog acquisition](local-execution.md#catalog-acquisition) |
| Density, text scale and contextual contrast | [Expressive UI styles](../apps/playground/src/styles/expressive-ui/README.md) |
| Catalog and workspace smoke tests without large model weights | [Browser checks](local-execution.md#catalog-and-workspace-browser-checks) |
| Ten priority enhancement MVPs and actual qualification | [2026-12-10 verification matrix](verification/2026-12-10-priority-enhancements.md) |
| **Real full Gemma E2B image/audio WebGPU browser inference; optimized web export limits** | [Gemma 4 browser qualification](verification/2026-11-08-gemma4-browser-integration.md) |
| Historical consolidation, retained commits and unmerged branches | [Mainline reconciliation](verification/2026-11-07-mainline-reconciliation.md) |
| Current work vs finished, archived or unqualified experiments | [Experiment dispositions](archive/2026-11-08-experiment-dispositions.md) |
| Historical dated implementation notes (not an active task queue) | [Active work](../ACTIVE_WORK.md) |
| Historical remote branch tips and ancestry | [Remote branch inventory](archive/2026-11-08-remote-branch-inventory.md) |
| Developer conventions and test gates | [Repository AGENTS.md](../AGENTS.md) |
| Per-model observations, inputs, metrics and reproducible evidence | [Verification records](verification/) |

## Gemma 4 browser integration

The catalog exposes five distinct Gemma variants using the local LiteRT-LM
0.19.0 worker and matching self-hosted WASM. Qualification applies to the
exact artifact and environment, not the model family as a whole.

| Variant | Evidence | Managed download |
| --- | --- | --- |
| Full E2B (2.59 GB) | Text, image and WAV in Chromium with GPU vision and CPU audio | Yes |
| E4B GPU (3.31 GB) | Text, multi-turn history, PNG and WAV on NVIDIA Turing WebGPU | Yes |
| E2B Web / E4B Web | Text and multi-turn history; no qualified image/audio | Yes |
| Full E4B (3.66 GB) | Experimental; recorded native load abort | No |

[Full E2B and text-only Web evidence](verification/2026-11-08-gemma4-browser-integration.md),
[E4B GPU evidence](verification/2026-11-18-gemma4-e4b-gpu.md) and
[full E4B limitation](verification/2026-11-17-gemma4-full-e4b.md) record the
exact model/backend observations. Catalog downloads are distinct from
loading a model; see [acquisition](local-execution.md#catalog-acquisition).

## Live Vision and segmentation

The existing Live Vision app supports opt-in webcam or still-image input with
**nine MediaPipe frame processors**: face landmarks, gestures, body pose,
object detection, classification, holistic landmarks, DeepLab semantic
classes, BlazeFace boxes and **Selfie Segmenter person confidence**.
Its **tenth option** is Depth Anything V2 Small via the shared
`@lil-local/depth-estimation` package. Camera permissions, frame scheduling,
user interface and preview policy remain in `apps/playground`, not in the
shared package implementations.

| Capability | What was actually verified | Reference |
| --- | --- | --- |
| Existing eight MediaPipe frame processors | Real Chromium image / video inference and camera cleanup; backend distinctions in each receipt | [Vision regression](verification/2026-11-04-mediapipe-vision-substrate.md) |
| MediaPipe Selfie Segmenter | SHA-256-pinned 249,537-byte native model; 640×640 nonconstant foreground confidence mask and fake-camera VIDEO mode | [ControlNet model proof](verification/2026-11-07-controlnet-models.md) |
| Depth Anything V2 Small | Revision-pinned ONNX, Q8/WASM in Chromium; self-hosted ONNX Runtime; 640×640 nonconstant relative-depth preview | [ControlNet model proof](verification/2026-11-07-controlnet-models.md) |
| MagicTouch V2 interactive strokes | Pinned model and actual browser still-image mask changes; several seconds per CPU stroke | [MagicTouch proof](verification/2026-11-04-mediapipe-interactive-segmentation.md) |
| SlimSAM-77 | 13.15 MiB Q8 encoder/decoder and actual point-prompted masks in Chromium | [SlimSAM proof](verification/2026-11-07-slimsam77-quantized-browser.md) |

**Do not interpret** the 8.3 FPS *camera sampling cap* as delivered processing
FPS. The observed Depth Anything V2 Q8/WASM request took **2,636 ms** on the
tested headless desktop Chromium path. Actual WebGPU FP16 execution, native GPU
placement, Android performance, temporal depth stability, per-frame accuracy,
and automatic ControlNet diffusion conditioning remain unqualified. The
ControlNet Live standalone application has not been replaced or deleted.

The depth output is a normalized, relative `DepthFrame`, not metres.
The Selfie output is a float foreground probability field, not DeepLab
semantic class IDs or per-person instance masks. Grayscale is a UI preview,
not the shared raw result.

For API usage see [Vision package](../packages/vision-mediapipe/README.md)
and [Depth package](../packages/depth-estimation/README.md).

### Depth Scene

After a successful still-image Depth Anything V2 analysis, the playground
can construct a colored 3D visible surface from the paired source pixels and
relative depth result. Select the near/far ordering explicitly, then build,
inspect and export the surface or point cloud as GLB.

The qualified Chromium workflow uses the existing revision-pinned Q8/WASM
model. Geometry construction does not request another inference service.
Exported GLBs were independently decoded and the mesh was rendered by the
actual Image Blaster viewer.

The result uses assumed camera parameters and arbitrary units. It does not
reconstruct hidden surfaces, establish metric scale, or provide a complete
Gaussian-splat or navigable world.

[Depth Scene usage, GLB contracts and Image Blaster interoperability](verification/2026-12-12-depth-scene.md)

## Other qualified or candidate capabilities

- [Jeveration package and acquisition guide](../packages/jeveration/README.md) — local generation, editing and dense maps; pinned base download and local bundle import
- [Jeveration ONNX candidate](verification/2026-12-10-jeveration-candidate.md) — reusable browser package and worker; standalone native CUDA image qualification (~4.5 s on RTX 2070 SUPER)
- [Jeveration conditional generation](verification/2026-12-11-jeveration-conditional.md) — native-derived model assets, five generation and three scene-analysis modes, real Chromium acceptance

- [Audio/YAMNet/ASR substrate](verification/2026-11-04-mediapipe-audio-substrate.md)
  and [MediaPipe TTS session](verification/2026-11-06-mediapipe-tts-consumer-session.md)
- [Language identification](verification/2026-11-04-mediapipe-language-detection.md)
- [Universal embeddings and retrieval](verification/2026-11-04-mediapipe-samples-retrieval.md)
- [Audio8 model candidate](verification/2026-11-06-audio8-candidate.md):
  asset/provenance profile, **not** a ready-to-run TTS engine
- [Phonon ONNX speech](verification/2026-11-06-mediapipe-phonon-tts-browser.md)
- [SHARP ONNX 3D adapter](verification/2026-10-26-sharp-onnx-package.md):
  package and decoding work; full predictor inference not established

## Reproduce the evidence

Run from the repository root with Node.js 22+ and pnpm 11+.

```bash
pnpm install
pnpm verify
pnpm test:vision:browser
pnpm test:controlnet-models:browser
# Optional: requires a caller-supplied real image and coordinates:
pnpm test:slimsam:browser /path/to/input.png 360 170
```

`pnpm verify` tests types, unit contracts, package boundaries,
packed external consumption, conversion assets, qualification contracts
and production bundles. It does **not** itself run all large model weights.
Real-model browser smokes can download upstream test references or model
weights; the [catalog and workspace checks](local-execution.md#catalog-and-workspace-browser-checks)
use small fixtures or no model weights. For real-model workflows, offline
execution requires those assets to be supplied/cached,
with matching runtime files served locally. Inference is local after load;
an initial network download is not equivalent to remote inference.

## Branches and historical evidence

The [2026-11-07 mainline audit](verification/2026-11-07-mainline-reconciliation.md) records the original 19-commit fast-forward. The archived audit records `master` as the active branch at the time of reconciliation. All 26 retired topic-branch tips are reachable via one published annotated archive tag. The three unqualified Gemma stage commits also have their own archive tags. No unverified work was merged. The [disposition and recovery ledger](archive/2026-11-08-experiment-dispositions.md) and [former branch inventory](archive/2026-11-08-remote-branch-inventory.md) preserve what was actually done.

The audit's `origin/master` ahead/behind observations are a historical
snapshot before publication. Use `git fetch origin` and
`git status -sb` to determine present remote synchronization; do not
interpret a commit being pushed as proof that CI, preview deployments or
real-device qualification succeeded.
