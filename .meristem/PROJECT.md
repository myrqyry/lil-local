<!-- meristem-template:v1 -->
# Project

Authority note: this file is a Meristem index, not a replacement for the
repository's own docs. Where a section below points at an established
authority, that authority wins and this file should be updated to match it.

## Purpose

Lil Local is a local-first browser inference workspace with two faces that are
one project: the interactive app in `apps/playground` (a model launcher and
runtime qualification lab) and the reusable `@lil-local/*` packages
that app is built from.

The distinctive premise (from `README.md`): **prove a capability once, package
it once, and consume it everywhere**, instead of rebuilding browser inference
plumbing in every app. The intended workflow is deliberately boring — browse
models without triggering a download, explicitly acquire required files, load
the model or open its dedicated workspace, observe the resolved backend,
run inference and capture evidence for reuse. The [local execution guide](../docs/local-execution.md)
owns the acquisition, storage and runtime contracts.

Coverage spans text generation, retrieval, speech, audio, vision, OCR, image
embeddings, and video classification.

## Current mainline and branch boundaries (updated 2026-12-17)

- The earlier MediaPipe / Audio8 candidate / SlimSAM / Live Vision line was integrated by verified fast-forward to `master`, retaining 19 commits. Every former topic-branch tip was pinned under the independently verified published annotated `archive/lil-local/legacy-branch-snapshot-2026-11-08` tag before its branch pointer was retired. This is a metadata-only archive commit, **not a merge into mainline**. Full mapping and recovery instructions: `docs/archive/2026-11-08-remote-branch-inventory.md`.
- **Observed current refs (2026-12-17):** `master` is at `6c64b21` and matches `origin/master`, with one worktree. Four additional local topic branches exist (none has its own upstream branch): `aster/jeveration-private-history-20261211` (9 ahead / 20 behind `origin/master`), `aster/jeveration-publication-20261211` (19 behind), `veyax-depth-pinned-ac88dcc8` (2 ahead / 58 behind), and `veyax-depth-readback-210ddfea` (1 ahead / 58 behind). Remote GitHub branch/PR state was not queried here; read live refs before claiming synchronization. The 2026-11-08 statement that only `master` existed is stale and superseded by this observation.
- Live Vision reuses its existing camera/still-image workbench. Nine opt-in
  MediaPipe frame tasks (including the Selfie foreground confidence model) and
  Depth Anything V2 Small form the ten-option selector. Browser-qualified
  Selfie and Q8/WASM depth are separate from unverified FP16/WebGPU or Android
  performance; no real-time claim is implied.
- **Mainline:** the completed, real-browser-tested Live Vision experiment workbench is on `master` at `30a94df`. Its first slice is finished, not an ongoing task.
- **Recovered Gemma worker and qualified browser text:** the archived LiteRT-LM WASM/worker, vision capacity, and WAV Blob changes were applied directly to `master` with RED→GREEN worker tests. The browser card uses separate pinned E2B/E4B web-model manifests and local 0.19.0 WASM. **Both models generated correct text and recalled an earlier user code across native conversation turns in real Chromium** and their exact downloaded files passed SHA-256 verification; Optional E2B thinking produced a correct answer and a reasoning channel in real Chromium. The UI offers New chat, native session token counts, and hides unmeasured throughput when SDK speeds are zero; cancellation/errors prevent reuse of incomplete chat KV state. Those negative image/WAV results concern the smaller optimized -web export only. Real browser PNG recognition and CPU-encoded WAV speech transcription had already passed through PodQast -> Lil Local using the complete 2.59 GB E2B file, and both now pass directly through the Lil Local playground. Full E2B image/audio controls are available; optimized web models remain text-only. Evidence: `docs/verification/2026-11-08-gemma4-browser-integration.md`. Original archive tags remain provenance; no new topic branches or worktrees.
- GitHub synchronization status must be read from live refs; the reconciliation
  receipt records the local-only state **at the time of that audit**, not a
  permanent claim that published `origin/master` is behind.

## Priority enhancement baseline (2026-12-10)

The ten prioritized MVPs are implemented, with scoped verification and
remaining gaps recorded in `docs/verification/2026-12-10-priority-enhancements.md`.
Current runtime/storage behavior is described by `docs/local-execution.md`.
These are the authority for current claims; the original 10x strategy and
dated verification records preserve historical intent/evidence.

## Invariants

- `pnpm verify` is the authoritative pre-merge gate. Boundary and qualification
  suites are not optional extras.
- The shared packages use `@lil-local/*` and the canonical repo is
  `myrqyry/lil-local`. The scope was deliberately renamed alongside branding;
  downstream consumers must migrate all pins together.
- Packages ship TypeScript source: no per-package build step,
  `exports: ".": "./src/index.ts"` (plus named subpaths such as `./verified`
  or `./scoring` where declared), all `private: true` and `type: module`.
  Exception: `packages/psd2live-player` tests run with `node --test`.
- A package is only part of the supported downstream surface when
  `pnpm test:compatibility` can pack, install, type-check, and build it from its
  public entrypoint. Workspace-only dependencies must not leak as `workspace:*`
  into packed metadata.
- Consumers pin one Lil Local Git SHA per application and resolve every Lil Local
  package from that same SHA. Do not mix revisions; peer ranges are compatibility
  information, not permission to mix.
- Product concerns (episodes, OBS, UI, orchestration, conversation semantics)
  belong in consuming apps, not in shared packages.
- A successful app session does not silently promote repository verification
  metadata. Runtime evidence and durable verification level are separate.

## Architecture and boundaries

Dependency flow: `inference-core → runtime-litert → model packages → playground`.

- `packages/inference-core` — contracts, assets, receipts, validation, capability
  resolution, pure WGSL kernel-tier routing. No model
  dependencies; must stay independent of the runtime.
- `packages/runtime-litert` — managed LiteRT runtime, capability probing, backend
  selection, caching, preflight, telemetry.
- Model packages — `text-gen`, `retrieval`, `encoder`, `image-embedding`,
  `kokoro`, `qwen3-tts`, `video-classification`, `depth-estimation`
  (including pinned Depth Anything V2 q8/WASM and unqualified FP16/WebGPU),
  `image-segmentation` (including optional SlimSAM-77 q8 point selection),
  the opt-in `vision-mediapipe` nine MediaPipe frame tasks (including Selfie
  foreground confidence, BlazeFace/face/gesture/pose/object/classifier/holistic/
  semantic) plus separate MagicTouch still-image selection,
  `text-mediapipe` local language detection (MediaPipe Tasks Text 1.2.3),
  `audio-mediapipe` sound/ASR/TTS,
  `nemotron-asr` opt-in ONNX worker and audio preprocessing (extracted from the original playground path),
  and `retrieval-mediapipe` universal embedding/index substrates,
  the custom-WebGPU `pix2pix-webgpu` image-translation candidate,
  `decision-onnx`, `embedding-litertlm`, `jeveration`, `moderation`,
  `phonon`, `privacy-filter`, `sharp-onnx`, `react-litert`, and
  `psd2live-player` (local WebGL/WASM PSD2Live rig playback; no bundled
  character assets). `audio8-tts` is a pinned asset/provenance profile,
  not an inference-ready engine.
- `packages/browser-cache` — browser-side model/tensor cache.
- `apps/playground` — the consumer app (React + Vite + Tailwind).
- `examples/` — minimal consumer examples, deliberately small.
- `tests/` — cross-package boundary tests; `tests/runtime-qualification/` is a
  Node-environment runtime qualification suite with its own vitest config.

Where authority lives (do not duplicate these):

- Agent rules and nested routing: `AGENTS.md` plus the six nested
  `AGENTS.md` files for `runtime-litert`, `qwen3-tts`, `video-classification`,
  `inference-core`, `tests/runtime-qualification`, and `apps/playground`.
- Downstream revision policy and supported surface: `docs/package-revision-policy.md`.
- Durable verification records: `docs/verification/`.
- Change history: `CHANGELOG.md` (Keep a Changelog, SemVer, active `[Unreleased]`).
- `docs/superpowers/` is a git-ignored local working lane for plans/specs, not
  shared project knowledge.

## Known-good workflows

| Command | Meaning |
| --- | --- |
| `pnpm verify` | CI gate: typecheck + test + WebGPU kernel probe + boundaries + compatibility + conversion assets + qualification + build |
| `pnpm test:boundaries` | Package dependency rules (examples → public entrypoints, inference-core independence, playground → runtime-litert) |
| `pnpm test:compatibility` | Pack and consume the supported external surface |
| `pnpm test:conversion-assets` | Validate pinned conversion recipes and candidate-evidence boundaries |
| `pnpm test:qualification` | Runtime qualification suite (separate vitest config, Node env) |
| `pnpm test:vision:browser` | Real-browser regression for eight preexisting MediaPipe frame tasks and camera lifecycle |
| `pnpm test:controlnet-models:browser` | Real Chromium Selfie and Depth Anything V2 Q8 inference through Live Vision |
| `pnpm test:slimsam:browser <image> <x> <y>` | Opt-in real SlimSAM point-mask browser probe |
| `pnpm --filter <pkg> test` / `typecheck` | Single-package work |
| `pnpm dev` | Playground dev server |

Environment: Node 22+, pnpm 11+.

Workflow rules in force (from the root `AGENTS.md`): stage by explicit path, never
`git add .`; conventional commit messages with a bullet body for multi-area
changes; the pre-push hook runs automatically and real failures must be fixed
rather than bypassed.

CI mirrors this: `.github/workflows/verify.yml` on push to `master` and pull
requests; `.github/workflows/runtime-qualification.yml` is manual
`workflow_dispatch` with optional case/backend inputs.

## Verification

Distinguish evidence classes rather than collapsing them:

1. Static inspection — reading source and config.
2. Build/typecheck/test evidence — `pnpm typecheck`, `pnpm test`, boundary and
   compatibility suites.
3. Runtime evidence — actual preflight and inference in a browser, backend
   resolution observed rather than assumed.
4. Manual UI verification — only for user-visible behavior.

Only claim the level actually established. A commit that once passed verify on
an earlier branch is not evidence about the current tree.

Browser observations are a separate, recorded evidence class. They live in
`docs/verification/` as durable records, because the raw results JSON under
`tests/runtime-qualification/results/` is gitignored. Run one with
`pnpm qualify -- --case <id>`. A new browser case is only worth trusting once it
has been shown to fail for the right reason.

## Resolved boundaries and open maintenance risk

- **Resolved — package subpaths:** `docs/package-revision-policy.md` explicitly
  treats exported subpaths as supported on the same terms as `.` **only when**
  `pnpm test:compatibility` resolves them through packed tarballs. The supported
  `@lil-local/retrieval/scoring` subpath is included. Do not reopen this as an
  unresolved package policy question.
- **Still open — duplicated guidance:** `AGENTS.md` and
  `docs/package-revision-policy.md` both contain workflow conventions and
  nested-agent routing. They currently agree, but have a synchronization
  maintenance cost. Choosing one authority is a separate decision; do not
  silently rewrite or remove either.
- **Gemma 4 full E2B text/image/audio browser inference proven; optimized files text-only:**
  actual pinned E2B/E4B WebGPU text responses are qualified on one Linux
  Chromium environment through the recovered mainline worker. The full
  E2B file independently passed image (Yellow PNG) and canonical WAV speech
  recognition (banana) directly through the Lil Local browser UI, with
  GPU vision and CPU audio. The negative tests applied only to optimized
  web exports without encoder submodels. Android remains separately unverified.
  The historical three branch tips are archived as annotated Git tags, not
  active worktrees. See the dated browser qualification record.
- **Unqualified, not active work:** FP16/WebGPU and Android depth performance,
  and the full tensor viewer/perturbation lab are not implicitly scheduled
  merely because they are technically possible.

## Optional local pixel-grid restoration (2026-12-13)

Jeveration playground now includes an opt-in Real-PixelArt CPU worker (pinned MIT JS core, d614aee6dfe868db23f701ad0b02d6f20b7c1188), automatic or explicit-size still-image recovery and independent PNG preview/export. Uploaded still images work without a model; generated RGB can be selected, not numeric scene maps. Exact Nib sprite browser restoration and local download passed, no external requests; full pnpm verify passed. Real generation-to-restoration and animation UI remain unqualified. See docs/verification/2026-12-13-pixel-restoration.md.
