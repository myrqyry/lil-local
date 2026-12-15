# Lil Local

pnpm monorepo for browser inference and runtime qualification; LiteRT.js is the established runtime, with opt-in ONNX and future substrate lanes. Node 22+, pnpm 11+.

## Commands

| Command | What it does |
|---------|-------------|
| `pnpm install` | Install workspace deps |
| `pnpm dev` | Start playground dev server |
| `pnpm build` | Build all projects |
| `pnpm typecheck` | Type-check every package |
| `pnpm test` | Run all package tests |
| `pnpm verify` | **CI gate**: typecheck + test + test:webgpu-kernel-probe + boundaries + compatibility + conversion assets + qualification + build |
| `pnpm test:boundaries` | Enforce package dependency rules (examples → public entrypoints, inference-core independent, playground → runtime-litert) |
| `pnpm test:compatibility` | Pack/consume the supported external surface |
| `pnpm test:conversion-assets` | Validate pinned conversion recipes and candidate-evidence boundaries |
| `pnpm test:qualification` | Runtime qualification suite (Node env, separate vitest config) |
| `pnpm test:webgpu-kernel-probe` | Test WebGPU matmul workgroup-selection heuristics (fail closed on inaccurate output) |
| `pnpm --filter <pkg> test` | Single-package tests |
| `pnpm --filter <pkg> typecheck` | Single-package typecheck |

`pnpm verify` is the authoritative pre-merge check. Do not skip boundary, conversion-asset, or qualification tests.

## Package layout

```
packages/inference-core    contracts, assets, receipts, validation (no model deps)
packages/runtime-litert    managed LiteRT runtime, backends, caching, preflight, telemetry
packages/react-litert      React bindings for the managed LiteRT runtime
packages/kokoro            Kokoro TTS via kokoro-js (verified browser path)
packages/qwen3-tts         Qwen3-TTS pipeline (3 LiteRT graphs; known browser memory limitation)
packages/text-gen          LFM2.5 / Gemma 4 / Qwen3 text generation
packages/retrieval         ColBERT embeddings, late-interaction scoring
packages/encoder           Text embeddings, token classification
packages/embedding-litertlm  opt-in LiteRT-LM EmbeddingGemma 2 text embeddings
packages/decision-onnx     opt-in D1 Omni ONNX WebGPU text-decision slice
packages/pix2pix-webgpu    opt-in Rust/Wasm custom WebGPU Pix2Pix image translation
packages/image-embedding   Image embeddings
packages/browser-cache     Browser-side model/tensor cache
packages/video-classification  MoViNet video classification
packages/vision-mediapipe  optional BlazeFace/face/gesture/pose/object/classifier/holistic/semantic and MagicTouch stroke masks
packages/text-mediapipe   optional MediaPipe text language-ID with native scored language codes
packages/audio-mediapipe   optional browser sound classification, ASR and TTS (MediaPipe Audio)
packages/retrieval-mediapipe optional browser shared universal embeddings + semantic retrieval
packages/depth-estimation    canonical DepthFrame + monocular depth pipelines
packages/image-segmentation  optional face-class and point-prompted SAM 2.1 masks
packages/moderation       opt-in Apache-2.0 content-safety classifier (Transformers.js ONNX)
packages/audio8-tts       pinned Audio8 Realistic Air asset/provenance profiles (not inference-ready)
packages/phonon           browser-first ONNX Phonon TTS adapter (24 kHz PCM)
packages/nemotron-asr     opt-in reusable Nemotron 3.5 ONNX ASR engine, worker and audio frontend
packages/privacy-filter   opt-in browser-local PII detector (OpenAI Privacy Filter, ONNX)
packages/sharp-onnx       experimental browser-only ONNX/WebGPU SHARP 3D Gaussian splat adapter
packages/jeveration       opt-in 512x512 text-to-image and dense scene analysis (sequential ONNX, WebGPU-requested)
packages/psd2live-player  local WebGL/WASM playback of trusted portable PSD2Live rigs (no bundled character assets)
apps/playground            React + Vite + Tailwind model lab (the consumer app)
```

Dependency flow: `inference-core → runtime-litert → model packages → playground`.
Product concepts (episodes, OBS, UI) belong in consuming apps, not shared packages.

## Conventions

- The canonical project and package names are Lil Local / `@lil-local/*`.
  This migration is intentional and atomic; future naming changes must update
  the packed external-consumer contract and pinned downstream consumers.
- Preserve legacy browser Cache Storage and OPFS identifiers as aliases for
  existing downloaded assets until an explicit tested data migration exists.
- All packages: `private: true`, `type: module`, `exports: ".": "./src/index.ts"`
  (a few packages also declare named subpaths such as `./verified` or
  `./scoring`; see each package's `package.json`).
  Packages ship as TypeScript source; there is no per-package build step.
  Exception: `packages/psd2live-player` tests run with `node --test`.
- Any package intended for downstream apps must pass `pnpm test:compatibility`.
  Workspace-only dependencies must not leak as `workspace:*` in packed metadata.
- Tests co-located in `src/*.test.ts` (vitest).
- Qualification tests live in `tests/runtime-qualification/` with their own vitest config (`environment: 'node'`).
- Boundary tests in `tests/` enforce architecture invariants — keep them green.
- Vercel deploys `apps/playground/dist`; build command is `pnpm --filter playground build`.

## Workflow rules

- Stage files by explicit path; never `git add .`.
- Commit messages: conventional commits (`fix:`, `feat:`, `test:`, etc.) with a bullet body when the change spans multiple areas.
- Pre-push hook runs automatically; fix real failures, do not bypass.

## Nested agent files

Package-specific guidance lives next to the code it describes:

- `packages/runtime-litert/AGENTS.md` — backend selection, WASM probes, coordinator
- `packages/qwen3-tts/AGENTS.md` — worker lifecycle, browser memory limits
- `packages/video-classification/AGENTS.md` — transactional frame commit, SIMD probe correctness
- `packages/inference-core/AGENTS.md` — asset verification, independence constraint
- `tests/runtime-qualification/AGENTS.md` — qualification suite structure and invocation
- `apps/playground/AGENTS.md` — app entrypoint, Vercel build output

<!-- meristem:start -->
## Meristem project continuity

This repository uses Meristem project state.

Before non-trivial work:

1. Treat current repository/runtime evidence as the authority for what exists now.
2. Read `.meristem/PROJECT.md` for durable project purpose, invariants, and architecture boundaries when relevant.
3. If `ACTIVE_WORK.md` exists, read it for the current objective, locked decisions, constraints, verification state, and unresolved uncertainty.
4. Consult `.meristem/DECISIONS.md`, `LEARNINGS.md`, `ERRORS.md`, or `FEATURE_REQUESTS.md` only when they can materially change the current task.
5. Do not promote session detail into durable files merely because it is recent. Persist consequential state before dependent continuation when losing it would make later work expensive or misleading.
6. Preserve existing project conventions and working state. Do not broadly rewrite configuration or clean up unrelated code for convenience.
7. Verify user-visible outcomes before claiming completion.
8. Treat canonical `.meristem/*.md` files and `ACTIVE_WORK.md` as commit-safe repository knowledge. Keep secrets, personal continuity, raw conversations, and machine-specific state out of them; use `.meristem/local/` only for repo-local private/machine state.

Use the narrowest capable tool or specialist. Current source and runtime truth outrank stale continuation notes.
<!-- meristem:end -->
