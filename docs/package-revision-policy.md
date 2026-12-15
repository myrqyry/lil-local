# Package revision policy

Consuming applications must use one **Lil Local** Git revision for all shared
inference packages. This keeps package contracts, runtime behavior, model
manifests, and qualification metadata aligned.

The canonical repository is `myrqyry/lil-local` and the package namespace
is `@lil-local/*`. Historical `@litert-playground/*` packages belong to their
pinned SHA; GitHub repository URL redirects do not change those package
manifests. Do **not** mix package namespaces in one consumer.

## Rules

- Select one Lil Local Git SHA for each consuming application.
- Resolve every Lil Local package used by that application from the same SHA.
- Use the canonical repository name `myrqyry/lil-local` in new dependency specs.
- Do not mix packages from different Lil Local revisions.
- Use SHA pinning as the supported revision mechanism today.
- Treat peer dependency ranges as compatibility information, not as permission
  to mix revisions.
- Do not import files from a package's `src` directory; consume public
  entrypoints and supported subpaths.
- Future release tags may improve ergonomics, but they do not change the
  single-revision rule.

A Git-pinned consumer entry looks like:

```json
{
  "@lil-local/inference-core": "github:myrqyry/lil-local#<sha>&path:packages/inference-core",
  "@lil-local/runtime-litert": "github:myrqyry/lil-local#<sha>&path:packages/runtime-litert",
  "@lil-local/browser-cache": "github:myrqyry/lil-local#<sha>&path:packages/browser-cache"
}
```

Every entry in one application should use the same `<sha>`.

## Supported packed compatibility surface

`pnpm test:compatibility` packs and consumes the packages below as an external
Vite/TypeScript application. A package is not part of the supported downstream
surface merely because it exists in the workspace; it belongs here only when the
compatibility harness can install, type-check, and build it from its public
entrypoint.

- `@lil-local/inference-core`
- `@lil-local/runtime-litert`
- `@lil-local/react-litert` (React bindings for the managed LiteRT runtime)
- `@lil-local/browser-cache`
- `@lil-local/text-gen`
- `@lil-local/embedding-litertlm` (opt-in WebGPU text embeddings; runtime/model qualification pending)
- `@lil-local/decision-onnx` (opt-in D1 Omni ONNX WebGPU text-decision slice)
- `@lil-local/jeveration` (opt-in sequential local ONNX generation, conditional editing and dense analysis; playground-owned admitted worker and base acquisition)
- `@lil-local/pix2pix-webgpu` (opt-in Rust/Wasm custom WebGPU Pix2Pix; pinned edges2shoes qualification is limited)
- `@lil-local/encoder`

- `@lil-local/privacy-filter` (experimental opt-in browser ONNX PII detection and a separate mask-copy helper; not an automatic sanitization safeguard. See `docs/verification/2026-10-26-openai-privacy-filter-q4.md`.)
- `@lil-local/retrieval`
- `@lil-local/kokoro`
- `@lil-local/phonon` (opt-in browser ONNX Phonon TTS adapter)
- `@lil-local/nemotron-asr` (opt-in ONNX ASR with a packaged Web Worker; host supplies the small joint graph)
- `@lil-local/qwen3-tts`
- `@lil-local/image-embedding`
- `@lil-local/video-classification`
- `@lil-local/vision-mediapipe` (opt-in MediaPipe frame processors plus MagicTouch interactive segmentation)
- `@lil-local/text-mediapipe` (opt-in MediaPipe language identification)
- `@lil-local/audio-mediapipe` (opt-in MediaPipe sound classification, ASR and TTS)
- `@lil-local/retrieval-mediapipe` (opt-in MediaPipe universal embeddings and semantic retrieval)
- `@lil-local/depth-estimation`
- `@lil-local/image-segmentation` (on-demand CPU/WASM face parsing and SAM2 point masks, plus opt-in LiteRT foreground matte helpers)
- `@lil-local/moderation` (opt-in Apache-2.0 content-safety classifier; Transformers.js ONNX on WebGPU/WASM)
- `@lil-local/sharp-onnx` (experimental ONNX/WebGPU image-to-3D package; no SHARP model inference on a physical GPU has been qualified yet, and `pnpm test:sharp-external` remains an independent packed-consumer check)

Not in the packed compatibility harness: `@lil-local/audio8-tts` (pinned
asset/provenance profiles; not inference-ready) and
`@lil-local/psd2live-player` (local PSD2Live rig playback). Do not treat
either as part of the supported downstream surface until
`pnpm test:compatibility` packs, installs, type-checks, and builds it
from its public entrypoint.

Subpath entrypoints are part of the supported surface on the same terms as the
`.` entrypoint: a subpath is supported only when the compatibility harness
resolves it through the packed tarball. Consumers must not reach past a published
subpath into a package's `src` directory.

- `@lil-local/retrieval/scoring` — late-interaction scoring without the
  ColBERT pipeline entrypoint
- `@lil-local/browser-cache/verified` — verified Hugging Face cache and pack installer
- `@lil-local/depth-estimation/asset-catalog` — pinned depth asset catalog without an inference engine
- `@lil-local/image-segmentation/asset-catalog` — pinned segmentation asset catalog without an inference engine
- `@lil-local/text-gen/litertlm` — narrow LiteRT-LM worker/pipeline entrypoint without the broad Transformers.js pipeline

`@lil-local/qwen3-tts/provenance` is declared in that package's
`package.json` but is not imported by the packed compatibility fixture;
treat it as unverified until the harness resolves it through a packed
tarball.

For the local conversational-inference stack specifically, the reusable boundary
is:

```text
inference-core
├─ runtime-litert
├─ browser-cache
├─ text-gen
├─ encoder
├─ retrieval
├─ kokoro
└─ qwen3-tts
```

Shared packages own reusable worker transport and runtime mechanics when those
mechanics are part of the supported inference surface. Product applications
still own when and why inference runs, model/persona selection, UI state,
conversation and product semantics, audio playback policy, and app-specific
persistence. Those product concerns should not leak back into Lil Local's
shared packages.
