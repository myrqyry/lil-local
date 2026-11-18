# Runtime dependency refresh — 2026-11-17

Shared production dependency versions: LiteRT.js 2.6.0 (exact pins and
matching CDN WASM), ONNX Runtime Web 1.31.1, MediaPipe Audio/Text/Vision/
Retrieval 1.2.3, MediaPipe GenAI 0.10.30, Transformers structured output
4.3.2, LiteRT-LM 0.19.0 unchanged. Transformers.js 3.8.1 remains in
decision-onnx, encoder and retrieval; the 4.x migration requires
separate model qualification. Other 4.x users align on 4.3.2.
React 19.3.1, Vite 8.3.8, Tailwind 4.3.5 and Vitest 5.1.0.

API adaptations: MediaPipe Audio 1.2.3 eliminated the two old cache-path
options; its declarations describe native model loading through the Wasm
virtual filesystem. Remove unsupported options rather than pass them
through unchecked. No implicit model downloads added. LiteRT tensor
copying preserves data types; numeric visualization rejects bigint, and
reranker scores must be finite numbers. WAV blobs use owned bytes.

Evidence: full pnpm verify returned zero (842 Vitest assertions across
workspace and gate runs, 25 packed packages passed import/peer/type/build
contracts). Separate packed-consumer Chrome 157 WASM run on the actual
SHA-verified 708-byte add model: two cases, maxError 0, cached true,
explicit wasm, no fallback. The initial smoke failed its obsolete private
LiteRtTensorBuffer symbol check; 2.6.0 declares LiteRtTensorHandle instead.
Updated the check and reran the complete packed browser path.

Previous model-specific and GPU receipts remain historical; this does not
qualify every large model with the new runtimes. Especially ASR/TTS,
WebGPU, and MediaPipe task-specific inference require their own rechecks.
Existing forced-WASM routing for previously mismatched vision graphs is
unchanged. No model weights were changed or downloaded apart from the
tiny parity fixture. CI workflow action versions are outside this refresh.

## Follow-up real browser qualification

- Tasks Text 1.2.3: production playground cold load and native WebGL
  language recognition: English 100%, Spanish 100%, Japanese 99.9%;
  unload passed, no unexpected browser errors.
- Tasks Audio 1.2.3: real SHA-verified YAMNet, synthetic 440 Hz WAV,
  sine-wave score 0.97 in the first two windows, native WASM and unload.
  This is classifier evidence, not native ASR or TTS qualification.
- Tasks Vision 1.2.3: existing eight-model production smoke passed
  real still-image and video paths (synthetic camera), pose/holistic,
  dog localization and classification, semantic masks, BlazeFace and
  native resource cleanup. Existing CPU delegate evidence retained;
  this does not establish hardware WebGPU parity.

## D1 tokenizer migration

D1 decision-onnx now pins Transformers.js 4.3.2. Its previous private
tokenizer.model.convert_tokens_to_ids path is absent in v4;
adaptD1Tokenizer uses the public convert_tokens_to_ids method while
preserving the existing exported D1 framing contract. Real pinned
tokenizer revision 4ebc1b97bf1477485371c79d1cf8d5e4e8eebfa0 produced
identical token IDs, marker positions, question types and labels across
three fixed fixtures (25, 49, 386 tokens) versus 3.8.1. Baseline digest
3e74812c4580eafc8e5ea07697e29ddd73fab4cde6dd7e5b7747ab9454d140dc.
Run pnpm exec tsx scripts/probe-d1-tokenizer-parity.ts from repo root.
Use separate Node processes when comparing versions; loading both native
ONNX bindings into one process produced a shared-library version error.
New regression red then green; full pnpm verify passed with 843 Vitest
passes across gate runs and 25 packed contracts. Full D1 ONNX WebGPU
graph inference remains unverified. Encoder and retrieval retain 3.8.1;
their existing tokenizer/model integration needs separate qualification.
