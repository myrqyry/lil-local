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
