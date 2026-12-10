# GTCRN — browser-local speech enhancement

Choose **Enhance speech** in the audio catalog, open GTCRN, select a
PCM16 WAV (mono or stereo, 8–48 kHz, 0.25–30 seconds), and load the
local WASM package. Click Enhance speech to compare the mono input
preview and enhanced 16 kHz mono output. Download the enhanced WAV
or unload the runtime. Cancel terminates the dedicated worker.
There is no microphone, upload, native bridge, or cloud fallback.

## Local preparation

Download the official [Sherpa-ONNX v2.0.4 GTCRN WASM release](https://github.com/k2-fsa/sherpa-onnx/releases/download/v2.0.4/sherpa-onnx-wasm-simd-v2.0.4-speech-enhancement-gtcrn.tar.bz2).
Archive SHA256:
`d03b56d2bd04d2ba69af44a62a63e5b0b7d83c6ab2f0f36566bd2ed0df4b05b5`.
Extract it and include the upstream notices named SHERPA-LICENSE,
ONNXRUNTIME-LICENSE, ONNXRUNTIME-THIRDPARTYNOTICES.TXT, and
GTCRN-LICENSE. See the [Sherpa license](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.4/LICENSE),
[ORT license and notices](https://github.com/microsoft/onnxruntime/tree/v1.28.2),
and [GTCRN license](https://github.com/Xiaobin-Rong/gtcrn/blob/main/LICENSE).
From the repository root run:

```sh
node scripts/prepare-sherpa-gtcrn.mjs /path/to/extracted-package
pnpm --filter playground build
```

The preparation script checks the exact four runtime/model hashes and
copies the supplied notices. The worker independently checks those
hashes before executing the packaged code and initializes it using
the verified WASM and data buffers. Only same-origin assets are fetched.
The extracted assets are about 13.7 MB and remain git-ignored. Without
preparation, loading reports that the local assets are unavailable;
nothing is fetched from a remote model host.

## Qualification

The real Chromium UI test processed a 4.88-second synthetic Bark
utterance with added deterministic noise and leading/trailing noise-only
intervals. Downloaded PCM duration was preserved (4.88 seconds, 16 kHz
mono). Noise-only RMS dropped from 0.04530 to 0.00112 (about 32 dB);
output speech was nonzero, external requests zero, unload cleared output.
`node scripts/gtcrn-browser-smoke.mjs /path/to/noisy-fixture.wav`
repeats this test for the qualified fixture with its noise-only lead-in.
The full `pnpm verify` passed. This is CPU/WASM file enhancement,
not real-time microphone processing or a general intelligibility
benchmark; subjective listening and other noise conditions remain
unverified.
