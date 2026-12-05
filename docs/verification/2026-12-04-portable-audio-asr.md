# Portable audio worker: real Nemotron ASR qualification (2026-12-04)

The pinned Nemotron 3.5 0.6B INT4 ONNX model was staged in RAM-backed
storage (six assets, ~755 MiB), then loaded through the existing real
worker from a loopback-only Vite server. Browser external HTTP requests
were blocked and checked; no page errors. Explicit WASM execution, not
a WebGPU or microphone qualification. Same model session per comparison,
reset before each transcription; nine chunks each.

Input: espeak-ng en-us speed 135, "The little local speech recognition
test is running in this browser." Original 22,050 Hz mono WAV
(100,846 samples, ~4.57 s), also encoded to mono 16 kHz Ogg Vorbis.

| Case | Web Audio transcript | Portable transcript | WER |
|---|---|---|---|
| Ogg | Test is running in this router | Test is running in this router | 6/11 both |
| WAV, original implementation | Speech recognition test is running in this rowser | Logan Rochal Speech Recognition test is running in this browser | 4/11 vs 3/11 |
| WAV, corrected resampler | Speech recognition test is running in this rowser | Speech recognition test is running in this rowser | 4/11 both |

The first real Ogg run failed its speech-content assertion. The WAV
comparison before the fix failed transcript equality. The corrected
comparison passed exact equality but still failed the separately
reported 25% WER quality threshold (exit 2). This is functional
inference and narrow transcript parity, not general ASR accuracy.
No real-world speech corpus or WebGPU evaluation.

## Resampling regression

Raw WAV decode was close (RMS ~2.01e-6), but the former
AudioBufferSourceNode resampling path differed from decodeAudioData.
A browser regression reproduced the difference before changing code.
The corrected path uses in-memory IEEE float32 WAV (no quantization)
and the same decodeAudioData resampler as default Web Audio. Native
16 kHz decoding remains independent of Web Audio.

| WAV feature difference | Before | After |
|---|---:|---:|
| PCM RMS | 0.003910902 | 0.00000200604 |
| Log-mel RMS | 0.782704 | 0.000837111 |

48 kHz stereo Vorbis: 96,137 source frames, both resamplers now
produce 32,045 samples (browser rounds down); PCM RMS 1.214e-8,
log-mel RMS 2.037e-6. Short 16 kHz Vorbis still preserves 3,200
samples versus Chromium 2,944. Browser qualification, 11 package
tests, typecheck and full pnpm verify all passed after correction.
No claim of speed gain (single runs, concurrent host workloads).

## Reproduce

Build the optional module as in the native/symphonia-audio README.
Stage tokenizer.json, encoder.onnx, encoder.onnx.data, decoder.onnx,
decoder.onnx.data and joint.onnx.data from the exact MODEL_ROOT in
packages/nemotron-asr/src/model.ts. The local joint-argmax graph is
already in apps/playground/public/nemotron-web. Model downloads are
explicit development setup, not runtime cloud inference.

From the repository root:

```sh
phrase='The little local speech recognition test is running in this browser.'
espeak-ng -v en-us -s 135 -w /tmp/speech.wav "$phrase"
ffmpeg -v error -i /tmp/speech.wav -ar 16000 -ac 1 -c:a libvorbis /tmp/speech.ogg
node scripts/portable-audio-browser-smoke.mjs "$WASM" /tmp/speech.wav
node scripts/portable-audio-asr-smoke.mjs "$WASM" /tmp/speech.wav "$MODEL_DIR" wasm "$phrase"
```

The real-model smoke test separately reports parity and word error
rate; nonzero exit is intentional when recognition quality fails.
The model and speech scratch files are not committed. The optional
path remains explicit; default playground behavior is unchanged.
