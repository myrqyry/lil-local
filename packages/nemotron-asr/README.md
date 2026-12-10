# @lil-local/nemotron-asr

Opt-in, reusable browser ONNX speech recognition for **Nemotron 3.5 ASR
Streaming 0.6B INT4**. This is the original Lil Local playground inference
implementation moved into a public package, not a second model runner.

Includes the MIT-licensed upstream-adapted model driver, log-mel frontend,
worker entrypoint, and typed client. See `LICENSE.upstream.txt`,
`docs/verification/2026-11-02-nemotron-browser-asr.md` in the repository,
and the original project at People-11/Nemotron_Web. **The NVIDIA model files
have separate licensing terms** and are not bundled with this package.

## Public API

```ts
import {
  NemotronClient, decodeAudioFile, logMelSpectrogram,
  CHUNK_SAMPLES, validateAudioSamples,
} from '@lil-local/nemotron-asr'

const client = new NemotronClient({
  assets: {
    // Required host asset unless using the default playground URL:
    jointModelUrl: '/models/nemotron/joint-argmax.onnx',
    // Optional override: modelRoot: '/cached/nemotron-model',
  },
})
try {
  // No weights/worker are downloaded during module import or catalog discovery.
  await client.load(console.info, 'wasm') // explicit user action
  const pcm = await decodeAudioFile(selectedFile)
  validateAudioSamples(pcm)
  const padded = Math.ceil(pcm.length / CHUNK_SAMPLES) * CHUNK_SAMPLES
  const mel = logMelSpectrogram(pcm, padded)
  const text = await client.transcribe(mel, 101, console.info)
  console.log(text)
} finally {
  await client.dispose()
}
```

The original playground hosts `joint-argmax.onnx` at
`/nemotron-web/joint-argmax.onnx`; that remains the default for compatibility.
**Every external consumer must provide the same small optimized joint ONNX
graph at an accessible URL** using `assets.jointModelUrl`, and must ensure its
WebGPU/WASM ORT runtime assets can load from that origin. The pinned remote
encoder, decoder, tokenizer and `.data` files load only after `client.load()`;
`assets.modelRoot` lets a consumer use a local/cached source instead.

`client.startStream(langId)` then `client.pushAudio(mono16kSamples)` supports
worker-side streaming. The centered STFT waits for 40 additional source
samples (2.5 ms at 16 kHz) before emitting a non-final chunk; a flush
pads the final window with silence. Capture block cadence may add latency.
The worker client bounds outstanding audio by both message count
(`maxPendingAudioChunks`, default 150) and PCM sample count
(`maxPendingAudioSamples`, default 48,000, or three seconds at 16 kHz).
A single final flush has a separate reserved slot and the same per-message
sample budget. Excess audio rejects before copying or posting; callers must
handle rejection and mark the transcript incomplete or retry retained audio.
For lossless batch input, await each bounded chunk before submitting the next.
Accepted audio is never silently dropped or reordered.

`pushAudio` copies caller-owned PCM before using a
transferable; a consumer can reuse its AudioWorklet buffers safely.
The client owns its worker. Microphone or tab permission, capture/worklets,
source timestamps, episode/commentary policy and playback are **app concerns**.
There is no cloud ASR fallback. An explicit WebGPU backend request fails
closed; `auto` can fall back to WASM if GPU initialization fails.

Do not assume that the bare worker has saved output, disk persistence, model
integrity checking, or native cancellation beyond its implemented API.

## Verification boundaries

- Reuses previously verified original Chromium ONNX transcript path (see
  `docs/verification/2026-11-02-nemotron-browser-asr.md`).
- `pnpm --filter @lil-local/nemotron-asr test` and `typecheck` check the public
  interface and worker message contracts without loading the model.
- `pnpm test:compatibility` packs, installs, imports and builds the public
  package in a separate consumer.
- Actual Chromium was used to instantiate and dispose a real worker from the
  relocated package with no HTTP requests outside localhost.
- Subsequent full-model WASM/WebGPU and simulated-microphone qualification is documented below. Physical microphones, other platforms and sustained-session performance remain unqualified.

## Optional portable file decoding

The default `decodeAudioFile(file)` still uses Web Audio. Consumers
can explicitly supply a compatible local Symphonia module:

```ts
const pcm = await decodeAudioFile(selectedFile, {
  moduleBytes: localWasmBytes,
  maxSamples: 16_000_000,
  signal: controller.signal,
})
```

The worker decodes bounded bytes to owned interleaved PCM with source
rate and channel count. `decodePortablePcm(bytes, moduleBytes, options)`
also exposes this raw result for other consumers. Each call owns a
one-shot worker with cancellation and timeout; caller arrays are not
detached. There is no automatic fallback or remote decode. The
ASR adapter supports mono/stereo at 8–96 kHz; 16 kHz bypasses Web
Audio entirely; other rates encode in-memory IEEE float PCM WAV and
use the same OfflineAudioContext.decodeAudioData resampler as the default
path. Raw codec scaling can still differ. Abort cannot interrupt an
already-started Web Audio decode operation,
but its result is discarded. The input and decoded sample caps are
logical limits, not hard peak-memory limits.

Build the optional module from `native/symphonia-audio`; the
checked-in source enables WAV/PCM, FLAC, MP3 and Ogg Vorbis only.
No generated module, model weight or new network fetch is bundled.
The playground default is unchanged.

Physical Chromium verification: native-rate 16 kHz and 48 kHz
stereo Vorbis reached the real log-mel frontend (32,137 / 32,045
16 kHz samples; 201 frames each). Short Vorbis preserved all 3,200
frames vs Chromium's 2,944 and matched independent PCM16 within one
half LSB (1.53e-5). Invalid bytes, sample budget, abort, retry and
caller ownership passed with no external HTTP requests. Real model inference was subsequently tested; see
`docs/verification/2026-12-04-portable-audio-asr.md` for transcript
parity and the separate failed recognition-quality gate.

## Real-speech and streaming verification

On the public LibriSpeech dummy validation row 1 (4.815 seconds,
16 kHz FLAC), explicit English prompt 0, Chromium WASM inference
produced exactly the same transcript through Web Audio, portable
Symphonia, and streaming 320-sample pushes plus final flush (nine
model chunks). Raw WER was 10%, solely Mr./Mister normalization.
The independent Torch/Slaney raw log-mel comparison passed, and
regression tests protect against zero-padding the last centered
window before real future samples arrive. This does not qualify
automatic language detection, physical microphones, WebGPU,
long sessions, or general speech accuracy. See
`docs/verification/2026-12-04-nemotron-real-speech-streaming.md`.

### Hardware WebGPU acceptance

The local RTX 2070 SUPER passed explicit WebGPU file and streamed
inference with transcript parity against the prior WASM reference.
A GPU tensor lifetime correction disposes retained tensors before
their owner sessions; actual GPU cleanup passed. See
`docs/verification/2026-12-05-nemotron-webgpu.md`. Hardware adapter
availability can vary by browser launch; no software fallback is
counted as WebGPU acceptance.

### Browser capture integration

The playground's real microphone panel passed repeated start/stop,
20-second and 6-second simulated recordings, final flush and active
unmount on hardware WebGPU. All worker requests drained and tracks
ended, with model disposal acknowledged. The explicit local asset
override uses the existing client contract. See
`docs/verification/2026-12-05-nemotron-microphone-browser.md` for
sample-count evidence and the opt-in simulated-device smoke test.
Physical microphones, sustained WASM capture and bounded backpressure
are not yet qualified.
