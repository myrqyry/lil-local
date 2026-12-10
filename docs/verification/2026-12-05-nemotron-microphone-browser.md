# Nemotron browser capture and lifecycle (2026-12-05)

> Follow-up (2026-12-10): the client now enforces count/sample backpressure;
> the unbounded queue statement below describes the original test state.
> See [current package usage](../../packages/nemotron-asr/README.md) and
> [the regression evidence](2026-12-10-priority-enhancements.md). No new
> physical-microphone or overload qualification is claimed.

## Scope and setup

Actual playground NemotronAsrPanel, browser getUserMedia, AudioContext at
16 kHz, production AudioWorklet and ONNX model worker. Chromium
158.0.8127.88 on yuzu-mint, NVIDIA RTX 2070 SUPER, explicit WebGPU,
English prompt 0. Use Chromium's simulated media device with a WAV
derived from the public LibriSpeech validation row 1 described in
2026-12-04-nemotron-real-speech-streaming.md. No physical microphone
was opened and no personal audio was captured.

The actual panel originally offered no way to pass local model asset
locations despite the package's existing assets contract. The first
offline harness attempt failed to reach model-ready. Added optional
NemotronAssets to the panel and forwarded them to NemotronClient.
Default catalog behavior and backend selection are unchanged. The
harness mounts the actual React panel and provides explicit same-origin
model and joint graph locations; no model/audio downloads during the
test. It blocks external requests and rejects page exceptions.
The GPU smoke requires a non-software adapter and explicit WebGPU.
ORT issued its usual warning that some shape-related ops may execute
on CPU; this is not a whole-model WASM fallback.

## Results

First successful smoke: 20 s and 6 s recordings, 1,310 completed
audio requests, two ended tracks, peak 16 outstanding requests.
Strengthened repeat measured actual submitted PCM, worker errors,
flush completion, and active-recording unmount cleanup:

| Operation | Audio samples submitted | Audio requests (cumulative) | Result |
|---|---:|---:|---|
| 20 s record and finalize | 321152 | 1004/1004 | Transcript and flush complete, track ended |
| 6 s repeat and finalize | 96256 | 1305/1305 | Transcript and flush complete, track ended |
| ~2 s capture then unmount | 31680 | 1404/1404 | Track ended, pending work drained, model disposed |

The first two captured durations (20.072 s, 6.016 s) match their
scheduled intervals within the test's one-second tolerance.
Both finalized transcripts contained the expected "Quilter" speech;
not a word-error-rate assessment of looped capture. The peak pending
request count was 19 (observed, not a policy or memory bound).
Two explicit flushes, one model disposal ACK, zero worker errors,
all three tracks ended, no external requests or page exceptions.
Exit 0; repeated start/stop and live unmount qualified.

Active unmount intentionally releases resources, not a transcript
finalization operation. This does not prove that every source sample
survived browser/device DSP, only captured duration, delivery and
inference. The UI still uses its existing unbounded asynchronous
queue. CPU/WASM may accumulate backlog when slower than real time;
sustained CPU capture, explicit queue bounds, physical microphones,
long-duration GPU stability and other browser/device combinations
are not qualified.

## Reproduce

Stage the exact pinned local model assets as described in
2026-12-04-portable-audio-asr.md, and the public FLAC recording
as described in 2026-12-04-nemotron-real-speech-streaming.md.
From the repository root:

```sh
ffmpeg -v error -stream_loop 5 -i "$RECORDING" -ar 48000 -ac 1 -c:a pcm_s16le /tmp/nemotron-mic-fixture.wav
CHROMIUM_PATH=/usr/bin/chromium node scripts/nemotron-microphone-browser-smoke.mjs \
  /tmp/nemotron-mic-fixture.wav "$MODEL_DIR" 20
```

Only test-supplied media is used; the script is opt-in and requires
pre-staged model assets. Nothing is uploaded, no driver or browser
global preferences are modified. Vite and browser sessions close
in finally. The default app continues to use its existing model
locations unless a host explicitly supplies assets.
