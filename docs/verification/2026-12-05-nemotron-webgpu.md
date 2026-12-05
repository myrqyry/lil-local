# Nemotron hardware WebGPU and model lifetime (2026-12-05)

## Qualification

Actual pinned 0.6B INT4 ONNX model, existing LibriSpeech row 1
(4.815 s, 77,040 samples, English prompt 0), Chromium 158.0.8127.88,
NVIDIA RTX 2070 SUPER, Turing 0x1e84. Headless Vulkan/ANGLE,
hardware adapter checked before inference, no software adapter or
WASM fallback accepted. Model files staged locally, external browser
requests blocked. Existing CPU/WASM reference in
2026-12-04-nemotron-real-speech-streaming.md.

Two real runs completed model execution but threw "null function"
at disposal. Phase logging confirmed that the final streaming flush
returned successfully, isolating the failure to resource release.
Two intervening launches failed adapter discovery; those attempts
were not counted as model acceptance. No global browser, OS or
driver configuration changes.

## Fix

GPU-backed persistent cache/decoder tensors must be destroyed before
their owner sessions. Previous disposal released all sessions first.
RED test models the ownership boundary and rejects tensor destruction
after session release. GREEN reverses the order and retains session
release in finally. All 15 package tests and TypeScript checks pass.

Actual post-fix GPU acceptance completed with exit 0, including
successful final flush and disposal. All three transcripts exactly
match the previous CPU/WASM reference; raw WER 10%, only Mr./Mister.

| Path | GPU inference time |
|---|---:|
| Web Audio file | 1179.6 ms |
| Symphonia file | 916.7 ms |
| 320-sample streaming pushes, 9 chunks including flush | 927.7 ms |

Model load: 3194.7 ms. Previous streaming WASM run: 18407.1 ms.
Observed 19.8x difference, not a controlled speed benchmark. The
streaming test feeds existing PCM, not a real-time microphone.

## Reproduce

Stage the same local model, WASM and recording as in the prior receipt.
From repo root:

```sh
CHROMIUM_PATH=/usr/bin/chromium node scripts/portable-audio-asr-smoke.mjs \
  "$WASM" "$RECORDING" "$MODEL_DIR" webgpu \
  "NOR IS MISTER QUILTER'S MANNER LESS INTERESTING THAN HIS MATTER" 0 stream
```

The smoke harness now selects Vulkan/ANGLE for explicit WebGPU, logs
hardware adapter identity, rejects software adapters, and reports
flush and disposal boundaries. Adapter discovery can be intermittent.
Default application behavior is unchanged. Physical microphone,
long-running streaming, other GPU/browser combinations and general
speech quality are not qualified.
