# Nemotron real speech and streaming frontend (2026-12-04)

## Scope

Compared the pinned People-11/Nemotron_Web source at
5b37ff1d9fb021db6d9db2ec3a4768e5ee6310e0 with the current
package. Core feature math and RNNT decoding are unchanged from
the pinned reference. NVIDIA's published processor configuration
(https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)
confirms 16 kHz, 128 Slaney bands, FFT 512, Hann window 400, hop 160,
preemphasis 0.97, English prompt 0 and auto prompt 101. The
Transformers reference extractor is in
src/transformers/models/nemotron_asr_streaming/feature_extraction_nemotron_asr_streaming.py.
The ONNX graph's fixed streaming chunk configuration is unchanged.

## Independent numerical qualification

Public dataset hf-internal-testing/librispeech_asr_dummy, clean,
validation row 1 (dataset revision
5be91486e11a2d616f4ec5db8d3fd248585ac07a).
Obtain the source and reference using the dataset first-rows API;
do not commit temporary signed URLs or download model/audio into git.
The recording is 4.815 s mono 16 kHz FLAC (77,040 samples).
The independent Torch STFT and Transformers Slaney filterbank
matched the JavaScript raw mel matrix (128 x 482):
RMS 1.4675342e-5, maximum absolute error 0.00072002411.
This compares raw features prior to attention masking, not the
entire official processor or native model output.

## Streaming bug

A 56-frame chunk at 160-sample hop spans 8,960 samples.
Its last center is at 8,800, and the 400-point Hann window
requires samples through 8,999 inclusive. Previously the live
scheduler emitted a chunk when only 8,960 samples were available,
so 40 real future samples were replaced with zeros.
RED three tests: premature emit, streaming/offline feature mismatch
(max absolute 4.01688), and exact-boundary flush behavior.
GREEN: wait until 40 future samples arrive unless flushing.
No double consumption; retained history still covers the cached
features. With 320-sample capture blocks the added scheduling
delay can be one block, not necessarily only 2.5 ms wall time.
Feature tests execute real buffering, pre-emphasis and STFT,
substituting only the expensive encoder call.

## Real ONNX worker acceptance

Pinned INT4 ONNX model assets staged in RAM, localhost Vite and
Chromium, explicit WASM execution and English prompt ID 0.
External browser HTTP requests blocked; no page exceptions.
Same recording and model session with state reset before each path.

| Input path | Samples | Model chunks | Raw WER |
|---|---:|---:|---:|
| Web Audio file | 77040 | 9 | 10% |
| Symphonia file | 77040 | 9 | 10% |
| Symphonia PCM in 320-sample pushes + flush | 77040 | 9 | 10% |

Reference: NOR IS MISTER QUILTER'S MANNER LESS INTERESTING THAN HIS MATTER

All three returned exactly: Nor is Mr.  Quilter's manner less interesting than his matter

The only WER mismatch is the abbreviation. Smoke gate <=25% passed,
exit 0. Earlier synthetic eSpeak results with auto prompt remain
documented; the different recording and prompt are confounded and
neither can be isolated as the cause. This is a single-utterance
qualification, not corpus-level accuracy or a speed benchmark.
No live microphone capture, sustained streaming, WebGPU, multilingual
or automatic language recognition acceptance.

## Reproduce

Use the pinned model setup from 2026-12-04-portable-audio-asr.md
and stage the public recording as a local file. From repository root:

```sh
python scripts/qualify-nemotron-frontend.py "$RECORDING"
node scripts/portable-audio-asr-smoke.mjs "$WASM" "$RECORDING" "$MODEL_DIR" wasm \
  "NOR IS MISTER QUILTER'S MANNER LESS INTERESTING THAN HIS MATTER" 0 stream
pnpm --filter @lil-local/nemotron-asr test
```

The numerical script requires existing Torch, Transformers,
NumPy and SoundFile dependencies; no model download.

## Controlled language-prompt follow-up

Completed the full workspace gate (exit 0, including packed consumer
and production build) and committed the streaming fix as ce1f6e6.
Ran both remaining cells of the two-recording/two-prompt comparison,
using the same source files, corrected decoder, pinned model and
local WASM worker. Both decoders agreed exactly in every cell.

| Recording | Auto (101) | English (0) |
|---|---:|---:|
| LibriSpeech row 1 | 1/10 WER | 1/10 WER |
| eSpeak original WAV | 4/11 WER | 4/11 WER |

Real-speech auto returned the identical prior English transcript,
passed the 25% gate (exit 0). Synthetic explicit English returned
"Lind Rochal speech recognition test is running in this rowser"
on both decoders; same raw WER as auto, quality gate failed (exit 2).
These observations do not support changing the default language
prompt to fix the synthetic failure. The recording/reference
difference remains the stronger explanation in this narrow comparison;
this is not proof of the model's general synthetic-speech weakness.
No code or default settings changed in this follow-up.
