# Supertonic 3 INT8 — browser-local speech synthesis

Open **Synthesize speech → Supertonic 3 · Local INT8 speech** in the
playground. Load the optional WASM package, enter up to 256 characters,
choose one of ten speakers, choose a language (31 languages and Auto),
and generate speech. Speed, denoising steps and seed are adjustable.
Audio is generated at 44.1 kHz mono, with peak headroom, playback and
WAV export. Cancel terminates the dedicated worker; reload to continue.
Unload releases the worker and output. No microphone or reference
recording is required. No native bridge or cloud inference.

## Prepare local assets

Download the official [Sherpa-ONNX v2.0.4 Supertonic 3 WASM INT8 package](https://github.com/k2-fsa/sherpa-onnx/releases/download/v2.0.4/sherpa-onnx-wasm-simd-2.0.4-sherpa-onnx-supertonic-3-tts-int8-2026-05-11.tar.bz2).
Archive SHA256:
`e936ed0f02fb596ba75882eedda5640252eb43058906fbdcafbd4c73d09901f3`.
Extract it and include the upstream notices named SHERPA-LICENSE,
ONNXRUNTIME-LICENSE, ONNXRUNTIME-THIRDPARTYNOTICES.TXT and
SUPERTONIC-LICENSE (from the official Supertonic 3 INT8 model bundle).
See [Sherpa](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.4/LICENSE),
[ONNX Runtime](https://github.com/microsoft/onnxruntime/tree/v1.28.2)
and [Supertonic](https://github.com/supertone-inc/supertonic).
From the repository root:

```sh
node scripts/prepare-sherpa-supertonic.mjs /path/to/extracted-package
pnpm --filter playground build
```

Optionally supply an external staging directory as the second argument.
The preparation script verifies all four model/runtime assets and
preserves the supplied licenses. The browser independently verifies the
bytes before executing the code. Extracted assets are about 160 MB;
the prepared asset directory is git-ignored. A missing package produces
an explicit loading error. No remote model host is contacted.

## Verified behavior

The real Chromium UI test generated seven WAVs. Fixed seed 42 repeated
byte-identical PCM. Changing speaker, seed and denoising steps changed
the waveform; 1.5x speed shortened the 2.20-second utterance to 1.47
seconds. Normal synthesis took approximately 1.4–1.5 seconds on the
tested desktop CPU/WASM runtime after initialization. Spanish produced
2.64 seconds of valid PCM. Cancellation during synthesis, reload,
unload and WAV export passed; zero external network requests.
The full `pnpm verify` passed.

An independent offline English Whisper tiny.en transcription recognized
both normal-speed speakers and the alternate seed exactly for the one
tested English sentence. The 1.5x sample omitted the last word in its
transcript; the three-step sample had a substitution. Normal speed and
five steps remain defaults. These results do not establish general
intelligibility, subjective quality, other languages, mobile performance
or GPU acceleration. Spanish audio format and synthesis, not Spanish
intelligibility, were verified.

Reproduce the browser test after building:
`node scripts/supertonic-browser-smoke.mjs`.
