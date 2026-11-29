# Singing CTC: native-qualified conversion candidate

This is a candidate for a future browser audio-alignment package, not an installed or browser-qualified model. Native evidence comes from Droplette Music checkpoint `7534b96` and the Songloom port `de3fa35` (2026-11-28). No local checkpoint paths, music, or model weights are part of this repository.

## Pinned input

- Hugging Face: `mrfakename/w2v-bert-2.0-music-lyrics-ctc`
- Revision: `1be91455793f86de803ac0707303a0998e423ce1`
- Architecture: `Wav2Vec2BertForCTC`, 24 layers, hidden width 1024, 16 attention heads, relative-key positional embeddings, 921 vocabulary classes.
- `model.safetensors`: 2,325,850,852 bytes. Verify artifact hashes before publishing a conversion; the observed size alone is not integrity verification.
- Optional `aux_heads.safetensors`: 1,484,504 bytes; VAD and pitch heads require separate qualification; their current native outputs are not calibrated estimates of ground truth.
- Processor: SeamlessM4T 16 kHz mono, 80 Mel bins, stride 2, feature projection width 160, attention mask, right padding value 1. Preserve the actual processor contract rather than substituting Nemotron's existing frontend.

## Native reference to reproduce

Droplette's `scripts/music_ctc_benchmark.py` and `scripts/music_acoustic_evidence.py` extract full-vocabulary log-softmax, then project explicitly selected English columns without renormalizing. Blank ID 0, separator ID 1, 50 Hz clock; 24-second core windows with 2 seconds of context. `scripts/singing_alignment.py` combines the singing word starts with localized MMS end evidence. Do not describe last-character end times as true word ends or claim the singing encoder alone yields the complete hybrid timings.

The recorded eight-song annotated evaluation covered 2,356 words: hybrid starts 98.175% within 300 ms, ends 89.559%, both 89.092%. English reference alignment only; held-out training provenance unknown. CUDA FP16 is native-qualified, not a WebGPU/LiteRT result. Optional vocal scores are not independently calibrated. The native pipeline is offline, noncausal, and opt-in.

## Browser qualification sequence

1. Establish export parity for the feature extractor, attention mask and CTC logits against the pinned native reference. Begin with a short fixed-shape encoder window; keep a full 921-class softmax before gathering compact log-probability columns. Record output shape, frame-clock mapping, finite-value checks and actual numeric error.
2. Test an ONNX/WebGPU or LiteRT artifact on a real browser backend. Measure compilation, actual execution, precision, memory and cancellation; reject silent fallback. Only then evaluate quantization or long-window stitching.
3. Evaluate token spans against trusted native CTC forced alignment, including repeated letters, unsupported tokens, empty/no-path cases and reference edits. Reuse the native idea of a byte-bounded, reference-independent acoustic cache keyed by input hash, model revision, precision and extraction contract.
4. Qualify MMS separately if full hybrid word ends are required; a CTC-only browser port is onset evidence, not the complete provider. Keep auxiliary pitch/voicing outside a promoted manifest until independently evaluated.

Browser conversion, browser inference, and package promotion remain unverified. Do not list this as a runnable playground model yet.
