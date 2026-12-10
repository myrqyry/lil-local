# CREPE pitch contours — 2026-12-08

The existing local CREPE playground adapter now analyzes centered 1024-sample
(64 ms) windows at 16 kHz, advanced by 160 samples (10 ms).
It zero-pads the edges, rejects invalid audio and model activations, and
does not timestamp predictions beyond the supplied PCM. Low-confidence
(<= 0.5) and zero-variance frames have null pitch. The adapter releases
per-frame input and output tensors, including on error. The median voiced
pitch is retained alongside the timestamped contour and compatibility Hz
array (unvoiced entries are null). The output panel plots voiced sections
and exports the full timestamp/frequency/confidence CSV with blank
frequency for unvoiced frames.

The old implementation silently truncated at 256 nonoverlapping frames.
The new explicit per-analysis limit is 60 seconds; split longer recordings.
The model is still the existing full FP16 LiteRT model; no new dependency,
automatic download, default backend override, or model substitution.
This remains offline file analysis, not a live microphone or note tracker.

> Follow-up (2026-12-10): the production smoke now exercises worker execution
> and exports a session receipt; a ten-second real-weight responsiveness run
> and direct/worker reload checks are recorded in [the newer qualification](2026-12-10-priority-enhancements.md).
> The measurements below remain the original dated observations.

## Real runtime verification

Model: litert-community/CREPE-pitch-LiteRT/crepe_full_fp16.tflite,
SHA-256 0d83823c1a538ae7454d04bc872bab92bcb9b20f731145d95203c37121cdc077.
Reproduction from repository root:

```sh
pnpm verify
CREPE_EVIDENCE=/path/to/evidence node scripts/crepe-browser-smoke.mjs /path/to/crepe_full_fp16.tflite
```

The evidence directory must already exist. The smoke test loads the actual
production playground via Chromium, selects WASM explicitly, supplies
local real weights and the installed LiteRT.js 2.6.0 WASM assets in place
of the original network downloads, uploads a 0.30-second WAV with an
A4 sine tone between silent sections, runs inference, verifies the plotted
contour and downloads/parses its CSV. No mocked model or inference.
30 frames, 12 voiced; 440.2071 Hz at 0.15 s. Silent start/end have blank
pitch; six central frames within 12 Hz of the fixture frequency. No
uncaught browser errors. Full pnpm verify passed, including 231 playground
tests and package compatibility. Existing bundler size/dynamic-import
warnings remain. The six new adapter regression tests include 17-second
mocked inference, invalid inputs, silence, confidence, shape and cleanup;
this is not a real-weight 17- or 60-second performance qualification.

Only the explicitly selected WASM backend was exercised end-to-end.
WebGPU, sustained live tracking, real vocal/music quality and other
model capacities remain unqualified. This test does not establish the
10 ms analysis interval as live end-to-end latency.

Reference design: IRCAM CREPE Vamp plugin
[5d8da3b8546ddde13f3b13745f35a61bfc334c42](https://github.com/Ircam-Partiels/crepe-vamp-plugin/tree/5d8da3b8546ddde13f3b13745f35a61bfc334c42),
which implements incremental overlapping windows and weighted pitch
decoding. No IRCAM source was vendored. CREPE decoding was already present
in this adapter; the change corrects its scheduling, validation and output.
