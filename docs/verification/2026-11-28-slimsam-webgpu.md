# Experimental SlimSAM FP16 WebGPU

## Scope and contract

The reusable session now accepts explicit `{backend:'webgpu-fp16'}` or the existing default `wasm-q8`. It checks for a hardware WebGPU adapter and shader-f16 before model loading. No application defaults, one-shot API, model revision or existing Q8 catalog changed. A failure propagates without silently retrying CPU; callers own worker termination and any explicitly selected fresh-session fallback. Experimental FP16 catalog is exported separately so older consumers do not accidentally offer unsupported asset/backend combinations. Publisher SHA-256 and byte sizes are pinned for both new files (12,170,657 + 8,550,118 bytes). The shared verified installer qualified all six distinct Q8/FP16 files including the two common JSON files.

## Exploratory benchmark

Real Chrome Beta on NVIDIA RTX 2070 SUPER/Turing, driver 615.71.09, 8 GiB total VRAM with concurrent desktop usage; Transformers.js installed runtime, immutable Xenova/slimsam-77-uniform revision 5850ab45f587c112167512ffef949107115e26a0. Three synthetic 128 x 128 scenes, two point prompts each, standard processor, separate browser pages per configuration. Encoder-only milliseconds:

| Backend | First | Second | Third |
|---|---:|---:|---:|
| WASM Q8 | 6093 | 5594 | 5493 |
| WebGPU Q8 | 2061 | 1608 | 1551 |
| WebGPU FP16 | 793 | 313 | 280 |
| FP32 WebGPU encoder, Q8 WASM decoder | failed | — | — |
| FP32 WebGPU | failed | — | — |

Both FP32 configurations reported Vulkan out-of-device-memory followed by WebGPU invalid-buffer validation errors. No GPU memory capacity or universal incompatibility is inferred. Q8 GPU prompt decoder was slower than CPU in this run (224–244 ms warm versus 121–137 ms); FP16 warm decoder 36–59 ms. The adapter was identified as hardware NVIDIA with shader-f16. The attempted GPU kernel profiler returned no events, so no per-operator GPU assignment or absence of ORT internal CPU execution is asserted.

## Actual public session qualification

Reproduce from repo root: `node scripts/slimsam-webgpu-browser-smoke.mjs` (optional CHROME_PATH). Fresh isolated browser context, two explicit sessions on separate pages. Shared verified installer acquires both variants in the actual Transformers cache, then external Hugging Face model requests are blocked; no such requests were attempted during inference. Runtime/CDN requests remain allowed. Real session API, actual model outputs, all three fixtures with two clicks each. No user art, ROM or existing profile.

| Operation | WASM Q8 ms | WebGPU FP16 ms |
|---|---:|---:|
| Initial select | 9224 | 3131 |
| Same image / alternate point | 140 | 44 |
| Changed image 2 | 5964 | 415 |
| Repeat on image 2 | 126 | 47 |
| Changed image 3 | 5937 | 404 |
| Repeat on image 3 | 126 | 78 |

All six CPU and six GPU selections returned nonempty, valid scored masks with a best candidate IoU >= 0.9994 against the known synthetic target. The best CPU ground-truth candidate matched at least one GPU candidate with IoU >= 0.99962 in all six comparisons. Top-ranked candidates do not necessarily match (first square top-ranked mask IoU between backends 0.57671). Preserve review; do not infer automatic mask equivalence or rank consistency. These are individual synthetic trials on one hardware/browser configuration, not broad artwork, GPU memory plateau, full production worker UI, fully offline startup or cross-device qualification. No automatic application rollout.

RED/GREEN tests verify default selection, explicit preset, missing shader-f16 failure, no fallback on GPU failure and catalog consistency. The public browser smoke passed.
