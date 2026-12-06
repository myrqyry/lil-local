# Unlimited-SVG browser candidate and tracing baseline — 2026-12-05

Status: blocked for browser inference on tested RTX 2070 SUPER; native CUDA reference remains usable. No browser adapter or runtime default was enabled.

## Asset acquisition and ABI

Pinned [languel/Unlimited-SVG-WebGPU](https://huggingface.co/languel/Unlimited-SVG-WebGPU/tree/9382b3199d1c5a0c33dd3696050b8397c43312f0), all nine manifest files downloaded outside repository. Exact lengths checked and all six LFS binary hashes matched Hugging Face revision metadata; JSON files acquired from the same pinned revision. ONNX graph metadata inspected without loading external data. Encoder float32 [1,3,2048,2048] -> [1057,1280]; decoder float32 inputs_embeds [1,S,1280], 24 dynamic past KV inputs [1,10,P,128], logits [1,129280] plus present KV. Encoder data sidecar `encoder_fp16.onnx.data`; decoder data sidecars `decoder.onnx.data0` and `decoder.onnx.data1`. Prompt BOS 0 + 1057 image embeds + ids 125430,28; EOS 1. No weights bundled.

## Hardware results

Chromium 158, NVIDIA Turing device 0x1e84, roughly 6 GiB free before runs (other GPU workloads active), ORT Web 1.31.1. Loopback-only assets, external requests blocked, explicit WebGPU request. Initial hand-written probe incorrectly forced JSEP WASM glue onto a newer runtime (`webgpuInit is not a function`); using matching ORT auto-selected glue corrected startup. Encoder session loaded in 4.88 s, then actual circle inference failed with Vulkan `VK_ERROR_OUT_OF_DEVICE_MEMORY` and invalid buffer at Softmax. Independent checked-in encoder-only probe reproduced it after 4.94 s session load, exit 1, release executed. Do not treat session load as inference success. No other GPU workloads terminated.

Older installed ORT 1.22.0-dev.20250409-89f8206ba4 also produced thousands of WebGPU validation errors, returned an invalid all-zero embedding (rejected as evidence), then failed decoder prefill at MatMulNBits `cannot convert shape`. Not a viable downgrade. No valid browser SVG or decoder rate obtained. Probe browser and server closed, GPU free memory returned to ~6 GiB. Memory pressure is observed; the exact allocation/retention mechanism remains unverified. Do not silently reduce model resolution or route to CPU/cloud.

Reproduce with verified local files and an opaque 2048-square fixture:

```
node scripts/unlimited-svg-encoder-browser-smoke.mjs MODEL_DIR INPUT_PNG
```

Optional diagnostic, not a CI success gate. It fails on nonhardware adapter, wrong shape, zero/nonfinite embeddings, page errors, GPU errors or external requests. No decoder is invoked by this encoder-only probe. Syntax check passed, real execution failed as documented. Full workspace verify not run for this diagnostic-only slice.

## Deterministic baseline

Installed VTracer 0.6.11 Python wheel into isolated external storage, no system Python changes. Used default `convert_image_to_svg_py(input, output)`, three wall-time measurements per fixture (median, conversion only). Rendered with Inkscape to 1024x1024 and measured RGB as in [native receipt](2026-12-05-unlimited-svg-native.md). Neural timings from earlier native runs (single measurement, include inference); not a controlled throughput benchmark.

| Fixture | VTracer seconds | VTracer PSNR | VTracer bytes | Native neural seconds | Neural PSNR | Neural bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Circle | 0.2634 | 43.71 | 7698 | 4.32 | 41.69 | 292 |
| Shapes | 0.3187 | 41.94 | 30875 | 4.76 | 33.52 | 619 |

VTracer pixel MAE 0.066/0.139 vs native 0.874/1.302. On simple flat fixtures deterministic tracing is faster and more pixel-faithful; neural outputs are substantially smaller and have descriptive groups. Neither qualifies complex images; tune and expand corpus before establishing a router heuristic.

## Next

Use proven native CUDA as the neural reference, keep deterministic tracing as an independent route. Investigate smaller attention chunks or a corrected browser export/runtime. A separate [Transformers.js-compatible conversion](https://huggingface.co/linoyts/Unlimited-SVG-ONNX/tree/d9f71597c0b90fbb71db3997aaeb00dadf68bc61) was identified, not downloaded or executed; it is not proven equivalent. Do not mark either browser conversion available. Shared safe SVG contract, native consumer adapter, and downstream integration remain open.
