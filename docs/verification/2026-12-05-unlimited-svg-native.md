# Unlimited-SVG native candidate — 2026-12-05

Status: two real native CUDA image-to-SVG smoke fixtures passed. This is not a browser adapter, production sanitizer, or quality qualification for photographs. No model weights or runtime are bundled.

## Pinned sources

- [Nairod785/Unlimited-SVG-GGUF](https://huggingface.co/Nairod785/Unlimited-SVG-GGUF/tree/5af350dc5e7b836ba2c0aafde1afc21fa713f354), MIT conversion of Baidu Unlimited-SVG. SHA-256 verified both files: `Unlimited-SVG-Q4_K_M.gguf` (1,950,175,168 bytes, `fa2dd9aec897b611ec4cfc68e2d23c52fddeeb236b90bf1e497b1bc419bffad5`) and `mmproj-Unlimited-SVG-BF16.gguf` (867,581,952 bytes, `a75fccc2c7f877e69dd0f7a6d1f00f12ad93a703aa5302f2db569b2891ac3dea`).
- [Limn engine d7fe2c6](https://github.com/NairoDorian/llama.cpp/releases/tag/limn-engine-d7fe2c6), `llama-limn-engine-d7fe2c6-bin-ubuntu-cuda-12.9-turing-x64.tar.gz`, SHA-256 `241572623654ba622e50374301eccd17ecc9ee8ced71c07ad8914e0e4c0523f5`, matched release checksum. The converter documents the 2048 single-view and chunked SAM attention correction in llama.cpp PR #33456; do not assume the older tiled path is equivalent.
- Browser candidate [languel/Unlimited-SVG-WebGPU](https://huggingface.co/languel/Unlimited-SVG-WebGPU/tree/9382b3199d1c5a0c33dd3696050b8397c43312f0), metadata inspected only. Approximately 2.77 GB including external graph data. Encoder fp16 storage/fp32 compute; mixed-quantized decoder with explicit KV cache, dense routed experts; no browser runtime test yet.

## Actual test

Linux, RTX 2070 SUPER, native CUDA device reported, llama-server build 1 commit d7fe2c6. Start with `-c 8192 -ngl 99 -fa on -np 1 --host 127.0.0.1 --port 19931 --no-webui --no-warmup`, matching model and projector paths. Server loaded in about 1.47 s, returned healthy and advertised vision. Used `/props` media_marker and native `/completion`, prompt `<marker> SVG:`, base64 PNG, temperature 0, cache_prompt false, stream false, generation caps 1536/2048. No external inference. Both stopped on EOS. The test server was terminated after runs and listening port closed.

Fixtures: 2048x2048 RGB white background, Pillow. Circle: ellipse bounding box (512,512,1535,1535), fill #df2020. Shapes: rounded rectangle (180,260,930,1720), radius 110, #2468cf; diamond vertices (1450,240),(1900,1024),(1450,1800),(1000,1024), #e69b25; inset ellipse (350,490,770,910), #fff1d5. Both outputs parsed as SVG XML using defusedxml, contained groups and paths, passed a narrow element/attribute check (no href, event attributes, style or url references) before Inkscape render at 1024x1024. Compare RGB against Pillow Lanczos resize of input; MAE in 0–255 units, PSNR in dB.

| Fixture | Wall time | Prompt tokens | Generated tokens | Decode tokens/s | Pixel MAE | PSNR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Circle | 4.32 s | 1060 | 111 | 258.0 | 0.874 | 41.69 |
| Shapes | 4.76 s | 1060 | 250 | 269.7 | 1.302 | 33.52 |

GPU free memory observed 6023 MiB before start, 2283 MiB after load, 1607 MiB after first inference, 5955 MiB after teardown; other processes were active, so these are snapshots, not isolated allocation measurements or peak memory. No full context, Q8, deterministic vectorizer, photo, security or browser comparison claim. Native outputs and raw response/log evidence retained locally outside repository.

## Next acceptance boundary

Qualify the pinned browser conversion with real GPU inference and offline asset loading, bounded generation/cancellation and session teardown; compare against native fixtures and a deterministic tracer. Use existing BrowserSubstrate and verified asset-cache mechanisms. Do not expose an executable adapter in the playground until it is wired and tested. Shared SVG sanitization must handle untrusted generated SVG (including namespaces, external resources, CSS, and resource limits) before UI rendering; the smoke fixture allowlist is not that implementation.
