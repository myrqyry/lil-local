# Full Gemma 4 E4B browser qualification — 2026-11-17

User explicitly directed reuse of the working full E2B multimodal path, not
the retired optimized text-only packages. The same native LiteRT-LM 0.19.0
classic worker, locally staged WASM, GPU vision and CPU audio is used for
the experimental full E4B variant. Source resolver accepts pinned full E2B
and E4B, never the optimized web files as multimodal. Full E4B catalog
entry is explicitly experimental/load blocked; no positive capability
qualification has been added to its shared manifest.

Downloaded only the official full E4B artifact to existing Windows
AI-Storage/LLM/lil-local-Gemma4 (not Linux system partition). The preexisting
full E2B file is retained. No previously deleted text-only exports downloaded.
Full E4B file: gemma-4-E4B-it.litertlm, 3,659,530,240 bytes, revision
2eee7ac325f20eb8c9ac1d0e972f7c84663062da, SHA256
0b2a8980ce155fd97673d8e820b4d29d9c7d99b8fa6806f425d969b145bd52e0.
Full-file digest matches the existing shared manifest and HF metadata.

Real production-built Lil Local browser test:
- Initial headless browser environment did not expose a hardware adapter.
- Headed Chrome Beta exposed NVIDIA Turing via X11/WebGPU. Local WASM
  HTTP 200, verified file size and digest, no automatic checkpoint fetch.
- Full E4B with GPU vision/CPU audio and eight image slots: native abort
  during load. Retried with only one slot and verbose diagnostics.
- Runtime parsed header/metadata, built tokenizer and cached TFLite
  sections 2,3,5,10,6,8,7,12, then aborted at caching section type 1,
  before native generation. This is not a demonstrated VRAM or WASM
  memory-limit root cause. No text, image, audio or thinking output
  was produced. Do not infer full E4B capability from E2B success.
- Full E2B independently passed Veyax production-service native
  text and actual image reaction on NVIDIA Turing this day, using
  the same shared classic worker and 0.19.0 local WASM.

Reproduce E4B (expects current native abort until fixed):

    LIL_LOCAL_GEMMA_VERBOSE=1 LIL_LOCAL_GEMMA_HEADED=1 CHROME_PATH=/usr/bin/google-chrome-beta LIL_LOCAL_GEMMA_VARIANT=full-e4b LIL_LOCAL_GEMMA_WEB_MODEL="/path/to/gemma-4-E4B-it.litertlm" pnpm test:gemma4:browser

Logs are local /tmp/lil-full-e4b-real{,-retry}.log. No new runtime or
dependency. Next investigate native loader/memory diagnostics and a
qualified newer LiteRT-LM runtime before promoting full E4B.
