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

## 2026-11-18 follow-up

Registry latest stable JS SDK remains 0.19.0. Isolated official
0.20.0-nightly.20261117 npm tarball (integrity
`sha512-4WKVlpFFDviNdU2ooakWYXTDXgdA9VEz6q5OWpUUGNz10Tqf5Av9JhqH2B8ErfviXc9qz0fqQhiDoIORh4mysA==`)
was tested against the same worker code and the installed wasm-utils 2.6.0,
with its own matched local WASM. No dependency/lockfile change.

- Nightly changed encoder enums: stable CPU=3/GPU=4, nightly CPU=2/GPU=3.
  Original hardcoded numbers cause Unsupported encoder backend: 4. Fixed
  shared worker to use public SDK Backend.CPU/GPU, regression red then green.
- Full E4B still aborts at the same TFLite model caching section on nightly.
  An isolated JS Memory.grow trace recorded successful growth to
  1,476,919,296 bytes, no observed grow failure before abort. Both SDKs
  remain wasm32; upstream loader constructs a std::vector<char> sized to the
  entire TFLite section (runtime/core/engine_advanced_impl.cc).
- Parsed local LiteRT-LM v1.5 FlatBuffer header: E4B tf_lite_prefill_decode
  begins at 1,354,334,208 and ends at 3,614,377,584, size 2,260,043,376
  bytes, exceeding signed 32-bit ptrdiff max. E2B same section 818,275,184
  bytes. Oversized contiguous vector is a strong explanation; no
  assertion-enabled C++ stack trace yet proves the exact throw site.
- After the enum fix, stable 0.19.0 real E2B with actual NVIDIA Turing WebGPU,
  classic worker, GPU vision, CPU audio, one image slot: load 12,483 ms,
  text Paris, image Yellow, WAV The secret word is banana. No substitution.
- Current model card (revision f254b5ba6e36f7d89cc7892e268e9877bc20f0a0)
  explicitly recommends a distinct E4B -gpu file for browser use. The remote
  16 KiB file headers (HTTP 206, bytes 0-16383) show the GPU package has
  tf_lite_artisan_text_decoder and vision/audio encoders, adapters, end
  tokens; the retired -web package contains just the Artisan text decoder.
  Correct the previous blanket assumption about -gpu. Presence of sections
  is not proof of functional multimodal inference; GPU artifact qualification
  is separately required.
