# Jeveration conditional generation: export compatibility and CUDA prefix probe

Status: conditional generation not implemented. A separately derived
512-token native CUDA backbone passed synthetic multimodal tests and
exact existing text-to-image reference parity. No changes to installed Sight.

## Source and candidate inventory

- Official implementation https://github.com/Carol-lyh/Jeveration at
  cf74be36efe522bdf49adc3326fe233190731812; official weights
  linlinlinlinsdada/Jeveration at 48c66dceebe76fbfa588072547d5360f8029ee29.
  See prompts.py (patchify, vision_tokens, build_prefix), model.py (decide,
  dense_states), pipeline.py (source_to_image, dense_predict).
- Existing pinned linoyts/Jeveration-int8-ONNX export is T2I only.
  All backbone chunks accept hidden_in [1,L,2560] and position_ids [3,1,L].
  The final chunk slices the last 128 states, the head expects [1,128,2560],
  and the plain decoder accepts codes [1,128] plus CLIP guidance [1,77,768].
  There is no vision encoder or source-conditioned decoder input.
- Bharath0209/jeveration-gguf at 63aac5ddcf48512dda6530938cfba7b10e1a1fbf:
  Q4_K_M 4,431,987,584 bytes; Q8_0 6,481,820,544 bytes. Model card explicitly
  requires Jeveration support not yet present in upstream stable-diffusion.cpp.
  GitHub issue/PR search found no match; not a drop-in replacement for Sight.
- felipedpm/Jeveration-GGUF at cf3dbf7ca3a6992a1546c8c7f721b4b733527020:
  separated heads, LoRA, source decoder branch, dense heads, plus separately
  acquired Qwen backbone and vision projector. Apache-2.0
  https://github.com/felipe-dpmedeiros/edge-jevification at
  acbf0ba3878046e93175c6ac7dac6b0aef4936c3 has a native C++ interface for edits,
  depth, normals, segmentation and animations, but explicitly sets
  n_gpu_layers=0 in jev_pipeline.cpp, initializes the ggml CPU backend in
  jev_common.cpp, and sets vision use_gpu=false in jev_vision.cpp. Requires a
  patched llama.cpp at 171527522610996f5f0acf12334e185156ca8f44.
  Interesting alternative, not qualified on CUDA; do not configure its
  build against a shared llama.cpp checkout (it applies patches).
- Akbartus/Jeveration-Node-GGUF at dccac96655bf7237333f27bdf1b3f34aa4187cb8:
  6.03 GB mixed 4-bit or 7.22 GB 8-bit packed model. Companion
  https://github.com/akbartus/Jeveration-Node at
  d0647e8343851e9710ca3ab38b67f19cad593308 documents Apple Silicon/macOS and
  Node 26 with modified native llama.cpp. Linux CUDA not qualified.
  No reason to introduce Node runtime into Sight.

No new weights downloaded and none of these alternate engines executed.

## Actual native conditional-prefix ABI experiment

scripts/jeveration-prefix-probe.cpp builds three lanes of synthetic FP32
hidden input: baseline, modified visual cells, and baseline with flat
rather than spatial rotary positions. Single unpadded sequence, text head
4 tokens, square visual grid, text after image, 128 decision states.
Spatial positions follow official build_prefix/decide (time constant over
image, row and column axes, compressed text continuation). Position
contract tested independently; actual graph outputs checked for exact shape,
finite values and sensitivity. Existing installed ORT CUDA runtime;
one session per chunk; no changes to models. All 35 assets verified before
runs using the existing native-input script.

| Grid | Text after | Total L | Result |
| --- | --- | --- | --- |
| 8x8 | 16 | 212 | all eight chunks passed, 3 lanes, 4424.82 ms |
| 12x12 | 44 | 320 | all eight chunks passed, 3 lanes, 5126.1 ms |
| 12x12 | 45 | 321 | chunk 0 failed |
| 16x16 | 16 | 404 | chunk 0 failed |

At L=212 final hidden max absolute deltas: changed vision 6.91599,
changed rotary positions 1.05542. Every chunk had actual CUDA node
events (2733 per chunk except last 2739) plus 867 CPU node events
over three runs. At L=320 deltas 9.11042 and 1.48922. At L=321 and
404 layer 0 linear-attention norm Mul_3 fails broadcast of
[10240,128] versus [10272,128] or [12928,128]. This is a tested ceiling,
not proof of every possible length or numerical parity with PyTorch.
Synthetic embeddings are not actual vision features; no decoded edit.

Reproduce with existing local ORT includes/library, verified asset directory,
new output directory and C++17 compiler. Compile defaults (16,16) reproduce
the expected failure; -DJEV_GRID=8 passes, -DJEV_GRID=12 -DJEV_AFTER=44
passes and -DJEV_GRID=12 -DJEV_AFTER=45 fails. Invoke executable with no
arguments for position tests, or MODEL_DIR NEW_PROFILE_DIR for native
execution. Preserve CUDA profiles and verify provider events. Receipts
on Windows drive meristem-cache/jeveration/prefix-probe.L5jPGl.

## Next export gates

Full 512x512 image conditioning uses a 16x16 visual token grid, plus text
and 128 decisions, so it exceeds 320 even without instruction text.
Do not advertise lower-resolution conditioning just because a synthetic
short prefix runs. Re-export backbone with correct linear-attention length
and mask semantics for image inputs; validate numerically against official
reference. Add Qwen vision tower, exact multimodal prompt template and
patchification, source decoder with actual image/task conditioning, and
compare edits for two source images with the same caption and seed.
Dense prediction uses 432 queries (not 128) and distinct task readouts;
requires separate final slice/mask/query/head export and correct spatial
positions/postprocessing. Native CUDA qualification, memory measurements,
and actual OBS integration before exposing any capability.

Only standalone probe and documentation added. Full pnpm verify not rerun;
native compile, position contracts, real CUDA runs and expected negative
boundaries were verified. No production path or installed binary changed.


## Derived 512-token backbone — real native CUDA qualification

The 320-token failure is a structural export limitation: each of the 24
linear-attention layers has five statically unrolled 64-token recurrent
blocks. Increasing the padding length alone cannot extend the recurrence.
`scripts/jeveration-extend-backbone.py` derives a separate candidate from
the exact pinned graph and external-data hashes. It preserves blocks 0–3,
clones block 3 (including the recurrent-state update) three times for
blocks 4–6, and moves the original terminal block to index 7, wiring
its state to block 6. Five chunk-count shape constants per layer become
eight and the padding and output reshape lengths become 512. Existing
weight initializers are byte-identical. The derived graphs pass the ONNX
checker and copied external-data files retain their published hashes.
This is a layout-specific derivation, not a general ONNX optimizer.

The first attempt to share weights through symlinks was rejected by ORT
1.30 external-data path validation. The working derivation uses verified
local copies instead. Original pinned files remain unmodified. Derived
graph SHA-256 and external weight digests are recorded in derivation.json.
The candidate is deliberately not registered in the model catalog or Sight.

| Model | Sequence | Native outcome |
| --- | ---: | --- |
| Original | 320 | passed (5657.34 ms) |
| Derived | 320 | passed (6145.34 ms) |
| Derived | 404 | passed (6381.4 ms) |
| Derived | 512 | passed (6392.1 ms) |
| Derived | 513 | failed (expected traced limit) |

Times above cover all eight chunks with three synthetic lanes per chunk,
session loads and profiling, not image-generation latency. All three
320-token final hidden buffers are byte-identical to the original,
maximum absolute difference 0. All eight graphs have actual CUDA node
events at L=320/404/512, and all three lanes yield finite expected shapes.
L=404 visual/rotary sensitivity maxima are 8.8208 and 1.37326. L=512
maxima are 7.44952 and 1.36297. The 513-token failure is again the
linear-attention norm Mul_3 broadcast, now [16384,128] vs [16416,128].
The experimental native T2I harness can take an optional fourth argument
for the derived backbone root, leaving all other graphs pinned. Complete
cabin T2I with the existing native seed-42 fixture ran in 5389.42 ms;
all 128 sampled codes and all 786432 RGB bytes exactly matched the
previous native reference. Not a controlled latency benchmark.

Reproduce on the existing CUDA-capable local runtime (C++17, Python
onnx/numpy). Set MODEL to the pinned asset directory, CANDIDATE to a
new directory, ORT_INCLUDE and ORT_LIBRARY to existing native headers
and library, and WORK to a scratch directory:

```sh
python3 scripts/jeveration-extend-backbone.py "$MODEL" "$CANDIDATE"
c++ -O2 -std=c++17 -I"$ORT_INCLUDE" \
  scripts/jeveration-prefix-probe.cpp "$ORT_LIBRARY" \
  -Wl,-rpath,"$(dirname "$ORT_LIBRARY")" -o "$WORK/probe-404"
"$WORK/probe-404"
"$WORK/probe-404" "$CANDIDATE" "$WORK/prefix-404"
```

Use -DJEV_GRID=12 -DJEV_AFTER=44 for L=320, comparing lane_0.bin,
lane_1.bin and lane_2.bin with cmp against original model results;
-DJEV_GRID=16 -DJEV_AFTER=124 for L=512 and -DJEV_AFTER=125 for L=513.
The probe now emits raw final hidden buffers for comparison. For T2I
parity, compile scripts/jeveration-native-smoke.cpp with the same
headers/library; run with MODEL, existing verified INPUT_BIN,
NEW_OUTPUT_DIR, CANDIDATE; compare raw RGB and code output with native
reference. Verify derived hashes from the receipt before execution.
No new model weights downloaded. Windows-drive candidate and test
evidence retained under:
the local derived-backbone output directory (not distributed)
and sibling profile/output/log directories.

512 supports a 256-cell visual prefix and 128 decision tokens with up
to 128 tokens left for *all* surrounding text/template tokens, not every
possible long prompt. It is a bounded fixed recurrence, not unlimited
dynamic length. The 432-query dense path still needs its own export.
No actual vision encoder embeddings, source-conditioned decoder, or
official PyTorch conditional numerical reference tested. Those gates
remain before any I2I claim or plugin change. Native CUDA probes and
full T2I parity passed; full pnpm verify not rerun for isolated
experimental scripts.

## Native vision encoder — 2026-12-11

Reused the public Qwen3.5-4B vision tower export, rather than acquiring
the complete base VLM. Candidate onnx-community/Qwen3.5-4B-ONNX,
revision 23ac3352f288351eddcdf141b32f4f66587f7e2d (Apache-2.0 base model).
Only two files acquired:

| Asset | Bytes | SHA-256 |
| --- | ---: | --- |
| vision_encoder_q4.onnx | 338759 | 13ddfd508890feee874b9ff6276913e9ae7894db7b70602917a6528dffa130b9 |
| vision_encoder_q4.onnx_data | 219297792 | 5215b7b0c097d5b070bd18a5a4a60c160a2d5e1ca4eefb7d25eb669ca01f2792 |

Both match publisher hashes. FP32 pixel_values [1024,1536], int64
image_grid_thw [1,3]=[1,32,32], FP32 image_features [256,2560].
This is the base Qwen vision encoder (quantized MatMulNBits Q4);
Jeveration's official frozen vision tower accepts the same patchification.
No independent PyTorch numerical parity or FP16-vs-Q4 quality comparison
has been performed.

scripts/jeveration-vision-input.py implements the official prompts.patchify
layout for RGB uint8, exact resolution (no hidden resize), [-1,1]
normalization and duplicated temporal frames. Three focused unittest cases
passed for individual patch/channel/frame order, invalid shapes/dtypes
and 512x512 dimensions. Initial missing implementation red observed.

scripts/jeveration-vision-probe.cpp uses installed ORT 1.30 CUDA,
one session, cabin/octopus/cabin sequence. Actual original cabin PNG and
native changed octopus PNG both produce finite nondegenerate features.
Session load 328.697 ms; first 284.2 ms, second 157.937 ms, repeat 160.875
ms. Repeated cabin features byte-identical. Different-image max absolute
feature delta 9.33561, mean 0.139304. Profiling records 2493 CUDA and
9 CPU node events across three runs. Not a fully GPU-only claim.

Extended existing prefix probe to accept two actual feature tensors.
At sequence 404 (256 visual tokens, synthetic surrounding text and
decision embeddings), all eight derived graphs completed on CUDA in
6285.3 ms (three lanes and profiling). Changing only the actual image
features yields final hidden maximum delta 10.8372; changing only the
rotary positions yields 7.43091. Derived graph and external weight
hashes rechecked. This qualifies the actual image-to-backbone boundary,
not a full conditional request: actual chat template/token embeddings,
decision-state preprocessing, source-conditioned decoder and end-to-end
image editing remain unverified. Dense prediction remains separate.

Artifacts on secondary drive:
 /media/myrqyry/Windows/meristem-cache/jeveration/vision-probe.A6qY1H
The pinned two vision files, actual feature tensors, patch input fixtures,
and profiling receipts retained. Reproduce from repo root:

    python3 scripts/test-jeveration-vision-input.py
    python3 scripts/jeveration-vision-input.py IMAGE_512.png NEW_PATCHES.bin
    c++ -O2 -std=c++17 -I"$ORT_INCLUDE" scripts/jeveration-vision-probe.cpp "$ORT_LIBRARY" -Wl,-rpath,"$(dirname "$ORT_LIBRARY")" -o "$WORK/vision-probe"
    "$WORK/vision-probe" MODEL.onnx PATCHES_A.bin PATCHES_B.bin NEW_FEATURE_DIR

Compile prefix probe as above, then pass CANDIDATE NEW_PROFILE_DIR
FEATURE_DIR/image_0.bin FEATURE_DIR/image_1.bin. Actual CUDA profiles
must be inspected to qualify a run. No runtime/catalog/plugin changes,
no push. Full pnpm verify not rerun for isolated qualification scripts.

## Real multimodal prompt and code prediction — 2026-12-11

Rendered the pinned Qwen tokenizer_config chat template with Jinja2
using the official SourcePromptTokenizer message shape, image followed
by instruction, generation prompt enabled, thinking disabled. The split
around image_pad and the instruction marker yields head IDs
[248045,846,198,248053], mid [248054], and the same nine-token tail
as T2I. The source prompt helper checks those exact IDs and omits the
image placeholder from the text embedding sequence. With 256 vision
and 128 decision tokens the 512-token candidate permits at most 114
instruction tokens (14 template tokens). Oversize requests fail
explicitly rather than silently clipping to a different instruction.
Three focused node:test cases passed (template, capacity, rejection).

Native input fixture preparation has an explicit --source option,
retaining the established pinned-asset checks and seed-42 state/Gumbel
generator. The native smoke harness accepts the derived backbone root
and a real vision feature file, inserts the 256 visual vectors after the
four-token head, assigns spatial rotary positions, and appends actual
decision embeddings. Runs through the existing image head, writes
FP32 logits [128,8192] and int64 codes [128], then stops. It deliberately
does NOT call the plain decoder in source mode. The CLIP IDs in this
fixture are unused in source mode. Future decoder input must use the
official separate decoder text and task ID, not the generator instruction.
The browser RNG is not the official PyTorch sampling implementation.

| Source | Instruction | Sequence | Native prediction |
| --- | --- | ---: | ---: |
| Cabin | Official anime style instruction | 417 | 4828.62 ms |
| Octopus | Same anime instruction | 417 | 4845.82 ms |
| Cabin | Official watercolor instruction | 444 | 4830.82 ms |
| Cabin | Repeat anime instruction | 417 | 4653.72 ms |

All 35 original model assets and all derived graph/weight hashes verified.
State/time/Gumbel buffers byte-identical across instructions. All 11
graphs (decision, token embedding, eight backbone chunks, image head)
have actual CUDA node events in each run; vision extraction is separate.
All logits finite, all codes in range. Repeat logits and codes byte
identical. Changing only source image changes 127/128 codes (maximum
absolute logit delta 148.25). Changing only instruction changes 105/128
codes (max logit delta 71.3349609375). Sensitivity establishes conditioning,
not semantic edit quality or official-reference numerical parity.

Real negative preflight tests reject truncated features, T2I fixture
passed to source mode, and a source prompt passed without vision features;
none publishes codes. Final rebuild repeated conditional logits/codes
exactly; both original and derived backbone T2I paths produced the
existing reference RGB and codes exactly. No actual edited image yet.
No additional model downloads. No changes to production runtime, catalog,
or installed OBS source. Full pnpm verify not rerun for standalone probes.

Reproduce with existing verified model, candidate, and vision features:

    node --test scripts/jeveration-source-prompt.test.mjs
    node scripts/jeveration-native-input.mjs "$MODEL" "$WORK/source.bin" "$INSTRUCTION" --source
    # Compile native-smoke as documented above; create empty output dir.
    "$WORK/native-smoke" "$MODEL" "$WORK/source.bin" "$OUT" "$CANDIDATE" "$FEATURES"

Receipts and input fixtures:
 /media/myrqyry/Windows/meristem-cache/jeveration/conditional-codes.M5Jpfa

### Next gate: source decoder

Official source_decoder512.pt at linlinlinlinsdada/Jeveration revision
48c66dceebe76fbfa588072547d5360f8029ee29, 1,251,917,483 bytes,
SHA-256 881c0919dfbb2a454d601ef7b2b253b13e97a50d0aa1e6209aa34d76bd76ffb3.
Official tokenizer.py SourceDecoder adds four convolutional stages for
source features, task embedding (IDs 1=edge, 2=depth, 3=colorize,
4=style), and gated replacements of patch states every fourth decoder
transformer layer. It consumes codebook vectors [B,64,1,128], CLIP
guidance [B,77,768], RGB source [B,3,512,512] in [0,1], task [B].
Source decoder checkpoint contains complete decoder weights, not just
the gates; do not assume they equal the existing plain decoder weights.
Use weights_only checkpoint loading and strict model keys, explicit
fixed-shape export with codebook gather, and compare to official
reference under documented dtype. Only then run actual native edit
acceptance. Existing cached Torch 2.14.1+cu130 package located on Windows
drive, not a verified importable environment. System Python lacks
Torch; keep acquisition/build/export on the secondary drive (root has
only ~3.9 GiB free). No decoder weights acquired this pass.

## Official source decoder exported and actual style-transfer images — 2026-12-11

Acquired only the official source_decoder512.pt (1,251,917,483 bytes)
and the pinned decoder source/configuration files identified above.
Checkpoint SHA-256 matched the published digest. Used the existing
ComfyUI Python environment (Torch 2.14.0+cu130, ONNX 1.23.0) read-only;
RTX 2070 SUPER SM75 CUDA FP16 tested. No new Python environment or runtime
dependencies installed. The existing pinned plain ONNX decoder's FP16
codebook initializer is reused, not the standardized decision codebook.

scripts/jeveration-export-source-decoder.py verifies source files,
checkpoint, config, plain-decoder graph/external weights before loading.
It imports the pinned TA-TiTok block module and extracts the exact
official SourceDecoder class without loading the entire VLM.
torch.load uses weights_only=True and mmap=True, strict state dict
loading passed. Entire decoder converted to FP16 on CUDA; this differs
from the official BF16 autocast reference, which is not native to
Turing. Five actual FP16 Torch outputs retained. Fixed-shape legacy
TorchScript ONNX export opset 17, ONNX checker passed.
Result source_decoder_fp16.onnx: 627346532 bytes, SHA-256
eecf179653f86b873beeab6905b198938d22e9e917d6235a11c8dd9a35421fad.
Graph inputs int64 codes [1,128], FP32 text_guidance [1,77,768],
FP32 source [1,3,512,512] in [0,1], int64 task [1]; output
FP32 image [1,3,512,512] before clamp. Learned source gates preserved.
Not a derived plain decoder, and not a BF16 or official PyTorch
full-pipeline parity claim.

The guidance script produces CLIP IDs from the separate official
decoder text (without "Edit the image:" generator prefix). Both anime
and watercolor fixture IDs matched exactly. Existing native CUDA CLIP
tower supplies actual features. The decoder probe reuses the native
ORT harness, runs CLIP then source decoder, and emits raw image
with per-graph profiling. All six native executions succeeded.

| Case | Decoder run ms | Raw mean absolute error vs FP16 Torch | Max error |
| --- | ---: | ---: | ---: |
| Cabin anime | 144.185 | 0.00016108 | 0.00830078 |
| Octopus anime | 130.929 | 0.00018435 | 0.01269531 |
| Cabin watercolor | 125.202 | 0.00015111 | 0.00585938 |
| Change only source image | 134.124 | 0.00018726 | 0.00732422 |
| Change only task ID | 129.571 | 0.00013585 | 0.00341797 |
| Repeat cabin anime | 127.44 | 0.00016108 | 0.00830078 |

Times exclude session load (approximately 510–578 ms), CLIP and
prediction/vision stages. Every decoder profile shows 1089 CUDA node
events, no CPU node events. Native repeat identical raw image.
Fixed codes/guidance with different source image changes raw mean
0.06988; changing only task from 4 to 3 changes mean 0.06150.
Native invalid task and truncated RGB rejected before image output.
Verification script checks finite outputs, mean error <0.002,
max error <0.025, source/task sensitivity, repeat exactness, and CUDA
node profiles. Actual PNGs of cabin anime, octopus anime and cabin
watercolor visually inspected: recognizably preserve source layout,
distinct anime/watercolor rendering. Source-to-image style transfer
has been executed in linked stages with real image feature extraction,
real conditional code prediction, CLIP guidance and native source
decoder, not yet one integrated production API. Task IDs 1/2/3
(edge, depth, colorize) have not been qualified end-to-end; changing
a task ID with style codes is only a decoder sensitivity test.
Dense prediction remains separate.

Artifacts and receipts on the Windows drive:
 /media/myrqyry/Windows/meristem-cache/jeveration/source-decoder.F6YVJF
Includes pinned checkpoint, source/config, export, raw source RGB,
decoder text IDs/guidance, Torch references, native outputs/PNG and
acceptance.json. To reproduce, compile
scripts/jeveration-source-decoder-probe.cpp with the same ORT headers,
library and rpath as native-smoke. Prepare separate decoder CLIP IDs:

    node scripts/jeveration-source-decoder-guidance.mjs "$MODEL" "$NEW_IDS" "$DECODER_TEXT"
    "$PROBE" "$MODEL" - "$IDS" "$CODES" "$SOURCE_RGB" 4 "$NEW_GUIDANCE_DIR"
    # Existing export work directory uses documented fixture filenames and
    # sibling conditional-codes.M5Jpfa; run with explicit local work/model paths.
    "$TORCH_PYTHON" scripts/jeveration-export-source-decoder.py "$WORK" "$MODEL"
    "$PROBE" "$MODEL" "$EXPORT" "$IDS" "$CODES" "$SOURCE_RGB" 4 "$NEW_RESULT_DIR"
    python3 scripts/jeveration-verify-source-decoder.py "$WORK"

The verifier expects the six named native result directories and five
reference buffers specified in the export script. Export refuses to
overwrite an existing ONNX file; large artifacts intentionally remain
outside Git. No installation, catalog exposure, or push. Next:
integrate the proven conditional stages into one bounded-memory worker
with explicit local assets, correct task-specific instruction/decoder
text and cancellation; qualify actual depth/edge/colorize inputs and
then expose in Sight/lil-local. No silent fallback to plain decoder.

Final compiled probe reproduced the cabin image exactly. Full pnpm verify passed (38.73 s, exit 0); existing Vite chunk-size and dynamic-import warnings remain.

## Browser conditional package and playground — 2026-12-11

Reuse the native-qualified 19 conditional ONNX assets without additional
downloads. The separate conditional manifest pins exact sizes and SHA-256
for all 16 extended backbone files, two Q4 vision files and the inline
FP16 source decoder. Namespaced logical paths preserve the original 35
asset IDs. In edit mode the runtime uses official separate generator and
decoder text, typed mode, 114-token instruction limit, 256 spatial visual
tokens, and actual seeded decision states. Colorization uses the same
deterministic grayscale conversion for both input branches; edge and
depth require prepared maps. Sequential 14-session lifecycle, no GPU
residency or T2I host read-ahead for edits. No cloud fallback.

Four focused conditional contract tests cover task wording, grayscale,
patch ordering and sequence/position budget. Local directory tests cover
each conditional root. The production playground has explicit base model
directory plus three conditional folders, a mode-aware prompt and opaque
512x512 PNG/JPEG file picker (up to 16 MiB). Decode occurs inside the
existing admitted worker, and cancellation/retirement retain last-good
output. No persistent folder handles or implicit image resizing.

Real standalone Chromium package acceptance:
- RTX 2070 SUPER, NVIDIA Turing WebGPU adapter, ORT Web 1.31.1.
- Same cabin source and anime caption as native seed-42 test.
- 14 graph sessions released; 31.9074s including graph loads and hashes.
- Output visually inspected, recognizable anime cabin. Compared to
  native CUDA result: 8 of 128 codes differ, mean RGB absolute difference
  4.1496/255. Not cross-backend numerical parity.
- No external requests or uncaught page errors. Existing ORT graph
  constant-folding/provider placement warnings and Q4 vision duplicate
  initializer warnings remain. Not proof of all-GPU operator execution.
- Full pnpm verify passed (37.43s); existing Vite chunk and dynamic-import
  warnings remain.

Reproduce using the existing local assets (no downloads):
    JEVERATION_PACKAGE=1 JEVERATION_EDIT_MODE=style \
      JEVERATION_CONDITIONAL_ROOT="$CACHE/style-transfer-v1" \
      JEVERATION_SOURCE_RGB="$CACHE/source-decoder.F6YVJF/cabin.rgb" \
      node scripts/jeveration-image-browser-smoke.mjs "$MODEL" "$OUT/anime.png" \
      'Convert this image into a clean modern anime illustration, keep the same composition.'

Production test (after pnpm verify/build):
    JEVERATION_EDIT_CACHE="$CACHE" JEVERATION_EDIT_OUTPUT="$OUT" \
      node scripts/jeveration-playground-browser-smoke.mjs "$MODEL" "$CACHE/first-image-42.png"

The test uses explicit folder picks on the three physical directories;
no reliance on browser traversal of symlink folders. Receipts and images:
 /media/myrqyry/Windows/meristem-cache/jeveration/browser-edit.qhjpCd

Production Chromium acceptance passed (135.59 s total, exit 0):
- Real base folder selection, cancellation during backbone stage,
  worker retirement, regenerated original T2I canvas and saved PNG
  SHA-256 exactly match prior reference.
- Three real conditional folder selections, actual PNG source decoding
  in dedicated worker, mode selection, hidden colorize prompt.
- Cancelled style job retains previous T2I image; retry renders identical
  PNG to standalone WebGPU package style result.
- All four conditional modes completed 14 graphs and published valid
  opaque RGB images. All four visually inspected.
- Seven actual workers (two cancelled, five successful), no external
  requests, no uncaught page errors. Browser closed after acceptance.
- No claims of quantitative conditioning quality or cross-backend parity.

| Mode | Browser PNG SHA-256 | Mean absolute RGB difference vs CUDA (0–255) |
| --- | --- | ---: |
| style | 3d0eb5de5c3c60d5adda8811f00af391eb582265a4d58240c86a18f2c76818a3 | 4.1496 |
| hed | 1ca2212fdf0f53b7707b330fd0a8e0babf07e8e959d998f84d3bcc2fd78d1727 | 3.7849 |
| depth | e24ba4704685acaa0a6cbbcfc43c986f32d6921cfbac4e3b8b21d575949639eb | 2.8212 |
| colorize | cef7b30fe16fa7c96495408230a4655feefc16bab74e2180753ee4d40626dd0c | 1.7566 |

Original native OBS path unchanged. Existing local playground dev server is active (HTTP 200 on 127.0.0.1:5176); login configuration unchanged; no publication or downstream repin. Remaining work: dense prediction export, automatic structure-map estimation, memory/latency optimization, portable asset acquisition.


## Dense prediction backbone qualification — 2026-12-11

Official pinned dense.py, model.py, backbone.py, prompts.py, config.py and
pipeline.py specify 576x768 bilinear resized RGB input, 18x24=432
visual cells, 432 learned spatial queries (dense_queries plus
dense_q_vis projection), and three task heads: NYU13 segmentation,
log-depth in meters, surface normals. Each query predicts a 16x16
window; tent-weighted overlap-add produces 144x192 raw maps. Resize
raw maps to the original image dimensions before converting predictions.

Extended existing derivation script with --dense: 16 recurrent
64-token blocks, replace full attention mask decision-count constant
128 with 432 in all eight chunks, final normalized hidden slice
-128 with -432 in last chunk. Original graph and external weight
SHA-256 checked, initializer bytes unchanged, new hashes recorded in
derivation.json, ONNX checker passed. Default 512-token derivation
serialized graph hashes still exactly match all eight earlier outputs.
Evaluated actual exported mask predicates using ONNX ReferenceEvaluator:
at L916 all eight equal causal prefix plus bidirectional final
432-query block. No changes to existing model assets or installed runtime.

Actual native ORT CUDA ABI test uses real vision features from pinned
room_1.png (Git blob 67c68e7e38ecc78ce1b26139b4ac906a831cfc4e)
and prior cabin PNG. Torch official bilinear resize/round and existing
patchify produce [1728,1536] FP32 patches; grid [1,36,48] produces
432x2560 vision features with the existing Q4 encoder. Real pinned
tokenizer/source chat template yields 52/28/26 text IDs for segmentation,
depth and normals respectively, total sequence 916/892/890. Spatial
query rotary positions share the next temporal index after text and
reuse each visual cell's row/column coordinates. Standalone
jeveration-dense-backbone-probe.cpp uses the actual vision embeddings
as **surrogate queries**, NOT the learned projection or learned query
weights; it must not be treated as a real dense prediction implementation.

| Native ABI fixture | Sequence | All ten graph loads/runs |
| --- | ---: | ---: |
| Indoor room + segmentation instruction | 916 | 7793.99 ms |
| Exact repeat | 916 | 8177.03 ms |
| Cabin + depth instruction | 892 | 7906.15 ms |
| Room + synthetic text padding to capacity | 1024 | 7912.96 ms |

All four runs finite, final 432x2560 FP32 vectors; actual CUDA node
events in each of ten graphs per run. Repeat raw buffers byte-identical;
different image AND instruction max absolute query delta 18.4162
(not an isolated sensitivity test). Position contract passed. No
official numerical reference for the quantized backbone at this length.
The fixed 1024-token capacity is tested; no claim beyond it.

Standalone numpy dense-readout script implements tent-weighted window
assembly, argmax labels, exp(clamp(log-depth,-5,5)), and normalized
surface vectors. Three focused tests pass including actual Torch F.fold
comparison for all 1/3/13 channel shapes, prediction transforms and
invalid input rejection. These are mathematical fixtures, not
learned-head predictions. Two additional derivation contract tests pass.
Raw-map resize is still caller responsibility. No production exposure.

Official checkpoint linlinlinlinsdada/Jeveration revision
48c66dceebe76fbfa588072547d5360f8029ee29, jeveration.pt,
4,007,527,327 bytes SHA-256
93ed4b40ac245922bb59159e8643f5444f8b028473e671227ded848eba27b694.
Transfer intentionally terminated after ~3m due to slow throughput;
766,836,736-byte unverified partial retained on secondary drive.
No process left downloading. Resume with the pinned URL and curl
-C - only if the server honors ranges; verify total size and full
publisher SHA-256 before renaming/loading. Do not load partial checkpoint.
Next load verified checkpoint with torch.load(weights_only=True,
mmap=True), extract exact ema dense_queries, dense_q_vis and dense_heads
keys, export FP32 graphs, compare Torch and native CUDA readouts, then
qualify actual room predictions. The original image-generation weights
and production package/runtime are unchanged. Full pnpm verify not rerun
for standalone qualification scripts (previous pass green).

Local artifacts:
 /media/myrqyry/Windows/meristem-cache/jeveration/dense-probe.4TDbtF
Includes derived backbone, partial checkpoint, verified input image,
real patches and token IDs, ABI output buffers and CUDA profiles.
Reproduce graph derivation:
    python3 scripts/jeveration-extend-backbone.py "$MODEL" "$NEW_DENSE_BACKBONE" --dense
    python3 scripts/test-jeveration-dense-backbone.py
    "$TORCH_PYTHON" scripts/test-jeveration-dense-readout.py
Compile dense-backbone-probe.cpp with same native ORT headers/library
and rpath as prior native smoke; run with arguments
MODEL DENSE_BACKBONE VISION_ROOT PATCHES IDS NEW_OUTPUT_DIR.


## Actual official dense queries and task heads — 2026-12-11

Acquisition completed: jeveration.pt 4,007,527,327 bytes, full published
SHA-256 verified before rename/load; existing 766,836,736-byte partial
resumed. A slower isolated Xet attempt was stopped; resumed original
contiguous transfer completed with checksum gate. No acquisition jobs
remain. All original image generation assets unchanged.

Exporter scripts/jeveration-export-dense-heads.py rejects incorrect
size/digest before weights_only=True, mmap=True torch.load. Strict
EMA dense key set and shapes checked, finite learned parameters,
strict module loading. FP32 learned spatial query projection plus
query embeddings, and three Linear-SiLU-Linear task heads exported
with fixed 432-query shape, opset 17, ONNX checker. No random weights
used in the actual runs. Existing ComfyUI Torch environment reused.
Official BF16 autocast and full unquantized backbone parity are not
claimed; these are FP32 head comparisons using actual quantized
backbone/vision features.

Official-heads manifest pins four artifacts (79,963,331 bytes):
queries.onnx [1,432,2560], seg.onnx [1,432,3328],
depth.onnx [1,432,256], normal.onnx [1,432,768].
Component CUDA vs CPU Torch max absolute errors respectively
1.13249e-6, 5.24521e-6, 6.55651e-7, 9.53674e-7.
Separate synthetic-only tests verify exact formulas, strict malformed
parameter rejection, actual ONNX component execution and end-to-end
12-graph ABI. Synthetic manifest rejected by default verifier.
Incomplete real checkpoint rejected before any export.

New learned-probe executable requires explicit query and head graphs;
no surrogate-vision-query substitution. Actual indoor room source
288x384, pinned official image and three task prompts, real 576x768
patches and 432 spatial queries, actual 12 graph sessions per task.
Rechecked derived backbone, vision and embedding SHA-256 before runs.
Verifier independently loads official checkpoint and compares actual
vision-to-query and hidden-to-window operations against Torch FP32,
then overlap-add with official F.fold and resize with bilinear
align_corners=False. Raw maps resized before prediction transforms.
Saved numerical prediction.npy and official-color diagnostic PNGs.

| Task | Sequence | Native load/run ms | Head max abs error |
| --- | ---: | ---: | ---: |
| seg | 916 | 8691.92 | 7.62939453125e-5 |
| depth | 892 | 8327.44 | 8.940696716308594e-7 |
| normal | 890 | 8657.85 | 3.814697265625e-6 |

All 12 graphs per task show CUDA node events. Actual query max
error 9.536743e-7. Segmentation six labels: floor 10700, furniture
3993, objects 15430, picture 4411, sofa 44292, wall 31766 pixels.
Depth range 1.11853–5.07120 m, median 2.33245 m (model estimates,
not measured truth). Surface normal max unit-length error
1.788139e-7. Three outputs visually inspected against the actual room:
coherent broad sofa/wall/floor geometry, relatively coarse detail.
Repeat learned segmentation vision, queries, hidden and windows
byte-identical. No quantitative ground-truth dataset evaluation.

Three new head tests plus two derivation and four readout tests
passed; full pnpm verify passed (38.60s; existing Vite warnings).
Native acceptance was standalone only, not exposed in Sight or
browser. No production behavior changed, no push.

Reproduce from existing verified cache:
    "$TORCH_PYTHON" scripts/jeveration-export-dense-heads.py "$CHECKPOINT" "$NEW_HEADS"
    python3 scripts/jeveration-verify-dense-components.py "$NEW_HEADS"
    "$PROBE" --components "$NEW_HEADS" "$NEW_COMPONENT_RESULTS"
    python3 scripts/jeveration-verify-dense-components.py "$NEW_HEADS" "$NEW_COMPONENT_RESULTS"
    "$PROBE" "$MODEL" "$DENSE_BACKBONE" "$VISION_ROOT" "$NEW_HEADS" "$PATCHES" "$IDS" "$TASK" "$NEW_RESULT"
    "$TORCH_PYTHON" scripts/jeveration-verify-dense-prediction.py "$CHECKPOINT" "$NEW_HEADS" "$IMAGE" "$TASK" "$NEW_RESULT"

Compile scripts/jeveration-dense-learned-probe.cpp with same native ORT
headers, library and rpath as prior smoke. All artifacts/receipts
under dense-probe.4TDbtF on Windows drive. Reuse exact local weights.
Next: bounded-memory native dense API and Sight integration, then
browser qualification. Compare depth vs existing Depth Anything 3
on intended workloads before recommending replacement.

## Browser learned dense API and playground — 2026-12-11

The learned 1024-token/432-query dense backbone and the four FP32
query/head graphs from 58e4af7 run in the existing JeverationSession.
The separate dense manifest pins 20 artifacts (16 backbone and four
query/head files); reuse the pinned two vision files and original
embedding/tokenizer. No checkpoint load, weight download or remote
inference. The reusable API takes a typed task, interleaved RGB8
and integer width/height (1–2048 per side) and returns a Float32Array
at the original dimensions: NYU13 labels in [0,12], estimated metric
depth, or interleaved XYZ unit normals. Official fixed instructions,
bilinear half-pixel resize with nearest-even rounding to 768x576,
merge-cell patches, real visual features and learned query projection,
432-query rotary positions, then the eight extended backbone chunks
and selected task head. Twelve sequential graph sessions. Shared
graph executor and exclusive lifecycle with existing generation;
read-ahead disabled for dense. No implicit CPU-only or cloud retry.
Cancellation checks graph boundaries and suppresses stale publication;
does not interrupt an individual GPU operation or CPU resize loop.

Raw head windows are assembled with tent-weighted overlap-add to
144x192 and interpolated before task conversion. Native-size output
does not imply native-size model detail. Browser segmentation is
fixed NYU13, not general-purpose open-vocabulary/person segmentation.
Depth estimates are not calibrated ground truth.

Actual hardware Chromium standalone acceptance (RTX 2070 SUPER,
NVIDIA Turing, ORT Web 1.31.1, pinned 384x288 room RGB fixture),
all twelve graph sessions released for each task:

| Task | Elapsed incl. asset hash / load / run | Mean absolute error vs native | Max absolute error |
| --- | ---: | ---: | ---: |
| Segmentation | 42.4006 s | 0 (all 110592 labels exact) | 0 |
| Depth | 35.6538 s | 2.03786e-6 m | 2.43187e-5 m |
| Normal | 35.1829 s | 2.08387e-6/component | 6.87838e-5 |

All finite, original dimensions, valid labels, positive depth, unit
normal vectors. Native comparison is agreement of implementations on
one fixture, not model accuracy. No external requests or uncaught
browser errors. Existing ONNX graph cleanup and provider-placement
warnings remain; WebGPU requested, not exclusive GPU operator proof.
Three new math tests, 18 Jeveration package tests passed. Standalone
script pins exact model sizes and hashes and compares outputs to
previous numerical reference files. Output receipts are retained on
secondary storage:
    /media/myrqyry/Windows/meristem-cache/jeveration/dense-webgpu.ccLAxF
Reproduce with:
    node scripts/jeveration-dense-browser-smoke.mjs "$CACHE" "$NEW_OUTPUT_DIR"

Playground worker accepts an explicit dense job through the same
workspace admission/retirement protocol and transfers numeric buffers,
without a second inference runtime. Folder picks for original model,
dense backbone, heads and shared vision are explicit; no automatic
model acquisition, persistent folder handles or symlink traversal
assumptions. Use the physical local folders:
    $CACHE/687b4fe9993ade3525b54056708406152333bd27
    $CACHE/dense-probe.4TDbtF/backbone
    $CACHE/dense-probe.4TDbtF/official-heads
    $CACHE/vision-probe.A6qY1H
Worker accepts opaque PNG/JPEG <=16 MiB, sides <=2048, no prompt or
seed. Source decode occurs inside the admitted worker. The preview
uses the same NYU13 palette, per-image near-white depth normalization,
normal XYZ colors, and nearest aspect fit into 512x512 as Sight.
Original-size float maps can be saved as NumPy v1.0 little-endian
Float32, C order, with shape (height,width) or (height,width,3).
No pickle. Separate PNG saves display preview, not numeric depth.
Display and export conversion on page are bounded by the input
dimension limits; max-size performance not measured. Two new directory
and worker tests, two display/export tests passed. Full pnpm verify
passed (37.75s), including package compatibility and production build.
Existing Vite size/dynamic import warnings remain.

Production Chromium acceptance passed (244.06 s total, exit 0),
with real folder/source selections and 12 actual worker instances:
eight successful modes, three cancellation retirements, one invalid
image error. All five existing generation PNGs byte-identical to
previous production browser outputs; original T2I download exact.
All three actual dense worker numerical downloads byte-identical to
standalone browser maps; real Python numpy.load(allow_pickle=False)
confirmed Float32 dtype and exact shapes/values, including XYZ
(288,384,3). Aspect-fit 512x512 opaque PNG outputs independently
checked for black bars and nondegenerate content. Segmentation
cancellation retains preceding colorization image and publishes no
map; invalid PNG after normal prediction retains last successful
preview and numeric download. No external requests or uncaught
page errors, all 12 workers retired, browser closed. Standalone
source and all three map previews visually inspected. No max-size
performance, other hardware, full official-model or ground-truth
accuracy qualification. Existing dev service HTTP 200; no login
configuration change, install or push.

Full production reproduction, after pnpm verify, using a new
edit-output directory containing the previously qualified anime.png
and a dense-output directory containing standalone results/:
    JEVERATION_EDIT_CACHE="$CACHE" JEVERATION_EDIT_OUTPUT="$EDIT_OUT" \
      JEVERATION_DENSE_CACHE="$CACHE" JEVERATION_DENSE_OUTPUT="$DENSE_OUT" \
      node scripts/jeveration-playground-browser-smoke.mjs "$MODEL" "$CACHE/first-image-42.png"

Receipts: dense-webgpu.ccLAxF/{smoke.log,verify.log,playground.log,
results/*.json,ui-*.npy,ui-*.png}. No weights bundled.

## Complete model bundle — 2026-12-11

One folder shared by Sight and lil-local: 35 original base files,
19 conditional and 20 dense files, with shared vision. The local
builder verifies every pinned byte size and checksum and creates
ordinary hard links without copying or downloading weights. Real
complete-v1 on the Windows drive contains all 74 verified asset
links (15,236,797,112 logical bytes) and an informational receipt.
Every asset is a regular file with at least two links. Do not
modify in place; aliases share inodes. Cross-filesystem and
unsupported hard-link operations fail rather than copying.

The playground opt-in complete folder picker selects all assets
in one operation and hides manual per-mode picks. Legacy selection
still supported. No persistence of file permissions or handles.
First real test exposed a stale source-file state when switching
from edit to analysis; fixed by clearing the source when crossing
text/edit/analysis groups. Switching among modes in the same
group retains the chosen photo. Changing bundle/manual layout
clears asset picks. No inference or integrity policy changed.

Builder tests 2/2, local directory/worker tests 8/8; final full
pnpm verify passed (40.27s). Actual production browser representative
bundle smoke passed (118.54s including build wait): incomplete
bundle rejected, manual base selection and switching back verified,
all eight mode controls usable with appropriate source file and
one model selection. T2I and style PNGs byte-identical to earlier
reference, normal NumPy map identical to standalone, actual NumPy
load verified; all three cancellation cases and invalid image
retention passed, seven workers, no external requests/uncaught page
errors. Other generation/analysis modes were not rerun in browser
in this bundle pass; earlier 599d816 matrix qualified all eight.
Native isolated libobs full bundle matrix all eight passed, Sight
331b7cd. Receipts bundle-accept.DDEMWI/{verify-final.log,obs.log,
final/playground.log,final/ui-normal.npy}. No new weights or push.
