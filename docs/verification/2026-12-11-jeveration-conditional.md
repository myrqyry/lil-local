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
