# @lil-local/jeveration

Opt-in local **image generation, image conditioning and scene analysis**.
Generation is fixed 512 × 512 RGB; dense maps preserve input dimensions.
Pinned community INT8 ONNX export plus qualified extended backbones,
quantized Qwen vision tower, source decoder and learned dense heads.
Browser WebGPU requested, sequential graph sessions; not real-time.

## Public API

```ts
import { JeverationSession, jeverationAssetManifest } from '@lil-local/jeveration'
import * as ort from 'onnxruntime-web/webgpu'

// Host owns runtime configuration and explicit model acquisition.
// Serve exact-version ORT assets on the same local origin.
ort.env.wasm.wasmPaths = '/ort/'
const session = new JeverationSession({
  ort,
  assets: async (path, signal) => {
    // Resolve ONLY from an already-acquired local asset store.
    return localAssets.read(path, signal)
  },
})
try {
  const result = await session.generate('A red cabin by an alpine lake', 42, {
    signal: abortController.signal,
    progress: ({ graph, phase }) => console.log(graph, phase),
  })
  // result.rgb is interleaved RGB uint8, 512x512; codes are 128 BigInt64 values.
} finally {
  await session.dispose()
}
```

The example's `localAssets` and `abortController` are caller-owned. The
manifest lists 35 files, 6,257,180,430 bytes total. No downloads happen on
construction. The reader must transfer ownership of returned bytes; do not
mutate them while the request is active. The package checks every read
against the exact pinned size and SHA-256 or Git blob hash, and refuses
unknown paths. Acquisition and cache policy belong to the host. The
caller must configure ORT's local WASM files and prevent unintended network
access in its environment. ORT can place individual shape/other operations
outside the preferred provider; the returned receipt reports **requested**
WebGPU, not verified per-node placement.

One generation per session. Cancellation is cooperative between stages:
an active native call may finish before cancellation is acknowledged.
No new stage or successful stale output is returned after abort is
observed. Disposal waits for active work to retire. A graph release error
poisons the session. Graphs are loaded, executed, read back and released
one at a time, not retained between generations. The Lil Local playground wraps this API in its own dedicated worker and
shared workspace admission. Resident-group optimization remains separate work.
No CPU-only retry, remote inference, arbitrary generation sizes,
negative prompt, CFG or diffusion steps.

The seed is an unsigned 32-bit integer. The upstream browser RNG aliases
0 and 1 and differs from PyTorch's RNG. Model and tokenizer revisions
are pinned; no cross-platform determinism or general quality claim.

## Playground acquisition

The playground catalog's **Download** action acquires the base manifest
from `JEVERATION_MODEL_ID` at `JEVERATION_MODEL_REVISION`, with the exact
logical file paths, lengths and SHA-256 or Git blob SHA-1 pins. The model
library commits complete files; **Resume** reuses matching committed files.
No inference starts during acquisition. The complete 35-file base is
6,257,180,430 bytes (approximately 6.26 GB); allow space for browser storage.

Open the workspace in its default split-folder mode. A complete base cache
can supply the worker without selecting the **Local model directory**.
An explicitly selected valid base directory takes precedence. The worker
reads cached base files by manifest path; the session still checks the
bytes on read. Local selections are session-local; downloaded files are
browser-origin storage. Complete-bundle mode requires the 74-file local
bundle rather than the cached base alone.

Conditional editing still requires the three local conditional directories;
scene analysis requires local dense backbone/heads and conditional vision.
The base cache can supply shared base files for those modes in split-folder
mode. The catalog does not download the conditional or dense components.
See [catalog acquisition](../../docs/local-execution.md#catalog-acquisition)
for cancellation, storage and integrity behavior. Full-size catalog download
and inference from that cache path are not covered by the small-fixture
browser smoke; the local-file inference evidence remains separate.

## Conditional generation

Pass an opaque, decoded interleaved RGB8 source and explicit mode to
the same session API. The caller must make the additional 19 assets in
`jeverationConditionalAssetManifest` available under their distinct
`conditional/backbone/`, `conditional/vision/` and
`conditional/decoder/` logical paths, as well as the original manifest.
No automatic downloads or native/remote fallback. The asset reader
verifies the exact pinned sizes and SHA-256 values.

```ts
const result = await session.generate('A watercolor painting, same composition', 42, {
  edit: { mode: 'style', rgb: sourceRgb512 },
  signal: abortController.signal,
})
```

Modes: `style` (style instruction), `hed` (prepared white-on-black
soft-edge map and caption), `depth` (prepared depth map, bright near,
and caption), `colorize` (photo; automatically converted to grayscale,
fixed official instruction; pass an empty prompt). There is no
automatic conditioning-map estimation or image resizing. The 512-token
extended backbone admits 114 instruction tokens including the task
prefix, plus the template, 256 visual features and 128 decision tokens.
Oversized instructions reject instead of silently truncating.
The 14 conditional graphs use one session at a time; optional T2I
read-ahead is disabled for edits. The source decoder has inline weights
and does not need a separate external-data file.

The playground takes three separate conditional folder selections and
a 512 × 512 opaque PNG/JPEG (up to 16 MiB); browser image decoding
happens inside the admitted worker. Results are retained on cancel/error.
Conditional folders are explicit local assets, not automatically
acquired from an external service. See the
[conditional verification record](../../docs/verification/2026-12-11-jeveration-conditional.md)
for artifact derivation, provenance and tested scope.

## Complete local model bundle

Optional one-directory layout shared by Sight and the playground:
original 35 base assets at the root, 19 assets under
`conditional/{backbone,vision,decoder}`, and 20 assets under
`dense/{backbone,heads}`. Dense prediction reuses
`conditional/vision`. The folder contains 74 pinned model files
(15,236,797,112 logical bytes) and an informational bundle receipt.
Existing split-folder selection remains supported.

To assemble already acquired, qualified local assets on the same
filesystem without copying weights:

    python3 scripts/jeveration-bundle.py "$BASE" "$CONDITIONAL" "$DENSE" "$NEW_BUNDLE"

Run from the repository root. The conditional and dense roots use the
existing native layout (backbone/vision/decoder or backbone/vision/heads).
The script verifies every source size/digest before creating the
exclusive output directory; no downloads or overwriting. Hard links
are ordinary files from the browser picker perspective, not directory
symlinks. Do not edit model files in place: the originals and bundle
share inodes. Unsupported filesystems/cross-device links fail explicitly.
The receipt is informational; both inference runtimes still check
their pinned model digests. No new persistence permissions are needed.
Select **Use complete model bundle** and choose the directory once.
Browser selections remain session-local, not silently restored on reload.

## Still-image scene analysis

The same session exposes a separate dense API (no prompt or seed):

```ts
const map = await session.predictDense({
  task: 'depth', rgb: sourceRgb, width, height,
}, { signal: abortController.signal })
```

Tasks: `seg` (NYU13 class IDs, see exported `NYU13_CLASSES`),
`depth` (estimated meters) and `normal` (interleaved XYZ).
`values` is Float32Array at input dimensions (1–2048 each side).
The caller supplies the 20 assets in `jeverationDenseAssetManifest`
plus shared vision and original tokenizer/embedding assets through
the same verified local reader. The exact extended backbone and
learned query/head weights were qualified in native CUDA and real
hardware Chromium. Twelve sequential graph sessions, no live
video or automatic depth/edge extraction. Numeric maps and PNG
previews can be downloaded in the playground. See the
[conditional/dense verification record](../../docs/verification/2026-12-11-jeveration-conditional.md)
for local asset folders, fixtures and limits.

## Attribution and evidence

Orchestration and sampling are adapted from the Apache-2.0
[Jeveration WebGPU Space](https://huggingface.co/spaces/linoyts/Jeveration-WebGPU/tree/58726ce39396d4ea1f3d516c62319e6c441cb7e3).
See the pinned model card and original component licenses before distributing
weights. No weights are bundled. See
[qualification](../../docs/verification/2026-12-10-jeveration-candidate.md)
for the exact scope and reproduction instructions.

### Optional host-side read-ahead

Set `prefetchBackbone: true` in the session constructor to overlap the
next backbone graph's verified local read with the current graph's
execution. The extra serialized graph is capped at 512 MiB; this is
not a total process RAM bound. The reader must support overlapping reads.
Only one GPU session runs at a time, and outstanding staged reads are
drained on cancellation/error before retirement. Default is off.
Single-run qualification on RTX 2070 SUPER: 26.10 s compared with a
27.13 s sequential observation, identical reference PNG. Not a robust
speed benchmark. Retaining even one backbone graph on this device failed
with Vulkan out-of-device-memory; GPU residency is deliberately not exposed.
