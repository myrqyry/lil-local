# Local execution, evidence and storage

Lil Local is local-first: catalog browsing does not initiate model downloads
or GPU probing for session evidence. Explicit acquisition stores files
independently of loading; explicit load and inference actions establish the
session. Backend selection, execution thread, and durable qualification
are separate facts.

## Execution routing

| Path | Execution |
| --- | --- |
| Production generic audio/text adapter, explicit WASM, compatible required graph backends, Worker available | Classic worker |
| Other generic adapters, auto/WebGPU/WebNN, conflicting required backend, development mode or no Worker | Direct managed LiteRT runtime |
| Dedicated pipelines | Their own engine-specific lifecycle |

The worker and direct paths share `workers/litertEngine.ts` and
`@lil-local/runtime-litert`. The worker owns graph compilation, adapter
preprocessing, inference, tensor cleanup and readback. Typed array inputs
are copied before transfer so UI buffers remain reusable. Audio file decoding
and resampling still happen in the UI. A worker error is surfaced, not
silently retried on another thread or remote service. Classic workers use
the pinned LiteRT.js 2.6.0 runtime asset directory and explicit WASM file
location; module-worker compatibility is not implied.

Generic LiteRT, Gemma 4, Pix2Pix, D1 and Jeveration share a page-local exclusive
residency lease. A covered load waits for the previous covered session to
retire. Cancelling a queued load removes the waiter. A rejected retirement
blocks subsequent covered loads until reload. Generic retirement drains
active adapter operations and detached native compilation. Gemma awaits
worker retirement (acknowledged or forced termination). Jeveration holds
the lease until worker retirement and reports unacknowledged cleanup as a
failure. Neither worker termination nor disposal guarantees physical GPU memory reclamation; some
legacy native cleanup errors are suppressed by the underlying runtime.
The gate is not a cross-tab scheduler, universal pipeline policy or VRAM
budget.

## Catalog acquisition

Select a catalog row to inspect its workspace. Where an acquisition plan
exists, **Download** streams required files into browser Cache Storage
without invoking a model engine. **Resume** skips completed matching files;
it does not resume a byte range within an interrupted file. The active row
and catalog status offer cancellation and report file counts and bytes;
a total byte count is available when all asset lengths are known. A failed
or cancelled acquisition retains completed files. Only one managed catalog
download runs at a time in the page. Catalog selection, generic loading
and storage-removal controls are guarded while that action runs. Dedicated
workspace controls retain their own lifecycles; no cross-tab lock is implied.

| Catalog entries | Required files and source |
| --- | --- |
| Enabled ordinary LiteRT adapters | Main graph and distinct auxiliary graph paths, resolved against the configured model server base (absolute URLs retain their origin). |
| LFM variants | LFM2.5 1.2B Instruct and Thinking, ColBERT 350M, Encoder 230M, Encoder 350M Spellchecker and Policy Linter: required assets from their manifests at `https://huggingface.co/`. |
| Gemma variants | Full E2B, E4B GPU, E2B Web and E4B Web: required assets from their manifests at `https://huggingface.co/`. Full E4B experimental has no managed catalog plan. |
| Jeveration | 35 base assets at the exact pinned publisher revision, preserving logical paths. Conditional and dense components use local imports. |
| Other dedicated pipelines / unavailable entries | No managed catalog acquisition plan; use the pipeline-specific load/import instructions where execution is available. |

The generic model server defaults to the document base URL. Change it with
**Storage · inspect → Runtime settings → Model server base URL → Apply server URL**.
The setting is session state, not a persisted appearance preference.

Known downloads above 500,000,000 bytes require confirmation. The action
checks known remaining bytes against the available origin quota estimate
when the browser provides it. Quota is not a physical free-space guarantee;
fetch and storage failures are surfaced. The downloader requires HTTP(S)
asset access, browser Cache Storage and permission to read the response
(e.g. publisher CORS). Requests omit credentials; no authenticated publisher
flow is provided by this action.

Cache identity combines model ID and resolved asset URL. The downloader
checks declared sizes and incremental SHA-256 when supplied; small pinned
Git blob SHA-1 files (at most 4 MiB) use the Git blob header and digest.
Unpinned graph downloads are stored as observed bytes, not publisher-verified
assets. An asset commits only after its complete stream succeeds; cached
reuse checks metadata/verification markers, not a full rehash on every
lookup. The **Downloaded** filter checks all required assets for managed
plans; other entries use the available model-library inventory. Acquisition
is not inference qualification. The source is
[`catalogDownload.ts`](../apps/playground/src/catalogDownload.ts) and
[`modelStorage.ts`](../apps/playground/src/modelStorage.ts).

Gemma prefers a user-selected local file, then a matching catalog-cached
`File`, then the pinned remote source when explicitly loaded. Imported
files are checked for filename and size by the panel, not cryptographically
verified by that UI. The cached path supplies the existing Blob-aware
worker; successful fixture persistence does not establish full-sized model
inference. Jeveration reads a complete cached base when no base directory
is selected and complete-bundle mode is off; the session validates asset
bytes during use. See [local asset requirements](../packages/jeveration/README.md#playground-acquisition).

## Storage

Open **Storage · inspect** to list the three existing namespaces. No migration
is necessary.

| Store | Namespace | Listing and removal |
| --- | --- | --- |
| Model library | Cache Storage: `lil-tart-model-library-v1` | Current-source and previous-source models; source-scoped removal, or explicitly library-only bulk clear. Ambiguous legacy entries remain protected from scoped removal. |
| OPFS | `litert-playground` | File metadata, exact nonrecursive filename removal |
| Transformers cache | Cache Storage: `transformers-cache` | Repository/revision/file listings, exact model URL removal; unrecognized URLs read-only |

Cache sizes come from recorded headers, OPFS sizes from file metadata.
Missing sizes are unknown rather than zero. Repo-relative fixed publisher-source downloads
can appear under Previous-source downloads when the selected generic model
server base differs; that grouping does not indicate that a checkpoint is
obsolete or unusable by its dedicated workspace. Origin usage/quota estimates
include other browser data and overhead; the listed total does not represent
resident RAM, VRAM or all storage. Inventory scans are on demand. OPFS and
Transformers removal requires leaving dedicated workspaces first. Confirm
removal explicitly; deleting stored weights may require another download or
local import. No automatic eviction or cross-tab transaction guarantee.

LFM2.5 Instruct and Thinking text cards default to **Save verified download**.
The manifest's exact path, byte length and SHA-256 are checked while the
stream is written into the existing model-library cache. Native loading
starts after successful commit. A failed download cannot publish incomplete
verified bytes. Cached reuse trusts the stored digest marker and size metadata,
not a fresh rehash. Unchecking the option explicitly selects the uncached
pinned-URL stream, without a SHA-256 verdict; storage failure does not trigger
a silent retry. This is the LFM streaming-loader path, distinct from
Gemma's cached File loader and the ordinary OPFS resolver.

## Session proof

Generic LiteRT retains its original v1 JSON export and also exposes unified
schema-v2 receipts, as do Pix2Pix and D1. The v2 format records substrate,
model/revision where known, requested and resolved backend where observed,
available timings, warnings, durable qualification, captured time, environment
and asset provenance. Generic proof additionally records graph telemetry and
worker/direct execution context.

The environment is a lazy page-level browser observation, not proof of worker
GPU placement. Generic graph hashes describe actual loaded bytes; they are
observed digests, not publisher verification. Pix2Pix records the verified
selected weight pin; D1 records its revision without inventing a digest.
Bounded telemetry can truncate a run; receipts flag uncertainty and omit
aggregate inference timing when incomplete. These downloads are local and
do not promote durable qualification automatically.

## Catalog and workspace browser checks

From the repository root, build and serve the production playground in one
terminal:

```bash
pnpm --filter playground build
pnpm --filter playground preview --host 127.0.0.1 --port 5195 --strictPort
```

In another terminal, run the checks against that origin:

```bash
LIL_LOCAL_STYLE_URL=http://127.0.0.1:5195/ node scripts/catalog-download-browser-smoke.mjs
LIL_LOCAL_STYLE_URL=http://127.0.0.1:5195/ node scripts/workspace-style-browser-smoke.mjs
```

| Environment variable | Default / scope |
| --- | --- |
| `LIL_LOCAL_STYLE_URL` | Catalog download smoke: `http://127.0.0.1:5195/`; workspace style smoke: `http://127.0.0.1:5194/`. Override to match the served app. |
| `CHROMIUM_PATH` | `/usr/bin/chromium` for both scripts; executable path for Playwright Chromium. |
| `LIL_LOCAL_STYLE_SCREENSHOTS` | Unset; workspace style smoke optionally writes screenshots to this directory. |

The download smoke intercepts publisher requests with tiny fixture bytes,
checks real Cache Storage across reload, rejects invalid pinned Jeveration
bytes and preserves local directory import. It does not run model inference.
The style smoke checks catalog contrast, geometry, favorites, filtering,
composer focus, storage and touch interaction. Neither script requires
multi-gigabyte weights. Assertion or browser failures reject the script;
these standalone checks are not part of `pnpm verify`.

## Verification and further reading

- [Priority qualification matrix](verification/2026-12-10-priority-enhancements.md)
- [Managed runtime API](../packages/runtime-litert/README.md)
- [Browser-cache API](../packages/browser-cache/README.md)
- [Inference-core lifecycle and integrity](../packages/inference-core/README.md)
- [LiteRT-LM source options](../packages/text-gen/README.md)
- [Nemotron client](../packages/nemotron-asr/README.md)
