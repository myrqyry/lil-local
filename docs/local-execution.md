# Local execution, evidence and storage

Lil Local is local-first: catalog browsing does not initiate model downloads
or GPU probing for session evidence. Explicit load and inference actions
establish the session. Backend selection, execution thread, and durable
qualification are separate facts.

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

Generic LiteRT, Gemma 4, Pix2Pix and D1 share a page-local exclusive
residency lease. A covered load waits for the previous covered session to
retire. Cancelling a queued load removes the waiter. A rejected retirement
blocks subsequent covered loads until reload. Generic retirement drains
active adapter operations and detached native compilation. Gemma awaits
worker retirement (acknowledged or forced termination). Neither worker
termination nor disposal guarantees physical GPU memory reclamation; some
legacy native cleanup errors are suppressed by the underlying runtime.
The gate is not a cross-tab scheduler, universal pipeline policy or VRAM
budget.

## Storage

Open **Storage · inspect** to list the three existing namespaces. No migration
is necessary.

| Store | Namespace | Listing and removal |
| --- | --- | --- |
| Model library | Cache Storage: `lil-tart-model-library-v1` | Current-source and previous-source models; source-scoped removal, or explicitly library-only bulk clear. Ambiguous legacy entries remain protected from scoped removal. |
| OPFS | `litert-playground` | File metadata, exact nonrecursive filename removal |
| Transformers cache | Cache Storage: `transformers-cache` | Repository/revision/file listings, exact model URL removal; unrecognized URLs read-only |

Cache sizes come from recorded headers, OPFS sizes from file metadata.
Missing sizes are unknown rather than zero. Origin usage/quota estimates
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
a silent retry. This is not a universal Gemma/OPFS streaming implementation.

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

## Verification and further reading

- [Priority qualification matrix](verification/2026-12-10-priority-enhancements.md)
- [Managed runtime API](../packages/runtime-litert/README.md)
- [Browser-cache API](../packages/browser-cache/README.md)
- [Inference-core lifecycle and integrity](../packages/inference-core/README.md)
- [LiteRT-LM source options](../packages/text-gen/README.md)
- [Nemotron client](../packages/nemotron-asr/README.md)
