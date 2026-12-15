# @lil-local/browser-cache

Browser asset storage with stable legacy keys. This package ships TypeScript
source; use the same Lil Local Git revision as the other shared packages.
See [revision policy](../../docs/package-revision-policy.md).

The root entrypoint provides `createOpfsAssetStore`,
`createBrowserCacheAssetResolver` and metadata-only inventory. Existing
resolver keys encode model ID, asset ID, path and revision as a filename in
`litert-playground`. Optional `BrowserCacheStore.listEntries()` returns
`{key, fileName, bytes}` entries for implementations that support listing.

```ts
import { listOpfsEntries, removeOpfsEntry } from '@lil-local/browser-cache'
import { listHuggingFaceEntries, removeHuggingFaceEntry } from '@lil-local/browser-cache/verified'

const files = await listOpfsEntries()
const models = await listHuggingFaceEntries()
// After explicit user confirmation, use the exact returned identity:
// await removeOpfsEntry(files[0].fileName)
// await removeHuggingFaceEntry(models[0].url)
```

Inventory does not create absent directories/caches or read full weight
bodies. OPFS uses File.size, retains malformed legacy names, and does not
recurse into directories. Transformers listing uses content-length headers
(`bytes: null` when unavailable) and exposes recognized model repository,
revision and path. Exact deletion rejects unrecognized Hugging Face model
URLs and never clears another namespace. Handle storage failures explicitly.
These APIs do not coordinate cross-tab writers or guarantee disk reclamation.

The narrow `/verified` entrypoint also provides `createSha256Hasher()` for
the incremental manifest verifier, `createHuggingFaceCache()` for pinned
Transformers cache installation/status and repository-scoped maintenance,
and `createVerifiedPackInstaller()` for small complete runtime packs with
caller-owned cache names and completion markers. A verification marker is
not proof that stored bytes were rehashed on every read. The ordinary OPFS
asset resolver still buffers whole assets. The playground's model-library
Cache Storage path is separate from these package APIs: it streams catalog
acquisition, stages verified LFM checkpoints and supplies cached files to
compatible Gemma and Jeveration loaders. See the
[application storage contract](../../docs/local-execution.md#catalog-acquisition)
for the exact scope; this package does not export the catalog downloader.

Run `pnpm --filter @lil-local/browser-cache test` and
`pnpm --filter @lil-local/browser-cache typecheck`. See the
[actual browser inventory/stream qualification](../../docs/verification/2026-12-10-priority-enhancements.md).
