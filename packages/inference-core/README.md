# @lil-local/inference-core

Dependency-free model contracts, manifests, asset resolution, receipts and
substrate lifecycle. Engines, model ABIs and product policies remain outside
this package.

## Browser substrate lifecycle

A `BrowserSubstrateRunner` owns one explicitly loaded session.
`load(onProgress?, signal?)` forwards cooperative cancellation to the
substrate factory; `run(input, signal?)` forwards it to the loaded
implementation's `infer(input, signal?)`. A pre-aborted call never starts
provider work. Aborting active inference rejects the caller without
pretending native computation stopped. Disposal waits for actual provider
settlement before releasing the instance. Concurrent inference is rejected.
Late load results are disposed rather than becoming ready; failed cleanup is
not reported as successful retirement.

See the [full lifecycle contract](../../docs/web-substrates.md#public-typescript-lifecycle-reference)
and [source](src/substrate.ts).

## WGSL kernel-tier routing

`selectWgslKernelTier(options)` maps already-probed adapter facts to
`fast-sg32-f16`, `portable-wg-f16`, or `portable-wg-f32`.
`isSubgroupSizeSupported`, `wgslTierRequiredFeatures`,
`wgslTierElementBytes`, and `fitsWorkgroupStorage` expose the routing rules and
workgroup-storage budget checks. These helpers are pure: they import no WebGPU
globals, compile no shaders, and are not inference or execution evidence. See
[source](src/wgslTier.ts).

## Asset integrity

`createManifestVerifyingAssetResolver(manifest, inner, options?)` matches
declared asset facts by exact path. It checks size and SHA-256 when applicable.
`maxSha256Bytes` limits whole-buffer hashing; without an injected hasher a
large or unknown-length stream can remain SHA-unverified. An optional fresh
`createHasher: () => IncrementalHasher` enables incremental verification
regardless of that ceiling. The interface has synchronous `update(chunk)`
and `digestHex()` methods. Consumers may use the browser-cache factory:

```ts
import { createHttpAssetResolver, createManifestVerifyingAssetResolver } from '@lil-local/inference-core'
import { createSha256Hasher } from '@lil-local/browser-cache/verified'
import type { ModelManifest } from '@lil-local/inference-core'

export function verifiedAssets(manifest: ModelManifest, base: string) {
  return createManifestVerifyingAssetResolver(
    manifest, createHttpAssetResolver(base), { createHasher: createSha256Hasher },
  )
}
```

This example is consumer code; inference-core itself never imports browser-cache.
Read a verified stream through successful EOF before trusting or publishing
the artifact. Discard partial results if reading fails. Incremental hashing
does not establish a universal bounded-memory property for all resolvers or
native engine initialization.

Run `pnpm --filter @lil-local/inference-core test` and
`pnpm --filter @lil-local/inference-core typecheck`.
