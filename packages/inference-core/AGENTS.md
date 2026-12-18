# inference-core

Contracts, asset resolvers, receipts, and validation. No model-specific logic.

## Key constraints

- **Must stay independent**: no references to kokoro, qwen3-tts, @litertjs/core, or any model package.
- **Substrate-neutral boundary**: `src/substrate.ts` owns only explicit typed load/infer/dispose mechanics; engines and model-specific ABIs stay outside `inference-core`. Never fabricate resolved backends, inference receipts, model loads, or fallbacks.
- **WGSL tier routing stays pure**: `src/wgslTier.ts` maps already-probed adapter facts to a kernel tier and validates workgroup-storage budgets. It must not import WebGPU globals, compile shaders, or claim execution; it is routing only.
- **Cooperative inference cancellation**: `run(input, signal?)` forwards the signal to the loaded substrate; an active abort rejects the caller but must not release native resources before provider settlement.
- **Asset verification**: `verifyAssetIntegrity(asset, buffer)` checks declared byte length and SHA-256. `createManifestVerifyingAssetResolver()` may receive `maxSha256Bytes` for browser paths that cannot safely digest very large contiguous buffers. Without an injected hasher, known-length streamed assets above the ceiling remain streaming with byte-length verification; unknown-length streamed assets remain streaming/unhashed because there is no safe pre-buffer decision point. Buffered `resolve()` calls may still hash an unknown-length asset after its actual size is known to remain within the ceiling. Hosts may explicitly supply a fresh incremental SHA-256 factory (e.g. `createSha256Hasher` from `@lil-local/browser-cache/verified`) to verify regardless of the whole-buffer ceiling. A streamed digest verdict is final only at successful EOF; do not publish or reuse partial state after a stream error.
- GOTCHA: manifest integrity is **exact-path authoritative**. A semantic ID may be reused by dynamic assets (for example TTS voices), so an ID match must never make one path inherit another path's hash. If no manifest path matches, the caller-supplied asset facts are used; with no supplied facts that path is intentionally unverified.

## Verification

```bash
pnpm --filter @lil-local/inference-core typecheck
pnpm --filter @lil-local/inference-core test
```
