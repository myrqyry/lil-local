# Shared verified asset acquisition — 2026-11-26

## Implementation and ownership

- `@lil-local/browser-cache/verified`: incremental SHA-256 for Hugging Face model files, existing URL-keyed Cache Storage compatibility, status/verification, cancellation, exact repository/revision removal, publisher revision lookup; separate small runtime-pack installer with configurable cache and marker identity. The OPFS resolver is unchanged. The narrow subpath imports no inference engine. `@noble/hashes` 1.8.0 is its only new dependency; MIT notice retained. Shared original implementation follows Lil Local's existing Apache-2.0 package licensing; downstream Octobit remains GPL-3.0-only.
- `@lil-local/depth-estimation/asset-catalog`: seven Depth Anything repositories; `@lil-local/image-segmentation/asset-catalog`: SlimSAM-77. Exact revisions, byte counts, and hashes migrated from Octobit's already-qualified catalog, unchanged. Tests cross-check the V2 and SlimSAM runtime pins.
- Octobit uses the shared exports via sibling `link:` package dependencies. App-specific runtime pack manifest, service worker, model selection and renderer remain in Octobit. Its `transformers-cache`, `octobit-runtime-v1-*`, marker URLs and `x-octobit-sha256` metadata remain compatible. No weight copies, no state migration.

## Evidence

RED: missing verified module; GREEN: browser-cache 19 tests, depth-estimation 23, image-segmentation 20. Octobit's direct-export identity regression failed before switching away from duplicate source and passed afterward.

Full `pnpm verify` exit 0 in Lil Local: package typechecks/tests, 18 architecture boundary tests, external packed consumer imports/build, conversion checks, qualification and production builds. The boundary test was narrowed to permit the exact streaming hash dependency and explicitly prohibit inference-runtime or app-specific coupling. Frozen offline install passed; unrelated lockfile deduplication was excluded.

Octobit: 539 tests / 109 suites, TypeScript, changed-file lint, 9 worker builds and production build. Normal Vite dev browser loaded linked catalogs. Real Chromium model asset test passed V2 Q8 and SlimSAM inference with external network blocked and cached shared runtimes, older-revision cleanup, scoped model removal; runtime asset test passed SNES offline frame advance, MiDaS initialization, Sprite2Normal inference, local model import and scoped runtime removal. No personal browser data used.

## Boundaries

This is reusable acquisition infrastructure, not migration of Octobit's specialized inference pipelines to Lil Local. Existing GPU/backend behavior preserved; actual browser proof was WASM, not hardware-GPU qualification. The local package links intentionally support Loam development; standalone publication requires pinned distributable packages and full release/license review. No remote publication.
