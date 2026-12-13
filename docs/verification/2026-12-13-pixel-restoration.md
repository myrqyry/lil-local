# Local pixel-grid restoration — 2026-12-13

Jeveration playground has an optional Pixel art restoration panel for existing still PNG/JPEG files or the last generated RGB result. Automatic grid detection or explicit width/height, separate preview and native PNG download. A cancellable dedicated worker runs the deterministic JS core locally. No model assets or cloud inference needed for uploaded images; original result and numeric scene maps are never modified. APNG first-frame behavior is disclosed; GIF/WebP sequence support is not wired into this panel.

Pinned MIT upstream: https://github.com/Bocchi-The-Glock/Real-PixelArt/tree/d614aee6dfe868db23f701ad0b02d6f20b7c1188 . Unmodified transitive core files, LICENSE and local type declaration live in apps/playground/src/substrates/vendor-realpixelart. No new package dependency or package publication.

## Verified

- Red test: missing local restoration adapter. Green: three focused tests for exact known RGBA grid, input preservation, invalid shape/target rejection and RGB conversion.
- Native upstream Python with isolated NumPy 1.26.4 / Pillow 12.1.0: 398 tests passed. Initial system environment produced five FFT/MPO failures. Local installed CLI help required escaping a literal percent; algorithm code and upstream checkout unchanged.
- Native upstream JS suite after generating Python references: 187 passed, no skips.
- Actual 6 Doors Nib 48×48 sprite restored exactly from native and 6× nearest input; lightly blurred enlargement also exact at fixed dimensions. Hidden RGB under fully transparent pixels not treated as visible difference.
- Real Chromium, actual Jeveration playground, no model directory: upload enlarged Nib, choose fixed 48×48, restore in real worker, compare every canvas RGBA byte against the native sprite, save PNG. Zero external requests or page errors. Smoke: node scripts/pixel-restore-browser-smoke.mjs INPUT.png REFERENCE.png.
- Full pnpm verify passed, including production build. Existing large-chunk warnings remain.

No new Jeveration GPU model generation was run for this change. Generated RGB conversion is unit-tested, but actual generation-to-restoration interaction remains unqualified. No arbitrary-image quality guarantee or animation UI support. Do not classify fixed target resolution as recovered original lattice.
