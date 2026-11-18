# Playground interface redesign — 2026-11-17

The product is a local inference lab rather than a marketplace. Design
decisions: library-first, purpose-based filters (pipeline is an implementation
filter, not a mutually exclusive purpose), compact berry/crust/sage palette,
persistent favorites, visible open/download/load/unload actions, focused
workbench instead of an always-open inspector, separate explicitly opened
community discovery, and a model-library storage page. Retain the mascot
favicon, existing model cards' IDs and verification distinctions. No downloads
on browsing. Return navigation does not load a model.

The twelve dedicated pipeline pages share the same header and workbench frame
as the generic runner; their individual inference workflows, model-specific
controls, and disposal behavior are retained. Generic model workbench exposes
only applicable backend settings; loaded runs display inputs and outputs
side by side on desktop and stacked on mobile. Runtime proof and evidence
remain visible on demand. Storage inventory is explicitly scoped to the
model-library cache, not every independent pipeline's cache. Removal requires
a separate confirmation; orphan deletion stays base-scoped. Model server
changes require Apply rather than committing accidentally on blur.

Verified: full pnpm verify passed (846 Vitest passes across gate runs,
25 packed-consumer contracts, package boundaries and builds). Production
Chrome navigation smoke via node scripts/playground-ui-smoke.mjs:
97 entries, task filters, empty search, persisted favorites, disabled Bonsai
inspection, Gemma workspace navigation/scroll reset, storage confirmation
and cancellation using isolated synthetic cache entries, live copy preserved
on orphan removal, 390px viewport no horizontal overflow, zero external
requests and page errors. Actual native MediaPipe language detector smoke
passed English/Spanish/Japanese after the redesign; unload and no unexpected
browser errors. Initial integration issues were a header status selector
collision and the old static orphan-row test expecting direct deletion;
corrected header and updated the boundary test to follow explicit
confirmation dispatch. No shared inference package or dependency changes.
Full real inference on every model and every specialized mobile workflow
was not rerun. Individual specialized panel controls were not rewritten.
