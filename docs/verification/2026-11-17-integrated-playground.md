# Integrated playground correction — 2026-11-17

User feedback on 60673c5 / 3423eb0: separate pages, hero headers, duplicated
information, missing download links, nested model menus and unchanged interior
padding made the redesign less useful. The correction is a single compact
catalog/tool surface, not another wrapper around separate applications.

- Keep discovery and selection on screen. Use the full catalog grid before
  selection; show the selected tool beside the same catalog (stacked on mobile).
  Storage and community discovery are inline, not navigation destinations.
- Flatten Gemma, LFM, Qwen TTS, Pix2Pix and MediaPipe vision model choices into
  concrete catalog entries. Each selects its existing shared engine and variant.
  The variant selector is absent when the catalog already determines it.
  Catalog variant IDs do not replace model cache identities.
- Preserve visible source/weight links. Direct model files where the actual
  asset is identified; publisher file listings for multi-file runtimes and
  preparation instructions for non-hosted Pix2Pix folded weights. Browser-only
  discovery never starts downloading weights.
- Keep capability tags, favorites, task filters, and cache safety. Search variant
  names/tasks rather than inheriting misleading parent descriptions. No generic
  hero or separate status cards; hide idle camera/output/experiment displays.
- Preserve the same vision component session across vision processor switches:
  chosen image and experiment ledger survive; obsolete inference stops and
  camera tracks are released. Other existing pipeline cleanup rules retained.

Evidence: full pnpm verify passed (854 Vitest passes across gate runs, 25 packed
contracts, typechecks/builds; existing chunk-size warnings). Production Chrome
UI smoke: 117 catalog entries, concrete variant filtering, source links,
favorites, scoped storage deletion, empty views, no external fetch on browsing,
mobile width, shared vision input. Real eight-model MediaPipe vision smoke
passed after routing changes with camera release. Real ControlNet smoke passed:
selfie mask and pinned Depth Anything V2 Q8 WASM inference, same image and
two-run comparison ledger, threshold changed stored 256x256 mask from 65536
white pixels to 4248 without another inference, and camera cleanup.
No shared inference package changes. Other large-model live paths were not
rerun. Source links are derived from existing manifests; not every external
file URL was fetched/checked for current availability. Individual specialized
tool implementations still retain their own controls; this isn't a rewrite
of every engine or a new universal model lifecycle.
