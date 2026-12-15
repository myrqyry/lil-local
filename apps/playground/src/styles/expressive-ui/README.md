# Shared expressive UI styles

Vendored from the local `neumorphic-ui` web contract at `d089764` (MIT;
see LICENSE). Tokens, workspace CSS and the independent context-ink module are consumed; the existing
Lil Local Tailwind palette and layout stay authoritative. Do not add
foundation/primitives globally just to match the reference app.

The shared source repository owns `scripts/sync-web-style.mjs`. To refresh
from that checkout, use `--starter --context-ink` with a temporary target
folder, then copy only `tokens.css`, `workspace.css`, `context-ink.mjs` and
`context-ink.d.mts` here. Keep the palette adapter and app-specific
composition in [`src/index.css`](../../index.css), outside the vendored files.
Review the diff and run `pnpm verify` from the Lil Local repository root,
plus the [workspace browser checks](../../../../../docs/local-execution.md#catalog-and-workspace-browser-checks).

The quiet profile applies model-family identity locally to catalog rows and
the selected tool, not semantic execution or storage state. Favorites are
revealed by desktop hover/focus and remain visible when starred or on touch;
primary model actions remain visible. The Gemma prompt uses the
focus-responsive composer. Other model panels keep their own input/layout
contracts.

## Density and contrast

The header provides compact/normal/comfortable density and independent
100/110/120% workspace text size. Defaults are Normal and 100%; the
`lil-local-workspace-appearance-v1` localStorage key holds `density` and
`textSize` (strings `1`, `1.1` or `1.2`). Invalid values fall back to defaults.
Preferences survive reload when storage is available. Covered coarse-pointer
controls retain a 44px minimum height. The sticky offset follows the actual
header height via ResizeObserver. ModelRunner computes the shared ink roles
for the base and four family contexts once on mount, using rendered CSS
colors. The fixed palette is sampled once per mount; palette switching
would require explicit recalculation. The fitter targets 4.6:1 text and
3.1:1 glyph/focus on sampled opaque surfaces, with quantization headroom. This is a scoped workspace/catalog
contract, not global font scaling or full-panel accessibility certification.
The app retains its original palette if the fitter cannot resolve a role;
that fallback is identified by `data-eui-ink-status="fallback"` on the shell
and logs a warning. The ready status is not full-panel contrast certification.
