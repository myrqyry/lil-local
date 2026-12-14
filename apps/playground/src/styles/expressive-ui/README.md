# Shared expressive UI styles

Vendored from the local `neumorphic-ui` web contract at `d089764` (MIT;
see LICENSE). Tokens, workspace CSS and the independent context-ink module are consumed; the existing
Lil Local Tailwind palette and layout stay authoritative. Do not add
foundation/primitives globally just to match the reference app.

Refresh deliberately using the canonical `scripts/sync-web-style.mjs --starter --context-ink`
into a temporary directory, then copy only `tokens.css`, `workspace.css`, `context-ink.mjs` and `context-ink.d.mts`
here. Keep Lil Local's palette adapter and app-specific composition in
`src/index.css`, outside the vendored files. Review the diff and verify
`pnpm verify` plus the production-browser smoke (`LIL_LOCAL_STYLE_URL` points
at a locally served build, `node scripts/workspace-style-browser-smoke.mjs`).

The quiet profile applies model-family identity locally to catalog rows and
the selected tool, not semantic execution or storage state. Favorites are
revealed by desktop hover/focus and remain visible when starred or on touch;
primary model actions remain visible. Gemma is the first actual composer
consumer. Other tools retain their existing input/layout contracts.

## Density and contrast

The header provides compact/normal/comfortable density and independent
100/110/120% workspace text size. Settings are local, survive reload, and
never shrink touch controls below 44px. The sticky offset follows the actual
header height via ResizeObserver. ModelRunner computes the shared ink roles
for the base and four family contexts once on mount, using rendered CSS
colors. Lil Local's palette is fixed today; a future theme switch must
explicitly recompute these values. This is a scoped workspace/catalog
contract, not global font scaling or full-panel accessibility certification.
The app retains its original palette if the fitter cannot resolve a role;
that fallback is visibly distinguishable in the DOM and logs a warning.
