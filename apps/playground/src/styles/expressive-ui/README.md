# Shared expressive UI styles

Vendored from the local `neumorphic-ui` web contract at `7c13268` (MIT;
see LICENSE). Only tokens and workspace CSS are consumed; the existing
Lil Local Tailwind palette and layout stay authoritative. Do not add
foundation/primitives globally just to match the reference app.

Refresh deliberately using the canonical `scripts/sync-web-style.mjs --starter`
into a temporary directory, then copy only `tokens.css` and `workspace.css`
here. Keep Lil Local's palette adapter and app-specific composition in
`src/index.css`, outside the vendored files. Review the diff and verify
`pnpm verify` plus the production-browser smoke (`LIL_LOCAL_STYLE_URL` points
at a locally served build, `node scripts/workspace-style-browser-smoke.mjs`).

The quiet profile applies model-family identity locally to catalog rows and
the selected tool, not semantic execution or storage state. Favorites are
revealed by desktop hover/focus and remain visible when starred or on touch;
primary model actions remain visible. Gemma is the first actual composer
consumer. Other tools retain their existing input/layout contracts.
