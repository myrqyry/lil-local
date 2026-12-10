# playground

React + Vite + Tailwind model lab. Consumes `@lil-local/runtime-litert` for all LiteRT loading — never import `@litertjs/core` directly.

## Key constraints

- **Build output**: `apps/playground/dist`. Vercel config (`vercel.json`) sets `buildCommand: "pnpm --filter playground build"` and `outputDirectory: "apps/playground/dist"`.
- **Runtime contract**: `useModelRunner.ts` delegates to `workers/litertSession.ts`; `workers/litertEngine.ts` constructs `createLiteRtRuntime` from `@lil-local/runtime-litert`. Direct and classic-worker paths share this engine. Boundary tests enforce this.
- **Execution routing**: production explicit-WASM audio/text adapters are worker eligible unless required graph backends conflict. Do not silently retry direct execution on worker error. Development and no-Worker paths remain direct.
- **Residency**: preserve `workspaceAdmission` across covered sessions; release only after retirement. Do not hold the per-inference coordinator while draining work that needs it.
- **Storage/evidence**: preserve legacy keys, exact scoped removal, unknown sizes, and the distinction between session receipts and durable qualification. See [local execution](../../docs/local-execution.md).
- **Other browser engines**: Keep `useModelRunner.ts` on the proven LiteRT path; additional engines should use the substrate-neutral runner with a real model-specific adapter under `src/substrates`. The D1 ONNX panel is the first such consumer.
- **Dev server**: `pnpm dev` starts Vite from the workspace root.

## Verification

```bash
pnpm --filter playground typecheck
pnpm --filter playground test
pnpm --filter playground test:watch   # watch mode
```
