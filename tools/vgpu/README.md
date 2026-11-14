# Optional vGPU verification for Lil-local Pix2Pix

This is developer-only verification of the existing Rust/wgpu Pix2Pix shader.
It does **not** replace Rust, LiteRT, ONNX, the browser runtime, or the real model
qualification/weight-parity tests. The main pnpm workspace does not depend on it.

## Run

From the Lil-local repository root (Node 22+, pnpm 11+):

```sh
pnpm --dir tools/vgpu install --frozen-lockfile --ignore-scripts
node --test tools/vgpu/native-entrypoints.node-test.mjs
node tools/vgpu/verify-pix2pix.mjs
```

To verify that invalid WGSL is actually caught, run this deliberate in-memory
negative control; its **expected** exit code is 1 and it does not edit shader files:

```sh
node tools/vgpu/verify-pix2pix.mjs --negative-control
```

The pinned isolated workspace uses `@vgpu/wgsl@0.6.0` for shader preparation
and reflection, then `vgpu/node@0.6.0` (Dawn) to compile a real WebGPU
shader module. The tool checks that the Rust module includes the same
`shaders.wgsl` being inspected and that every literal
`wgpu::ComputePipelineDescriptor`, `wgpu::VertexState`, and
`wgpu::FragmentState` entry point matches a reflected name and stage.
Compute workgroup dimensions must be positive integers. Extra WGSL entry
points are reported but allowed.

This intentionally does **not** check that all reflection bindings have
unique group/binding pairs: the single WGSL source defines multiple entry
points that reuse binding numbers for different compute pipelines. Such a
global uniqueness check would incorrectly reject this valid shader.
The checks also do not prove real pipeline/bind-group creation, dispatch,
output correctness, shader performance, FP16 acceleration, or real model
inference. Existing native/browser qualification remains authoritative.

## Initial local qualification — November 13, 2026

Against the repository's unmodified 864-line WGSL and Rust source:

- **9/9** native Rust pipeline entry points matched WGSL reflection and stage.
- Three additional WGSL compute entry points were unused in Rust:
  `conv2d_down_ubo`, `conv_transpose2d_up_ubo`, and
  `conv_transpose2d_up_texarray`. These are not errors.
- vGPU shader preparation plus real Dawn/WebGPU shader-module compilation
  reported zero errors on the available host adapter.
- **8/8** Node contract tests passed. Injecting an unresolved WGSL call
  in memory made Dawn report an error and the command exit 1.
- No weights were loaded, no performance was benchmarked, and no changes
  were made to Pix2Pix's Rust/WASM production path.
