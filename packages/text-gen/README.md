# @lil-local/text-gen

Reusable local text generation pipelines, including the narrow
`@lil-local/text-gen/litertlm` browser entrypoint. Pin all shared packages
to the same [Git revision](../../docs/package-revision-policy.md).

## LiteRT-LM model source

`LiteRtLmTextPipelineOptions.model` accepts a URL, Blob, or a factory returning a URL, Blob or readable byte
stream synchronously or asynchronously. A stream must come from a factory
so retries can obtain a fresh stream. The factory receives the load AbortSignal. A caller may implement
verified local persistence before returning a committed stream. This is
consumer-owned storage policy, not automatic package-level caching.
The playground's LFM2.5 Instruct/Thinking integration demonstrates this
with the model-library Cache Storage; see [local execution](../../docs/local-execution.md#storage).
The playground catalog also stages required LFM variant assets independently
of loading. Gemma Full E2B, E4B GPU and both Web variants have managed
catalog acquisition; the Gemma panel passes a matching cached named `File`
to the existing worker when no local file is selected. The experimental
full E4B variant has no managed catalog plan. These are app-owned storage
paths, not automatic package caching or additional runtime qualification.
See [catalog acquisition](../../docs/local-execution.md#catalog-acquisition).

The matching LiteRT-LM 0.19.0 WASM assets must be available. A caller can
supply a matching `wasmBase`. The shared worker has a classic-worker factory
for importScripts compatibility; the default module-worker client is not
a claim of compatibility with every native loader. See the
[tool and worker usage](../../README.md#native-litert-lm-tool-proposals)
and [substrate compatibility](../../docs/web-substrates.md#litert-lm-js--wasm-compatibility).

The factory signal enables cooperative cancellation; native initialization
may continue until it settles. No automatic cloud fallback or implicit
large-model verification is promised. Existing Gemma browser qualification
is model/variant-specific and separate from the streaming-cache fixture.

Run `pnpm --filter @lil-local/text-gen test` and
`pnpm --filter @lil-local/text-gen typecheck`.
