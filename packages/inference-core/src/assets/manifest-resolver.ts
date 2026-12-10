import {
  InferenceError,
  type AssetRequestOptions,
  type AssetResolver,
  type ModelAsset,
  type ModelManifest,
} from '../types'

/** A fresh, synchronous SHA-256 state; update must consume bytes before returning. */
export interface IncrementalHasher {
  update(chunk: Uint8Array): void
  digestHex(): string
}

export interface AssetIntegrityVerificationOptions {
  /**
   * Largest artifact that may be fully buffered for SHA-256 verification.
   * Undefined keeps strict hashing for every declared SHA-256.
   * Applies only to the whole-buffer Web Crypto path, not an injected hasher.
   */
  maxSha256Bytes?: number
  /** Opt in to incremental hashing, including assets above maxSha256Bytes.
   * Stream consumers must read through EOF and discard partial results on error. */
  createHasher?: () => IncrementalHasher
}

function assetFromManifest(manifest: ModelManifest, asset: ModelAsset): ModelAsset {
  // Integrity facts describe bytes at a concrete path. Semantic IDs can be
  // reused for dynamic assets (for example different TTS voices), so an ID
  // match must never make one path inherit another path's size/hash.
  return manifest.assets.find((candidate) => candidate.path === asset.path) ?? asset
}

function shouldVerifySha256(
  asset: ModelAsset,
  actualBytes: number | undefined,
  options: AssetIntegrityVerificationOptions,
): boolean {
  if (asset.sha256 === undefined) return false
  if (options.createHasher) return true
  const max = options.maxSha256Bytes
  if (max === undefined) return true
  const bytes = asset.bytes ?? actualBytes
  // A streamed asset with unknown length cannot be safely whole-buffer hashed
  // under a memory ceiling because the decision would arrive only after the
  // ceiling had already been crossed. Keep it streaming/unverified instead.
  return bytes !== undefined && bytes <= max
}

function bytesFromStream(
  asset: ModelAsset,
  stream: ReadableStream<Uint8Array>,
): Promise<ArrayBuffer> {
  return (async () => {
    const reader = stream.getReader()
    const chunks: Uint8Array[] = []
    const expectedBytes = asset.bytes
    let total = 0

    while (true) {
      const next = await reader.read()
      if (next.done) break

      const nextTotal = total + next.value.byteLength
      if (expectedBytes !== undefined && nextTotal > expectedBytes) {
        await reader.cancel('asset exceeds declared byte length')
        throw new InferenceError(
          'ASSET_INTEGRITY_FAILED',
          `${asset.id}: expected ${expectedBytes} bytes, received more than ${expectedBytes}`,
          { asset: asset.id, stage: 'assets' },
        )
      }
      chunks.push(next.value)
      total = nextTotal
    }

    if (expectedBytes !== undefined && total !== expectedBytes) {
      throw new InferenceError(
        'ASSET_INTEGRITY_FAILED',
        `${asset.id}: expected ${expectedBytes} bytes, received ${total}`,
        { asset: asset.id, stage: 'assets' },
      )
    }

    const result = new Uint8Array(total)
    let offset = 0
    for (const chunk of chunks) {
      result.set(chunk, offset)
      offset += chunk.byteLength
    }
    return result.buffer
  })()
}

function lengthVerifyingStream(
  asset: ModelAsset,
  stream: ReadableStream<Uint8Array>,
): ReadableStream<Uint8Array> {
  const expectedBytes = asset.bytes
  if (expectedBytes === undefined) return stream

  const reader = stream.getReader()
  let total = 0
  return new ReadableStream<Uint8Array>({
    async pull(controller) {
      try {
        const next = await reader.read()
        if (next.done) {
          if (total !== expectedBytes) {
            controller.error(new InferenceError(
              'ASSET_INTEGRITY_FAILED',
              `${asset.id}: expected ${expectedBytes} bytes, received ${total}`,
              { asset: asset.id, stage: 'assets' },
            ))
            return
          }
          controller.close()
          return
        }
        total += next.value.byteLength
        if (total > expectedBytes) {
          await reader.cancel('asset exceeds declared byte length')
          controller.error(new InferenceError(
            'ASSET_INTEGRITY_FAILED',
            `${asset.id}: expected ${expectedBytes} bytes, received more than ${expectedBytes}`,
            { asset: asset.id, stage: 'assets' },
          ))
          return
        }
        controller.enqueue(next.value)
      } catch (error) {
        controller.error(error)
      }
    },
    cancel(reason) {
      return reader.cancel(reason)
    },
  })
}

function assertDigest(asset: ModelAsset, actual: string): void {
  if (actual.toLowerCase() !== asset.sha256!.toLowerCase()) {
    throw new InferenceError(
      'ASSET_INTEGRITY_FAILED',
      `${asset.id}: expected SHA-256 ${asset.sha256}, received ${actual}`,
      { asset: asset.id, stage: 'assets' },
    )
  }
}

function incrementalVerifyingStream(
  asset: ModelAsset,
  stream: ReadableStream<Uint8Array>,
  hasher: IncrementalHasher,
  signal?: AbortSignal,
): ReadableStream<Uint8Array> {
  let total = 0
  const expected = asset.bytes
  return stream.pipeThrough(new TransformStream<Uint8Array, Uint8Array>({
    transform(chunk, controller) {
      total += chunk.byteLength
      if (expected !== undefined && total > expected) {
        throw new InferenceError('ASSET_INTEGRITY_FAILED',
          `${asset.id}: expected ${expected} bytes, received more than ${expected}`,
          { asset: asset.id, stage: 'assets' })
      }
      hasher.update(chunk)
      controller.enqueue(chunk)
    },
    flush() {
      if (expected !== undefined && total !== expected) {
        throw new InferenceError('ASSET_INTEGRITY_FAILED',
          `${asset.id}: expected ${expected} bytes, received ${total}`,
          { asset: asset.id, stage: 'assets' })
      }
      assertDigest(asset, hasher.digestHex())
    },
  }), { signal })
}

async function sha256(buffer: ArrayBuffer): Promise<string> {
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', buffer))
  return Array.from(digest, (value) => value.toString(16).padStart(2, '0')).join('')
}

export async function verifyAssetIntegrity(
  asset: ModelAsset,
  buffer: ArrayBuffer,
  options: AssetIntegrityVerificationOptions = {},
): Promise<ArrayBuffer> {
  if (asset.bytes !== undefined && buffer.byteLength !== asset.bytes) {
    throw new InferenceError(
      'ASSET_INTEGRITY_FAILED',
      `${asset.id}: expected ${asset.bytes} bytes, received ${buffer.byteLength}`,
      { asset: asset.id, stage: 'assets' },
    )
  }

  if (shouldVerifySha256(asset, buffer.byteLength, options)) {
    if (options.createHasher) {
      const hasher = options.createHasher()
      hasher.update(new Uint8Array(buffer))
      assertDigest(asset, hasher.digestHex())
    } else {
      assertDigest(asset, await sha256(buffer))
    }
  }

  return buffer
}

export function createManifestVerifyingAssetResolver(
  manifest: ModelManifest,
  inner: AssetResolver,
  verificationOptions: AssetIntegrityVerificationOptions = {},
): AssetResolver {
  return {
    async resolve(asset: ModelAsset, options?: AssetRequestOptions): Promise<ArrayBuffer> {
      return verifyAssetIntegrity(
        assetFromManifest(manifest, asset),
        await inner.resolve(asset, options),
        verificationOptions,
      )
    },

    stream: inner.stream
      ? async (asset: ModelAsset, options?: AssetRequestOptions): Promise<ReadableStream<Uint8Array>> => {
          const manifestAsset = assetFromManifest(manifest, asset)
          // Construct before opening the source so a factory failure does not
          // leave a fetched stream unattended.
          const hasher = manifestAsset.sha256 !== undefined
            ? verificationOptions.createHasher?.()
            : undefined
          const stream = await inner.stream!(asset, options)
          if (hasher) return incrementalVerifyingStream(manifestAsset, stream, hasher, options?.signal)
          if (!shouldVerifySha256(manifestAsset, undefined, verificationOptions)) {
            // Large artifacts can keep streaming without a second full buffer;
            // declared byte length is still enforced as chunks pass through.
            return lengthVerifyingStream(manifestAsset, stream)
          }

          const verified = await verifyAssetIntegrity(
            manifestAsset,
            await bytesFromStream(manifestAsset, stream),
            verificationOptions,
          )
          return new ReadableStream({
            start(controller) {
              controller.enqueue(new Uint8Array(verified))
              controller.close()
            },
          })
        }
      : undefined,
  }
}
