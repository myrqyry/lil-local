/** Explicit, one-shot local decoder. The caller supplies a compatible Wasm module. */
export interface PortablePcm {
  pcm: Float32Array
  rate: number
  channels: number
}
export interface PortableAudioOptions {
  maxSamples?: number
  signal?: AbortSignal
  timeoutMs?: number
}

export async function decodePortablePcm(
  bytes: Uint8Array, moduleBytes: Uint8Array, options: PortableAudioOptions = {},
): Promise<PortablePcm> {
  const { maxSamples = 16_000_000, signal, timeoutMs = 30_000 } = options
  if (!bytes.length || bytes.length > 64 * 1024 * 1024) throw new Error('Invalid input size')
  if (!Number.isSafeInteger(maxSamples) || maxSamples < 1 || maxSamples > 100_000_000)
    throw new Error('Invalid sample budget')
  if (!Number.isFinite(timeoutMs) || timeoutMs <= 0) throw new Error('Invalid decoder timeout')
  if (signal?.aborted) throw new DOMException('Audio decode aborted', 'AbortError')
  if (!moduleBytes.length || moduleBytes.length > 16 * 1024 * 1024) throw new Error('Invalid module size')
  const audio = new Uint8Array(bytes)
  const wasm = new Uint8Array(moduleBytes)
  const worker = new Worker(new URL('./portable-audio.worker.ts', import.meta.url), {type: 'module'})
  return new Promise((resolve, reject) => {
    let timer: ReturnType<typeof setTimeout>
    const cleanup = () => {
      clearTimeout(timer)
      signal?.removeEventListener('abort', abort)
      worker.terminate()
    }
    const fail = (error: Error) => { cleanup(); reject(error) }
    const abort = () => fail(new DOMException('Audio decode aborted', 'AbortError'))
    timer = setTimeout(() => fail(new Error('Audio decode timed out')), timeoutMs)
    signal?.addEventListener('abort', abort, {once: true})
    worker.onerror = () => fail(new Error('Audio decoder worker failed'))
    worker.onmessageerror = () => fail(new Error('Audio decoder response invalid'))
    worker.onmessage = ({data}) => {
      if (data?.error) return fail(new Error(String(data.error)))
      const {pcm, rate, channels} = data ?? {}
      if (!(pcm instanceof Float32Array) || !Number.isSafeInteger(rate) || rate < 1 ||
          !Number.isSafeInteger(channels) || channels < 1 || !pcm.length ||
          pcm.length > maxSamples || pcm.length % channels || !pcm.every(Number.isFinite))
        return fail(new Error('Invalid decoded PCM'))
      cleanup()
      resolve({pcm, rate, channels})
    }
    try { worker.postMessage({audio, wasm, maxSamples}, [audio.buffer, wasm.buffer]) }
    catch (error) { fail(error instanceof Error ? error : new Error(String(error))) }
  })
}
