type DecoderExports = {
  memory: WebAssembly.Memory
  symphonia_input_alloc_v1: (length: number) => number
  symphonia_input_free_v1: (input: number, length: number) => void
  symphonia_pcm_bytes_v1: (input: number, length: number, budget: number) => number
  symphonia_pcm_close_v1: (handle: number) => void
  symphonia_pcm_data_v1: (handle: number) => number
  symphonia_pcm_len_v1: (handle: number) => number
  symphonia_pcm_rate_v1: (handle: number) => number
  symphonia_pcm_channels_v1: (handle: number) => number
}
const scope = self as unknown as {
  onmessage: (event: MessageEvent<{audio: Uint8Array<ArrayBuffer>; wasm: Uint8Array<ArrayBuffer>; maxSamples: number}>) => void
  postMessage: (message: unknown, transfer?: Transferable[]) => void
}
scope.onmessage = async ({data: {audio, wasm, maxSamples}}) => {
  try {
    const {instance} = await WebAssembly.instantiate(wasm, {})
    const e = instance.exports as unknown as DecoderExports
    const input = e.symphonia_input_alloc_v1(audio.length)
    if (!input) throw new Error('Input allocation rejected')
    let handle = 0
    try {
      new Uint8Array(e.memory.buffer, input, audio.length).set(audio)
      handle = e.symphonia_pcm_bytes_v1(input, audio.length, maxSamples)
      if (!handle) throw new Error('Audio decode rejected')
      const ptr = e.symphonia_pcm_data_v1(handle)
      const length = e.symphonia_pcm_len_v1(handle)
      const rate = e.symphonia_pcm_rate_v1(handle)
      const channels = e.symphonia_pcm_channels_v1(handle)
      if (!ptr || !length || length > maxSamples || !rate || !channels || length % channels)
        throw new Error('Invalid PCM view')
      const pcm = new Float32Array(e.memory.buffer, ptr, length).slice()
      scope.postMessage({pcm, rate, channels}, [pcm.buffer])
    } finally {
      if (handle) e.symphonia_pcm_close_v1(handle)
      e.symphonia_input_free_v1(input, audio.length)
    }
  } catch (error) {
    scope.postMessage({error: String(error)})
  }
}
export {}
