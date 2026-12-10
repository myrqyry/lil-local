import { beforeEach, describe, expect, it, vi } from 'vitest'
import { loadAndCompile, loadLiteRt, setWebGpuDevice, getGlobalLiteRtPromise } from '@litertjs/core'
import { createLiteRtRuntime } from './context'

vi.mock('@litertjs/core', async () => {
  const actual = await vi.importActual<typeof import('@litertjs/core')>('@litertjs/core')
  return { ...actual, getGlobalLiteRtPromise: vi.fn(), loadLiteRt: vi.fn().mockResolvedValue({}), loadAndCompile: vi.fn().mockResolvedValue({}), setWebGpuDevice: vi.fn() }
})

describe('createLiteRtRuntime', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    vi.mocked(getGlobalLiteRtPromise).mockReturnValue(undefined)
    vi.stubGlobal('navigator', {})
  })

  it('selects WebGPU only after an adapter and device are usable', async () => {
    const device = {}
    vi.stubGlobal('navigator', { gpu: { requestAdapter: vi.fn().mockResolvedValue({ requestDevice: vi.fn().mockResolvedValue(device) }) } })
    const assets = { resolve: vi.fn().mockResolvedValue(new ArrayBuffer(1)) }
    const context = await createLiteRtRuntime({ assetBase: 'https://assets.test/qwen/', assets })

    expect(loadLiteRt).toHaveBeenCalledWith('https://assets.test/qwen/wasm/', { jspi: true })
    expect(context.backend).toBe('webgpu')
    await context.liteRt.loadModel('model.bin')
    expect(assets.resolve).toHaveBeenCalledWith(
      { id: 'model.bin', path: 'model.bin' },
      { signal: expect.any(AbortSignal) },
    )
    expect(loadAndCompile).toHaveBeenCalledWith(expect.any(Uint8Array), { accelerator: 'webgpu' })
    expect(setWebGpuDevice).toHaveBeenCalledWith(device)
  })

  it('loads the default WASM runtime from the package root', async () => {
    await createLiteRtRuntime({ assets: { resolve: vi.fn() } })

    expect(loadLiteRt).toHaveBeenCalledWith(
      'https://cdn.jsdelivr.net/npm/@litertjs/core@2.6.0/wasm/',
      { jspi: true },
    )
  })

  it('explicitly reuses an initialized LiteRT module for sequential independent sessions', async () => {
    const existing=Promise.resolve({} as never)
    vi.mocked(getGlobalLiteRtPromise).mockReturnValue(existing)
    vi.mocked(loadLiteRt).mockRejectedValueOnce(new Error('LiteRT is already loading / loaded.'))
    const options={backend:'wasm' as const,assets:{resolve:vi.fn()},reuseInitializedRuntime:true}
    const first=await createLiteRtRuntime(options)
    await first.liteRt.disposeAsync()
    const second=await createLiteRtRuntime(options)
    expect(second.backend).toBe('wasm')
    expect(loadLiteRt).not.toHaveBeenCalled()
    // Existing callers still reject duplicate initialization by default.
    await expect(createLiteRtRuntime({assets:options.assets})).rejects.toThrow(/already loading/)
  })

  it('falls back to WASM when WebGPU has no usable adapter', async () => {
    vi.stubGlobal('navigator', { gpu: { requestAdapter: vi.fn().mockResolvedValue(null) } })
    const context = await createLiteRtRuntime({ assets: { resolve: vi.fn().mockResolvedValue(new ArrayBuffer(1)) } })
    expect(context.backend).toBe('wasm')
  })

  it('honors an explicit WASM preference', async () => {
    vi.stubGlobal('navigator', { gpu: { requestAdapter: vi.fn().mockResolvedValue({ requestDevice: vi.fn() }) } })
    const context = await createLiteRtRuntime({ backend: 'wasm', assets: { resolve: vi.fn() } })
    expect(context.backend).toBe('wasm')
  })

  it('does not fall back for an explicit unavailable backend', async () => {
    await expect(createLiteRtRuntime({ backend: 'webgpu', assets: { resolve: vi.fn() } }))
      .rejects.toMatchObject({ code: 'BACKEND_UNAVAILABLE' })
  })

  it('falls back to WASM after an automatic GPU compile failure', async () => {
    vi.stubGlobal('navigator', { gpu: { requestAdapter: vi.fn().mockResolvedValue({ requestDevice: vi.fn().mockResolvedValue({}) }) } })
    vi.mocked(loadAndCompile).mockRejectedValueOnce(new Error('gpu compile failed')).mockResolvedValueOnce({} as never)
    const context = await createLiteRtRuntime({ assets: { resolve: vi.fn().mockResolvedValue(new ArrayBuffer(1)) } })
    await context.liteRt.loadModel('model.bin')
    expect(context.backend).toBe('wasm')
    expect(loadAndCompile).toHaveBeenNthCalledWith(2, expect.any(Uint8Array), { accelerator: 'wasm' })
  })
})
