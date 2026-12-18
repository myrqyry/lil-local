import { afterEach, describe, expect, it, vi } from 'vitest'
import type { RuntimeCapabilities } from '@lil-local/inference-core'
import {
  AUTO_BACKEND_ORDER,
  probeRuntimeCapabilities,
  rankBackends,
  selectBackend,
  selectWebGpuKernelTier,
} from './capabilities'

const allAvailable: RuntimeCapabilities = {
  webgpu: { available: true },
  webnn: { available: true },
  wasm: { available: true, simd: false, threads: false, jspi: true },
}

describe('LiteRT backend selection', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('prefers WebGPU, then WebNN, then WASM in auto mode', () => {
    expect(AUTO_BACKEND_ORDER).toEqual(['webgpu', 'webnn', 'wasm'])
    expect(rankBackends(allAvailable)).toEqual(['webgpu', 'webnn', 'wasm'])
    expect(selectBackend(allAvailable)).toBe('webgpu')
  })

  it('respects per-model backend support when ranking fallbacks', () => {
    expect(rankBackends(allAvailable, { webgpu: false })).toEqual(['webnn', 'wasm'])
    expect(rankBackends(allAvailable, { webgpu: false, webnn: false })).toEqual(['wasm'])
  })

  it('does not silently substitute an explicitly requested backend', () => {
    expect(rankBackends(allAvailable, { webgpu: false }, 'webgpu')).toEqual([])
    expect(() => selectBackend(allAvailable, { webgpu: false }, 'webgpu')).toThrow(/No usable backend/)
  })

  it('detects WebNN when navigator.ml is exposed', async () => {
    vi.stubGlobal('navigator', { ml: {} })
    const capabilities = await probeRuntimeCapabilities()
    expect(capabilities.webnn.available).toBe(true)
  })
})

describe('WebGPU capability probing and WGSL tier routing', () => {
  afterEach(() => vi.unstubAllGlobals())

  function gpuAdapter(features: string[], info?: { subgroupMinSize?: number; subgroupMaxSize?: number }) {
    return {
      requestDevice: vi.fn().mockResolvedValue({}),
      features: { has: (feature: string) => features.includes(feature) },
      info,
    }
  }

  it('records shader-f16, subgroups and reported subgroup sizes from the adapter', async () => {
    vi.stubGlobal('navigator', {
      gpu: {
        requestAdapter: vi.fn().mockResolvedValue(
          gpuAdapter(['shader-f16', 'subgroups'], { subgroupMinSize: 32, subgroupMaxSize: 32 }),
        ),
      },
    })
    const caps = await probeRuntimeCapabilities()
    expect(caps.webgpu).toMatchObject({
      available: true, shaderF16: true, subgroups: true,
      subgroupMinSize: 32, subgroupMaxSize: 32,
    })
    expect(selectWebGpuKernelTier(caps)).toEqual({ tier: 'fast-sg32-f16', reason: 'subgroup-f16' })
  })

  it('routes to portable workgroup f16 on a non-32-lane adapter', async () => {
    vi.stubGlobal('navigator', {
      gpu: {
        requestAdapter: vi.fn().mockResolvedValue(
          gpuAdapter(['shader-f16', 'subgroups'], { subgroupMinSize: 16, subgroupMaxSize: 32 }),
        ),
      },
    })
    expect(selectWebGpuKernelTier(await probeRuntimeCapabilities()))
      .toEqual({ tier: 'portable-wg-f16', reason: 'workgroup-f16' })
  })

  it('falls back to adapter limits and reports absent features as false', async () => {
    vi.stubGlobal('navigator', {
      gpu: {
        requestAdapter: vi.fn().mockResolvedValue({
          requestDevice: vi.fn().mockResolvedValue({}),
          features: { has: () => false },
          limits: { minSubgroupSize: 8, maxSubgroupSize: 32 },
        }),
      },
    })
    const caps = await probeRuntimeCapabilities()
    expect(caps.webgpu).toMatchObject({
      available: true, shaderF16: false, subgroups: false,
      subgroupMinSize: 8, subgroupMaxSize: 32,
    })
    expect(selectWebGpuKernelTier(caps)).toEqual({ tier: 'portable-wg-f32', reason: 'core-f32' })
  })

  it('routes to core f32 when shader-f16 is absent and returns null without WebGPU', async () => {
    vi.stubGlobal('navigator', {
      gpu: { requestAdapter: vi.fn().mockResolvedValue(gpuAdapter([])) },
    })
    expect(selectWebGpuKernelTier(await probeRuntimeCapabilities()))
      .toEqual({ tier: 'portable-wg-f32', reason: 'core-f32' })

    vi.stubGlobal('navigator', { gpu: { requestAdapter: vi.fn().mockResolvedValue(null) } })
    expect(selectWebGpuKernelTier(await probeRuntimeCapabilities())).toBeNull()
  })
})

describe('WASM capability probes', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('validates the actual SIMD probe module on the supported Node runtime', async () => {
    vi.stubGlobal('navigator', {})
    expect((await probeRuntimeCapabilities()).wasm.simd).toBe(true)
  })

  it('reports simd:true when validate accepts a SIMD module', async () => {
    vi.stubGlobal('WebAssembly', { validate: () => true })
    const caps = await probeRuntimeCapabilities()
    expect(caps.wasm.simd).toBe(true)
    expect(caps.wasm.available).toBe(true)
  })

  it('reports simd:false when validate rejects the probe module', async () => {
    vi.stubGlobal('WebAssembly', { validate: () => false })
    const caps = await probeRuntimeCapabilities()
    expect(caps.wasm.simd).toBe(false)
  })

  it('reports threads:false when SharedArrayBuffer is absent', async () => {
    vi.stubGlobal('SharedArrayBuffer', undefined as any)
    vi.stubGlobal('WebAssembly', {
      validate: () => true,
      Memory: class {},
    })
    const caps = await probeRuntimeCapabilities()
    expect(caps.wasm.threads).toBe(false)
  })

  it('reports jspi:true only when both promising and Suspending are functions', async () => {
    vi.stubGlobal('WebAssembly', { promising: () => {}, Suspending: class {} })
    const caps = await probeRuntimeCapabilities()
    expect(caps.wasm.jspi).toBe(true)
  })

  it('reports jspi:false when only WebAssembly.Function exists', async () => {
    vi.stubGlobal('WebAssembly', { Function: class {} })
    const caps = await probeRuntimeCapabilities()
    expect(caps.wasm.jspi).toBe(false)
  })
})
