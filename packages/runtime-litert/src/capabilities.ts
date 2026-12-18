import type { Backend, RuntimeCapabilities, WgslTierSelection } from '@lil-local/inference-core'
import { selectWgslKernelTier } from '@lil-local/inference-core'

type WebGpuAdapter = {
  requestDevice(): Promise<unknown>
  features?: { has(feature: string): boolean }
  info?: { subgroupMinSize?: number; subgroupMaxSize?: number }
  limits?: { minSubgroupSize?: number; maxSubgroupSize?: number }
}

type WebGpu = {
  requestAdapter(): Promise<WebGpuAdapter | null>
}

type NavigatorWithAccelerators = {
  gpu?: WebGpu
  ml?: unknown
}

function probeWasmSimd(): boolean {
  try {
    // Minimal WASM module using SIMD v128.const (0xfd 0x0c). The immediate
    // is exactly 16 bytes; undersized immediates are rejected by validate().
    return typeof WebAssembly !== 'undefined' && WebAssembly.validate(new Uint8Array([
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,  // header
      0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b,        // type section (1 func, () -> v128)
      0x03, 0x02, 0x01, 0x00,                          // function section (1 func, type 0)
      0x0a, 0x16, 0x01, 0x14, 0x00,                    // code section (size 22: 1 func, body 20, 0 locals)
      0xfd, 0x0c,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x0b,
    ]))
  } catch { return false }
}

function probeWasmThreads(): boolean {
  try {
    if (typeof SharedArrayBuffer === 'undefined') return false
    // Threads require crossOriginIsolated + shared WebAssembly.Memory
    if ((globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated === false) return false
    return WebAssembly.validate(new Uint8Array([
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ])) && typeof SharedArrayBuffer !== 'undefined'
      && (() => { try { new WebAssembly.Memory({ initial: 1, maximum: 1, shared: true } as WebAssembly.MemoryDescriptor); return true } catch { return false } })()
  } catch { return false }
}

function probeWasmJspi(): boolean {
  try {
    // WebAssembly JSPI is exposed via WebAssembly.promising and
    // WebAssembly.Suspending; WebAssembly.Function is not JSPI evidence.
    const w = WebAssembly as unknown as { promising?: unknown; Suspending?: unknown }
    return typeof w.promising === 'function' && typeof w.Suspending === 'function'
  } catch { return false }
}

export function probeWasmCapabilities(): RuntimeCapabilities['wasm'] {
  return { available: typeof WebAssembly !== 'undefined', simd: probeWasmSimd(), threads: probeWasmThreads(), jspi: probeWasmJspi() }
}

export async function probeRuntimeCapabilities(): Promise<RuntimeCapabilities> {
  const caps: RuntimeCapabilities = {
    webgpu: { available: false },
    wasm: probeWasmCapabilities(),
    webnn: { available: false, reason: 'WebNN is not exposed by this browser' },
  }

  const navigatorLike = (globalThis as { navigator?: NavigatorWithAccelerators }).navigator
  const gpu = navigatorLike?.gpu
  if (gpu) {
    try {
      const adapter = await gpu.requestAdapter()
      if (adapter) {
        await adapter.requestDevice()
        const shaderF16 = adapter.features?.has('shader-f16') ?? false
        const subgroups = adapter.features?.has('subgroups') ?? false
        const subgroupMinSize = adapter.info?.subgroupMinSize ?? adapter.limits?.minSubgroupSize
        const subgroupMaxSize = adapter.info?.subgroupMaxSize ?? adapter.limits?.maxSubgroupSize
        caps.webgpu = {
          available: true,
          shaderF16,
          subgroups,
          ...(subgroupMinSize === undefined ? {} : { subgroupMinSize }),
          ...(subgroupMaxSize === undefined ? {} : { subgroupMaxSize }),
        }
      }
    } catch {
      caps.webgpu = { available: false }
    }
  }

  if (navigatorLike?.ml) {
    caps.webnn = { available: true }
  }

  return caps
}

/**
 * Choose a WGSL kernel tier from already-probed capabilities. This is pure
 * routing: it does not request a device, compile shaders, or claim execution.
 */
export function selectWebGpuKernelTier(caps: RuntimeCapabilities): WgslTierSelection | null {
  if (!caps.webgpu.available) return null
  const enabled = new Set<string>()
  if (caps.webgpu.shaderF16) enabled.add('shader-f16')
  if (caps.webgpu.subgroups) enabled.add('subgroups')
  return selectWgslKernelTier({
    adapter: { has: (feature) => enabled.has(feature) },
    subgroupMinSize: caps.webgpu.subgroupMinSize,
    subgroupMaxSize: caps.webgpu.subgroupMaxSize,
  })
}

export type BackendPreference = 'auto' | Backend

export const AUTO_BACKEND_ORDER = ['webgpu', 'webnn', 'wasm'] as const satisfies readonly Backend[]

export function rankBackends(
  capabilities: RuntimeCapabilities,
  supported: Partial<Record<Backend, boolean | 'experimental'>> = {},
  preference: BackendPreference = 'auto',
): Backend[] {
  const candidates: readonly Backend[] = preference === 'auto' ? AUTO_BACKEND_ORDER : [preference]
  return candidates.filter((backend) => supported[backend] !== false && capabilities[backend].available)
}

export function selectBackend(
  capabilities: RuntimeCapabilities,
  supported: Partial<Record<Backend, boolean | 'experimental'>> = {},
  preference: BackendPreference = 'auto',
): Backend {
  const [backend] = rankBackends(capabilities, supported, preference)
  if (!backend) throw new Error(`No usable backend for preference ${preference}`)
  return backend
}
