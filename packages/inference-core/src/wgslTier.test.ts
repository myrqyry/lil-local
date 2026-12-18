import { describe, expect, it } from 'vitest'
import {
  fitsWorkgroupStorage,
  isSubgroupSizeSupported,
  selectWgslKernelTier,
  WGSL_MIN_WORKGROUP_STORAGE_BYTES,
  wgslTierElementBytes,
  wgslTierRequiredFeatures,
  type WgslFeatureSet,
} from './wgslTier'

function adapter(...features: string[]): WgslFeatureSet {
  const set = new Set(features)
  return { has: (feature) => set.has(feature) }
}

describe('WGSL kernel tier selection', () => {
  it('selects the fast 32-lane subgroup f16 tier when subgroups and shader-f16 are present', () => {
    expect(selectWgslKernelTier({
      adapter: adapter('shader-f16', 'subgroups'),
      subgroupMinSize: 32,
      subgroupMaxSize: 32,
    })).toEqual({ tier: 'fast-sg32-f16', reason: 'subgroup-f16' })
  })

  it('routes to portable workgroup f16 when subgroups are unavailable', () => {
    expect(selectWgslKernelTier({ adapter: adapter('shader-f16') }))
      .toEqual({ tier: 'portable-wg-f16', reason: 'workgroup-f16' })
  })

  it('routes to portable workgroup f16 when the adapter reports non-32 subgroup sizes', () => {
    for (const [min, max] of [[4, 4], [8, 16], [16, 32], [32, 64], [64, 64]] as const) {
      expect(selectWgslKernelTier({
        adapter: adapter('shader-f16', 'subgroups'),
        subgroupMinSize: min,
        subgroupMaxSize: max,
      }).tier).toBe('portable-wg-f16')
    }
  })

  it('routes to portable workgroup f16 when an explicit workgroup reduction is requested', () => {
    expect(selectWgslKernelTier({
      adapter: adapter('shader-f16', 'subgroups'),
      subgroupMinSize: 32,
      subgroupMaxSize: 32,
      reduce: 'workgroup',
    })).toEqual({ tier: 'portable-wg-f16', reason: 'workgroup-f16' })
  })

  it('falls back to pure core f32 when shader-f16 is missing or f16 is declined', () => {
    expect(selectWgslKernelTier({ adapter: adapter('subgroups') }))
      .toEqual({ tier: 'portable-wg-f32', reason: 'core-f32' })
    expect(selectWgslKernelTier({ adapter: adapter('shader-f16', 'subgroups'), preferF16: false }))
      .toEqual({ tier: 'portable-wg-f32', reason: 'core-f32' })
  })

  it('treats an unreported subgroup size as deferring to the runtime self-test', () => {
    expect(isSubgroupSizeSupported(undefined, undefined)).toBe(true)
    expect(isSubgroupSizeSupported(32, 32)).toBe(true)
    expect(isSubgroupSizeSupported(undefined, 32)).toBe(true)
    expect(isSubgroupSizeSupported(8, 32)).toBe(false)
  })

  it('reports the required device features and element width per tier', () => {
    expect(wgslTierRequiredFeatures('fast-sg32-f16')).toEqual(['shader-f16', 'subgroups'])
    expect(wgslTierRequiredFeatures('portable-wg-f16')).toEqual(['shader-f16'])
    expect(wgslTierRequiredFeatures('portable-wg-f32')).toEqual([])
    expect(wgslTierElementBytes('fast-sg32-f16')).toBe(2)
    expect(wgslTierElementBytes('portable-wg-f16')).toBe(2)
    expect(wgslTierElementBytes('portable-wg-f32')).toBe(4)
  })

  it('fails closed on workgroup storage budgets above the WebGPU minimum', () => {
    expect(fitsWorkgroupStorage(12288)).toBe(true)
    expect(fitsWorkgroupStorage(WGSL_MIN_WORKGROUP_STORAGE_BYTES)).toBe(true)
    expect(fitsWorkgroupStorage(WGSL_MIN_WORKGROUP_STORAGE_BYTES + 1)).toBe(false)
    expect(fitsWorkgroupStorage(24576, 32768)).toBe(true)
    expect(fitsWorkgroupStorage(24576)).toBe(false)
    expect(() => fitsWorkgroupStorage(-1)).toThrow(/nonnegative/)
    expect(() => fitsWorkgroupStorage(1.5)).toThrow(/nonnegative/)
    expect(() => fitsWorkgroupStorage(1024, 0)).toThrow(/positive/)
  })
})
