export type WgslKernelTier = 'fast-sg32-f16' | 'portable-wg-f16' | 'portable-wg-f32'

export type WgslReductionMode = 'subgroup' | 'workgroup'

export interface WgslFeatureSet {
  has(feature: string): boolean
}

export interface WgslTierOptions {
  readonly adapter: WgslFeatureSet
  readonly subgroupMinSize?: number
  readonly subgroupMaxSize?: number
  readonly reduce?: WgslReductionMode
  readonly preferF16?: boolean
}

export type WgslTierReason = 'subgroup-f16' | 'workgroup-f16' | 'core-f32'

export interface WgslTierSelection {
  readonly tier: WgslKernelTier
  readonly reason: WgslTierReason
}

export const WGSL_MIN_WORKGROUP_STORAGE_BYTES = 16384

export function isSubgroupSizeSupported(
  subgroupMinSize?: number,
  subgroupMaxSize?: number,
): boolean {
  if (subgroupMinSize === undefined) return true
  return subgroupMinSize === 32 && subgroupMaxSize === 32
}

export function selectWgslKernelTier(options: WgslTierOptions): WgslTierSelection {
  const preferF16 = options.preferF16 ?? true
  const reduce = options.reduce ?? 'subgroup'

  if (!preferF16 || !options.adapter.has('shader-f16')) {
    return { tier: 'portable-wg-f32', reason: 'core-f32' }
  }

  const canSubgroup =
    reduce === 'subgroup' &&
    options.adapter.has('subgroups') &&
    isSubgroupSizeSupported(options.subgroupMinSize, options.subgroupMaxSize)

  return canSubgroup
    ? { tier: 'fast-sg32-f16', reason: 'subgroup-f16' }
    : { tier: 'portable-wg-f16', reason: 'workgroup-f16' }
}

export function wgslTierRequiredFeatures(tier: WgslKernelTier): readonly string[] {
  if (tier === 'fast-sg32-f16') return ['shader-f16', 'subgroups']
  if (tier === 'portable-wg-f16') return ['shader-f16']
  return []
}

export function wgslTierElementBytes(tier: WgslKernelTier): 2 | 4 {
  return tier === 'portable-wg-f32' ? 4 : 2
}

export function fitsWorkgroupStorage(
  bytes: number,
  limit = WGSL_MIN_WORKGROUP_STORAGE_BYTES,
): boolean {
  if (!Number.isInteger(bytes) || bytes < 0) {
    throw new Error('Workgroup storage bytes must be a nonnegative integer')
  }
  if (!Number.isInteger(limit) || limit <= 0) {
    throw new Error('Workgroup storage limit must be a positive integer')
  }
  return bytes <= limit
}
