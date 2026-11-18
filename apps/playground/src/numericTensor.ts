import type { TypedArray } from '@litertjs/core'

/** The plotting/image path consumes numeric floats, not 64-bit token/index arrays. */
export function copyFloatTensor(data: TypedArray): Float32Array {
  if (data instanceof BigInt64Array || data instanceof BigUint64Array)
    throw new Error('Cannot display a 64-bit integer tensor as floating-point data')
  return new Float32Array(data)
}

export function readFloatScore(data: TypedArray): number {
  const value = data[0]
  if (typeof value !== 'number' || !Number.isFinite(value))
    throw new Error('Expected a finite numeric relevance score')
  return value
}
