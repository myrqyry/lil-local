import {describe, expect, it} from 'vitest'
import {copyFloatTensor, readFloatScore} from './numericTensor'

describe('numeric tensor output boundary', () => {
  it('copies numeric arrays without keeping their backing storage', () => {
    const input = new Float32Array([1.25, -2])
    const output = copyFloatTensor(input)
    input[0] = 10
    expect(Array.from(output)).toEqual([1.25, -2])
    expect(Array.from(copyFloatTensor(new Int32Array([1, 2])))).toEqual([1, 2])
  })
  it('rejects bigint output rather than silently losing precision', () => {
    expect(() => copyFloatTensor(new BigInt64Array([9007199254740993n]))).toThrow(/64-bit/i)
    expect(() => readFloatScore(new BigUint64Array([1n]))).toThrow(/score/i)
  })
  it('rejects empty and nonfinite scores', () => {
    expect(() => readFloatScore(new Float32Array())).toThrow(/score/i)
    expect(() => readFloatScore(new Float32Array([NaN]))).toThrow(/score/i)
    expect(readFloatScore(new Float32Array([-.5]))).toBe(-.5)
  })
})
