import { expect, it } from 'vitest'
import { Rng, sampleCodes, randomState } from './sampling'
it('preserves upstream seed zero alias and deterministic state', () => {
  const a = new Rng(0), b = new Rng(1)
  expect(Array.from({length:16},()=>a.u32())).toEqual(Array.from({length:16},()=>b.u32()))
  const codebook = new Float32Array(8192*64).fill(0.5), mask = new Float32Array(64).fill(-1)
  const x = randomState(new Rng(42),codebook,mask,.5,.1)
  const y = randomState(new Rng(42),codebook,mask,.5,.1)
  expect(x).toEqual(y)
  expect(x.state.length).toBe(128*64)
  expect(x.t[0]).toBeGreaterThan(0)
  expect(x.t[0]).toBeLessThan(1)
})
it('samples exactly 128 legal codes and rejects nonfinite logits', () => {
  const logits = new Float32Array(128*8192)
  const noise = new Float32Array(logits.length)
  logits[33] = 1
  expect(sampleCodes(logits,noise)[0]).toBe(33n)
  expect(sampleCodes(logits,noise).length).toBe(128)
  logits[0]=NaN
  expect(()=>sampleCodes(logits,noise)).toThrow('finite')
})
