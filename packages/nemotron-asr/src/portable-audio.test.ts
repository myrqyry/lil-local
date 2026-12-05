import { describe, expect, it } from 'vitest'
import { decodePortablePcm } from './portable-audio'
import { decodeAudioFile } from './audio'

describe('explicit portable audio decoder', () => {
  it('rejects empty input before allocating a worker', async () => {
    await expect(decodePortablePcm(new Uint8Array(), new Uint8Array([1]))).rejects.toThrow(/input size/i)
  })
  it('rejects an invalid PCM budget before allocating a worker', async () => {
    await expect(decodePortablePcm(new Uint8Array([1]), new Uint8Array([1]), {maxSamples: 0})).rejects.toThrow(/budget/i)
  })
  it('rejects a pre-aborted request without creating a worker', async () => {
    const controller = new AbortController()
    controller.abort()
    await expect(decodePortablePcm(new Uint8Array([1]), new Uint8Array([1]), {signal: controller.signal})).rejects.toMatchObject({name: 'AbortError'})
  })
  it('rejects empty portable file before touching Web Audio', async () => {
    await expect(decodeAudioFile(new File([], 'empty.ogg'), {moduleBytes: new Uint8Array([1])})).rejects.toThrow(/input size/i)
  })
  it('rejects a cancelled portable file before reading it', async () => {
    const controller = new AbortController()
    controller.abort()
    await expect(decodeAudioFile(new File(['x'], 'audio.ogg'), {moduleBytes: new Uint8Array([1]), signal: controller.signal})).rejects.toMatchObject({name: 'AbortError'})
  })
})
