import { describe, expect, it } from 'vitest'
import { NemotronBrowserASR } from './nemotron'
import { CHUNK_FRAMES, CHUNK_SAMPLES, N_MELS, logMelSpectrogram, type MelSpectrogram } from './audio'

// Keep the real buffering, pre-emphasis, STFT and chunk scheduling. Substitute
// only the expensive encoder invocation so the exact submitted features are observable.
function captureStreamingFeatures() {
  const asr = new NemotronBrowserASR()
  const chunks: Float32Array[] = []
  Object.assign(asr, {
    sessions: {},
    async runFeatureChunk(mel: MelSpectrogram, frameStart: number, mainFrames: number) {
      const chunk = new Float32Array(N_MELS * mainFrames)
      for (let frame = 0; frame < mainFrames; frame++)
        for (let band = 0; band < N_MELS; band++)
          chunk[frame * N_MELS + band] = mel.data[band * mel.frames + frameStart + frame]
      chunks.push(chunk)
    },
  })
  return { asr, chunks }
}

describe('centered STFT streaming boundaries', () => {
  it('waits for the last frame’s 40 real future samples, without consuming them twice', async () => {
    const { asr, chunks } = captureStreamingFeatures()
    const audio = Float32Array.from({ length: CHUNK_SAMPLES + 40 }, (_, i) =>
      0.25 * Math.sin(i * 0.113) + (i >= CHUNK_SAMPLES ? 0.6 : 0))
    expect((await asr.pushAudio(audio.subarray(0, CHUNK_SAMPLES))).chunks).toBe(0)
    expect((await asr.pushAudio(audio.subarray(CHUNK_SAMPLES, CHUNK_SAMPLES + 39))).chunks).toBe(0)
    expect((await asr.pushAudio(audio.subarray(CHUNK_SAMPLES + 39))).chunks).toBe(1)
    const offline = logMelSpectrogram(audio)
    for (let frame = 0; frame < CHUNK_FRAMES; frame++)
      for (let band = 0; band < N_MELS; band++)
        expect(chunks[0][frame * N_MELS + band]).toBeCloseTo(offline.data[band * offline.frames + frame], 5)
    expect((await asr.pushAudio(new Float32Array(), true)).chunks).toBe(1)
  })

  it('matches offline feature frames across multiple irregular pushes and history trimming', async () => {
    const { asr, chunks } = captureStreamingFeatures()
    const audio = Float32Array.from({ length: CHUNK_SAMPLES * 3 + 317 }, (_, i) =>
      Math.sin(i * 0.093) * 0.17 + Math.cos(i * 0.031) * 0.08)
    for (let i = 0; i < audio.length; i += 320) await asr.pushAudio(audio.subarray(i, i + 320))
    await asr.pushAudio(new Float32Array(), true)
    const offline = logMelSpectrogram(audio, CHUNK_SAMPLES * 4)
    expect(chunks).toHaveLength(4)
    let max = 0
    for (let c = 0; c < chunks.length; c++)
      for (let f = 0; f < CHUNK_FRAMES; f++)
        for (let m = 0; m < N_MELS; m++)
          max = Math.max(max, Math.abs(chunks[c][f * N_MELS + m] -
            offline.data[m * offline.frames + c * CHUNK_FRAMES + f]))
    expect(max).toBeLessThan(1e-5)
  })

  it('flushes an exact chunk without waiting for future microphone samples', async () => {
    const { asr, chunks } = captureStreamingFeatures()
    const input = new Float32Array(CHUNK_SAMPLES).fill(0.1)
    expect((await asr.pushAudio(input)).chunks).toBe(0)
    expect((await asr.pushAudio(new Float32Array(), true)).chunks).toBe(1)
    expect(chunks).toHaveLength(1)
    expect((await asr.pushAudio(new Float32Array(), true)).chunks).toBe(0)
  })
})
