import { describe, expect, it } from 'vitest'
import { ExclusiveGeneration } from './lifecycle'

describe('exclusive generation lifecycle', () => {
  it('rejects concurrent jobs, waits for running work on retirement and suppresses stale results', async () => {
    const state = new ExclusiveGeneration()
    let finish!: () => void
    const gate = new Promise<void>(resolve => { finish = resolve })
    const running = state.run(async signal => { await gate; expect(signal.aborted).toBe(true); return 123 })
    const outcome = expect(running).rejects.toMatchObject({name:'AbortError'})
    await expect(state.run(async () => 456)).rejects.toThrow('already running')
    let retired = false
    const dispose = state.dispose().then(() => { retired = true })
    await Promise.resolve()
    expect(retired).toBe(false)
    finish()
    await outcome
    await dispose
    expect(retired).toBe(true)
    await expect(state.run(async () => 0)).rejects.toThrow('disposed')
  })
  it('allows a fresh job after cancellation drains', async () => {
    const state = new ExclusiveGeneration()
    const controller = new AbortController()
    let finish!: () => void
    const gate = new Promise<void>(resolve => { finish = resolve })
    const running = state.run(async () => { await gate; return 1 },controller.signal)
    const outcome = expect(running).rejects.toMatchObject({name:'AbortError'})
    controller.abort()
    finish()
    await outcome
    await expect(state.run(async () => 2)).resolves.toBe(2)
  })
})
