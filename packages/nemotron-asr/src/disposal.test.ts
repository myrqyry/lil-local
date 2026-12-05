import { describe, expect, it } from 'vitest'
import { NemotronBrowserASR } from './nemotron'

describe('model disposal', () => {
  it('releases retained tensors while their owning sessions are still alive', async () => {
    const model = new NemotronBrowserASR()
    let released = false
    let tensors = 0
    const session = { async release() { released = true } }
    const tensor = () => ({ dispose() {
      if (released) throw new Error('tensor owner already released')
      tensors++
    } })
    Object.assign(model, {
      sessions: { encoder: session, decoder: session, joint: session },
      cacheChannel: tensor(), cacheTime: tensor(), cacheLength: tensor(),
      hidden: tensor(), cell: tensor(),
    })
    await model.dispose()
    expect(tensors).toBe(5)
    expect(released).toBe(true)
  })
})
