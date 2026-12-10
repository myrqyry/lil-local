import { describe, expect, it, vi } from 'vitest'
import type { Tensor } from '@litertjs/core'
import { withTensorScope } from './tensorScope'
import { crepeAdapter } from '../adapters/audio'
import { rtmposeFaceAdapter } from '../adapters/batch2'
import { settleAll } from '../adapters/util'

function tensor() {
  const values = new Float32Array([1, 2])
  const deleteTensor = vi.fn(() => { values.fill(0) })
  return { value: { data: async () => values, delete: deleteTensor } as unknown as Tensor, deleteTensor }
}

describe('inference tensor ownership', () => {
  it('disposes aliased inputs and outputs exactly once after readback', async () => {
    const a = tensor()
    const b = tensor()
    const result = await withTensorScope(async scope => {
      scope.track(a.value)
      scope.track(a.value)
      scope.track(b.value)
      return new Float32Array(await b.value.data() as Float32Array)
    })
    expect(result).toEqual(new Float32Array([1, 2]))
    expect(a.deleteTensor).toHaveBeenCalledOnce()
    expect(b.deleteTensor).toHaveBeenCalledOnce()
  })

  it('releases early without retaining or double deleting tensors and cleans up on failure', async () => {
    const a = tensor()
    const b = tensor()
    await expect(withTensorScope(async scope => {
      scope.track(a.value)
      scope.release(a.value)
      expect(a.deleteTensor).toHaveBeenCalledOnce()
      scope.track(b.value)
      throw new Error('inference failed')
    })).rejects.toThrow('inference failed')
    expect(a.deleteTensor).toHaveBeenCalledOnce()
    expect(b.deleteTensor).toHaveBeenCalledOnce()
  })

  it('continues cleanup if one deletion throws and preserves the primary error', async () => {
    const a = tensor()
    const b = tensor()
    a.deleteTensor.mockImplementation(() => { throw new Error('delete failed') })
    await expect(withTensorScope(async scope => {
      scope.track(a.value)
      scope.track(b.value)
      throw new Error('inference failed')
    })).rejects.toThrow('inference failed')
    expect(b.deleteTensor).toHaveBeenCalledOnce()
  })

  it('waits for sibling readbacks before disposing after a parallel failure', async () => {
    const a = tensor()
    let finish!: () => void
    const pending = new Promise<void>(resolve => { finish = resolve })
    let releasedBeforeRead = false
    const result = withTensorScope(async scope => {
      scope.track(a.value)
      await settleAll([
        Promise.reject(new Error('read failed')),
        pending.then(() => { releasedBeforeRead = a.deleteTensor.mock.calls.length > 0 }),
      ])
    }).catch(error => error)
    await new Promise(resolve => setTimeout(resolve, 0))
    expect(a.deleteTensor).not.toHaveBeenCalled()
    finish()
    expect(await result).toMatchObject({ message: 'read failed' })
    expect(releasedBeforeRead).toBe(false)
    expect(a.deleteTensor).toHaveBeenCalledOnce()
  })

  it('keeps CREPE frame-local tensors released before the next prediction', async () => {
    const allocations: ReturnType<typeof tensor>[] = []
    const makeTensor = () => {
      const t = tensor()
      allocations.push(t)
      return t.value
    }
    await withTensorScope(async scope => {
      await crepeAdapter.run!({ audio: Float32Array.from({ length: 320 }, (_, i) => Math.sin(i / 4)) }, {
        createTensor: () => scope.track(makeTensor()),
        predict: async () => {
          // The previous frame's two allocations have been released.
          for (const previous of allocations.slice(0, -1)) expect(previous.deleteTensor).toHaveBeenCalledOnce()
          const activation = new Float32Array(360)
          activation[200] = 1
          const out = makeTensor()
          vi.spyOn(out, 'data').mockResolvedValue(activation)
          return scope.trackRecord({ output: out })
        },
        releaseTensor: value => scope.release(value),
      })
    })
    expect(allocations).toHaveLength(4)
    expect(allocations.every(t => t.deleteTensor.mock.calls.length === 1)).toBe(true)
  })

  it('pose results survive disposal without retaining native tensors', async () => {
    const a = tensor()
    const b = tensor()
    const result = await rtmposeFaceAdapter.parseOutputs({ simcc_x: a.value, simcc_y: b.value })
    a.value.delete()
    b.value.delete()
    expect(result.simcc_x).toEqual(new Float32Array([1, 2]))
    expect(result.simcc_y).toEqual(new Float32Array([1, 2]))
  })
})
