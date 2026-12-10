import type { Tensor } from '@litertjs/core'

class TensorScope {
  private readonly owned = new Set<Tensor>()
  private readonly released = new WeakSet<Tensor>()

  track<T extends Tensor>(tensor: T): T {
    if (this.released.has(tensor)) throw new Error('Cannot reuse a released inference tensor')
    this.owned.add(tensor)
    return tensor
  }

  trackRecord<T extends Record<string, Tensor> | Tensor[]>(tensors: T): T {
    for (const tensor of Object.values(tensors)) this.track(tensor)
    return tensors
  }

  release(tensor: Tensor): void {
    if (!this.owned.delete(tensor)) return
    this.released.add(tensor)
    tensor.delete?.()
  }

  dispose(): unknown[] {
    const errors: unknown[] = []
    for (const tensor of this.owned) {
      try { this.release(tensor) } catch (error) { errors.push(error) }
    }
    return errors
  }
}

/** Native tensors must not escape this scope; return owned CPU results instead. */
export async function withTensorScope<T>(run: (scope: TensorScope) => Promise<T>): Promise<T> {
  const scope = new TensorScope()
  let failed = true
  try {
    const result = await run(scope)
    failed = false
    return result
  } finally {
    const errors = scope.dispose()
    if (errors.length) {
      if (!failed) throw errors[0]
      console.warn('Inference tensor cleanup also failed', ...errors)
    }
  }
}
