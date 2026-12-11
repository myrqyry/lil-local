export function checkAbort(signal?: AbortSignal): void {
  if (signal?.aborted) throw new DOMException('Jeveration generation aborted', 'AbortError')
}

/** Cancellation retires the current job after the native stage settles. */
export class ExclusiveGeneration {
  private active?: { controller: AbortController; settled: Promise<void> }
  private disposed = false
  private retirement?: Promise<void>

  async run<T>(work: (signal: AbortSignal) => Promise<T>, signal?: AbortSignal): Promise<T> {
    if (this.disposed) throw new Error('Jeveration session disposed')
    if (this.active) throw new Error('Jeveration generation already running')
    checkAbort(signal)
    const controller = new AbortController()
    let settle!: () => void
    const settled = new Promise<void>(resolve => { settle = resolve })
    this.active = { controller, settled }
    const abort = () => controller.abort()
    signal?.addEventListener('abort', abort, { once: true })
    try {
      const result = await work(controller.signal)
      checkAbort(controller.signal)
      return result
    } finally {
      signal?.removeEventListener('abort', abort)
      this.active = undefined
      settle()
    }
  }

  dispose(): Promise<void> {
    if (this.retirement) return this.retirement
    this.disposed = true
    this.active?.controller.abort()
    return this.retirement = this.active?.settled ?? Promise.resolve()
  }
}
