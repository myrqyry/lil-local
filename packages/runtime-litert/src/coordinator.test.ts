import { describe, expect, it, vi } from 'vitest'
import { InferenceCoordinator } from './coordinator'

describe('InferenceCoordinator', () => {
  it('serializes inference tasks and reports queue state', async () => {
    const coordinator = new InferenceCoordinator()
    const order: string[] = []
    let releaseFirst!: () => void
    const firstGate = new Promise<void>((resolve) => { releaseFirst = resolve })

    const first = coordinator.run(async () => {
      order.push('first:start')
      await firstGate
      order.push('first:end')
      return 1
    }, undefined, 'first')

    const second = coordinator.run(async () => {
      order.push('second:start')
      return 2
    }, undefined, 'second')

    await vi.waitFor(() => expect(coordinator.snapshot().activeLabel).toBe('first'))
    expect(coordinator.snapshot().queued).toBe(1)
    expect(order).toEqual(['first:start'])

    releaseFirst()
    await expect(Promise.all([first, second])).resolves.toEqual([1, 2])
    expect(order).toEqual(['first:start', 'first:end', 'second:start'])
    expect(coordinator.snapshot()).toEqual({ active: false, activeLabel: undefined, queued: 0 })
  })

  it('rejects an aborted queued task without running it', async () => {
    const coordinator = new InferenceCoordinator()
    let releaseFirst!: () => void
    const firstGate = new Promise<void>((resolve) => { releaseFirst = resolve })
    const first = coordinator.run(() => firstGate, undefined, 'first')

    const controller = new AbortController()
    const task = vi.fn().mockResolvedValue('should-not-run')
    const second = coordinator.run(task, controller.signal, 'second')
    controller.abort()
    releaseFirst()

    await first
    await expect(second).rejects.toMatchObject({ name: 'AbortError' })
    expect(task).not.toHaveBeenCalled()
    expect(coordinator.snapshot().queued).toBe(0)
  })
})

describe('InferenceCoordinator listener isolation', () => {
  it.each(['queued', 'started', 'finished'] as const)(
    'a throwing %s listener does not break inference or sibling listeners',
    async (event) => {
      const errorSpy = vi.spyOn(console, 'error').mockImplementation(() => {})
      try {
        const coordinator = new InferenceCoordinator()
        const seen: string[] = []
        coordinator.on(event, () => { throw new Error('listener boom') })
        coordinator.on(event, () => { seen.push('ok') })

        await expect(coordinator.run(async () => 'result', undefined, 'job')).resolves.toBe('result')
        expect(seen).toEqual([event === 'finished' ? 'ok' : expect.any(String)])
        expect(errorSpy).toHaveBeenCalled()
      } finally {
        errorSpy.mockRestore()
      }
    },
  )
})

describe('Independent resource retirement barriers', () => {
  it('defers queued admission until all independent retirements settle, preserving priority and abort', async()=>{
    const coordinator=new InferenceCoordinator(),order:string[]=[]
    let releaseA!:()=>void,releaseB!:()=>void
    const a=new Promise<void>(resolve=>{releaseA=resolve})
    const b=new Promise<void>(resolve=>{releaseB=resolve})
    coordinator.deferAdmissionUntil(a)
    coordinator.deferAdmissionUntil(b)
    const low=coordinator.run(async()=>{order.push('low')})
    const high=coordinator.run(async()=>{order.push('high')},undefined,'high',{priority:1})
    const controller=new AbortController()
    const aborted=coordinator.run(async()=>{order.push('aborted')},controller.signal)
    const rejection=expect(aborted).rejects.toMatchObject({name:'AbortError'})
    controller.abort()
    await rejection
    await Promise.resolve()
    expect(order).toEqual([])
    expect(coordinator.snapshot()).toMatchObject({active:false,queued:2,pendingReleases:2})
    releaseA()
    await Promise.resolve()
    expect(order).toEqual([])
    releaseB()
    await Promise.all([low,high])
    expect(order).toEqual(['high','low'])
    expect(coordinator.snapshot()).toEqual({active:false,activeLabel:undefined,queued:0})
  })

  it('allows active work to finish, then waits for retirement registered by a queue listener',async()=>{
    const coordinator=new InferenceCoordinator()
    let finish!:()=>void,release!:()=>void
    const gate=new Promise<void>(resolve=>{finish=resolve})
    const retire=new Promise<void>(resolve=>{release=resolve})
    const active=coordinator.run(()=>gate,undefined,'active')
    await vi.waitFor(()=>expect(coordinator.snapshot().activeLabel).toBe('active'))
    const unsubscribe=coordinator.on('queued',()=>{coordinator.deferAdmissionUntil(retire)})
    const task=vi.fn(async()=>42)
    const next=coordinator.run(task,undefined,'next')
    unsubscribe()
    finish()
    await active
    await vi.waitFor(()=>expect(coordinator.snapshot().active).toBe(false))
    expect(task).not.toHaveBeenCalled()
    release()
    await expect(next).resolves.toBe(42)
  })

  it('releases admission after a failed independent cleanup without swallowing its result',async()=>{
    const coordinator=new InferenceCoordinator()
    let fail!:(error:Error)=>void
    const cleanup=new Promise<void>((_,reject)=>{fail=reject})
    expect(coordinator.deferAdmissionUntil(cleanup)).toBe(cleanup)
    const rejection=expect(cleanup).rejects.toThrow('cleanup failed')
    const next=coordinator.run(async()=>42)
    fail(Error('cleanup failed'))
    await rejection
    await expect(next).resolves.toBe(42)
  })
})
