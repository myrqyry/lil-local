import {describe,it,expect,vi} from 'vitest'
import {WorkspaceAdmission, AdmittedSubstrateRunner} from './workspaceAdmission'

function deferred<T=void>() {
 let resolve!: (value:T)=>void
 let reject!: (error:unknown)=>void
 const promise=new Promise<T>((yes,no)=>{resolve=yes;reject=no})
 return {promise,resolve,reject}
}
const descriptor={id:'test',format:'onnx',capabilities:['reasoning'] as const,requestedBackends:['webgpu'] as const}
describe('workspace residency',()=>{
 it('holds a second explicit load until the previous native disposal settles',async()=>{
  const gate=new WorkspaceAdmission()
  const retirement=deferred()
  const first=new AdmittedSubstrateRunner({...descriptor,create:async()=>({infer:async(x:string)=>x,dispose:()=>retirement.promise})},gate)
  const create=vi.fn(async()=>({infer:async(x:string)=>x,dispose:async()=>{}}))
  const second=new AdmittedSubstrateRunner({...descriptor,create},gate)
  await first.load()
  const closing=first.dispose()
  const loading=second.load()
  await Promise.resolve()
  expect(create).not.toHaveBeenCalled()
  retirement.resolve()
  await closing
  await loading
  expect(create).toHaveBeenCalledOnce()
  await second.dispose()
 })
 it('cancels a waiting runner without allocating or obstructing later loads',async()=>{
  const gate=new WorkspaceAdmission()
  const first=await gate.acquire('first')
  const create=vi.fn(async()=>({infer:async(x:string)=>x,dispose:async()=>{}}))
  const runner=new AdmittedSubstrateRunner({...descriptor,create},gate)
  const loading=runner.load()
  const rejected=expect(loading).rejects.toMatchObject({name:'AbortError'})
  await runner.dispose()
  await rejected
  expect(create).not.toHaveBeenCalled()
  await first.releaseAfter(Promise.resolve())
  const next=await gate.acquire('next')
  await next.releaseAfter(Promise.resolve())
 })
 it('waits for a late native load to settle and dispose after navigation',async()=>{
  const gate=new WorkspaceAdmission()
  const native=deferred<{infer:(x:string)=>Promise<string>;dispose:()=>Promise<void>}>()
  const dispose=vi.fn(async()=>{})
  const first=new AdmittedSubstrateRunner({...descriptor,create:()=>native.promise},gate)
  const loading=first.load()
  const rejected=expect(loading).rejects.toThrow()
  await vi.waitFor(()=>expect(first.status).toBe('loading'))
  const closing=first.dispose()
  const next=vi.fn()
  const queued=gate.acquire('next').then(lease=>{next();return lease})
  await Promise.resolve()
  expect(next).not.toHaveBeenCalled()
  native.resolve({infer:async x=>x,dispose})
  await rejected;await closing
  const lease=await queued
  expect(dispose).toHaveBeenCalledOnce()
  await lease.releaseAfter(Promise.resolve())
 })
 it('holds admission during a running inference even when the caller aborted',async()=>{
  const gate=new WorkspaceAdmission()
  const native=deferred<string>()
  const infer=vi.fn(()=>native.promise)
  const dispose=vi.fn(async()=>{})
  const first=new AdmittedSubstrateRunner({...descriptor,create:async()=>({infer,dispose})},gate)
  await first.load()
  const controller=new AbortController()
  const run=first.run('input',controller.signal)
  await vi.waitFor(()=>expect(infer).toHaveBeenCalledOnce())
  controller.abort()
  await expect(run).rejects.toMatchObject({name:'AbortError'})
  const closing=first.dispose()
  const next=vi.fn()
  const queued=gate.acquire('second').then(lease=>{next();return lease})
  await Promise.resolve()
  expect(next).not.toHaveBeenCalled()
  expect(dispose).not.toHaveBeenCalled()
  native.resolve('result')
  await closing
  const lease=await queued
  expect(dispose).toHaveBeenCalledOnce()
  await lease.releaseAfter(Promise.resolve())
 })
 it('fails closed after an uncertain release instead of admitting another model',async()=>{
  const gate=new WorkspaceAdmission()
  const lease=await gate.acquire('first')
  const queued=gate.acquire('next')
  const blocked=expect(queued).rejects.toThrow(/cleanup|retirement/i)
  await expect(lease.releaseAfter(Promise.reject(Error('native cleanup failed')))).rejects.toThrow('native cleanup failed')
  await blocked
  await expect(gate.acquire('later')).rejects.toThrow(/cleanup|retirement/i)
 })
})
