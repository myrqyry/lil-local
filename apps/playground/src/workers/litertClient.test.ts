import {describe,it,expect,vi} from 'vitest'
import {LiteRtRunnerClient} from './litertClient'
import type {RunnerResponse} from './litertProtocol'

function fake(){
 const messages:unknown[]=[]
 const worker={onmessage:null as ((event:MessageEvent<RunnerResponse>)=>void)|null,onerror:null as ((event:ErrorEvent)=>void)|null,onmessageerror:null as (()=>void)|null,postMessage:vi.fn((message:unknown)=>{messages.push(message)}),terminate:vi.fn()}
 const client=new LiteRtRunnerClient(worker as unknown as Worker)
 const reply=(data:RunnerResponse)=>worker.onmessage?.({data} as MessageEvent<RunnerResponse>)
 return {client,worker,reply,messages}
}
describe('LiteRT worker RPC',()=>{
 it('correlates progress and result, retaining caller-owned typed arrays',async()=>{
  const {client,worker,reply}=fake()
  const progress=vi.fn()
  const loading=client.load('https://app.test/','crepe-pitch','wasm',progress)
  reply({id:1,type:'progress',progress:{loadedBytes:4,totalBytes:8}})
  expect(progress).toHaveBeenCalledWith({loadedBytes:4,totalBytes:8})
  reply({id:1,type:'result',value:{info:null,backend:'wasm',telemetry:[],assetProvenance:[]}})
  await loading
  const audio=new Float32Array([1,2,3])
  const running=client.run({audio})
  const [message,transfer]=worker.postMessage.mock.calls[1] as unknown as [{id:number;type:string;values:{audio:Float32Array}},ArrayBuffer[]]
  expect(message).toEqual({id:2,type:'run',values:{audio}})
  expect(message.values.audio.buffer).not.toBe(audio.buffer)
  expect(transfer).toEqual([message.values.audio.buffer])
  reply({id:2,type:'error',message:'bad input'})
  await expect(running).rejects.toThrow('bad input')
  expect(audio.byteLength).toBe(12)
 })
 it('awaits retirement acknowledgement before terminating the worker',async()=>{
  const {client,worker,reply}=fake()
  const closing=client.dispose()
  expect(worker.terminate).not.toHaveBeenCalled()
  reply({id:1,type:'result',value:undefined})
  await closing
  expect(worker.terminate).toHaveBeenCalledOnce()
  expect(client.dispose()).toBe(closing)
 })
 it('rejects pending and future operations on worker failure',async()=>{
  const {client,worker}=fake()
  const loading=client.load('https://app.test/','crepe-pitch','wasm')
  worker.onerror?.({message:'worker failed'} as ErrorEvent)
  await expect(loading).rejects.toThrow('worker failed')
  await expect(client.run({})).rejects.toThrow('worker failed')
  expect(worker.terminate).toHaveBeenCalledOnce()
 })
})
