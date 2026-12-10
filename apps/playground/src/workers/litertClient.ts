import type {BackendPreference} from '@lil-local/runtime-litert'
import type {Progress,RunnerRequest,RunnerResponse,RunnerState,RunResult,PreflightResult} from './litertProtocol'

type WorkerPort=Pick<Worker,'onmessage'|'onerror'|'onmessageerror'|'postMessage'|'terminate'>
type Pending={resolve:(value:unknown)=>void;reject:(reason:unknown)=>void;progress?:(value:Progress)=>void}
type Command=Exclude<RunnerRequest,{type:'cancel-load'}>
type CommandBody=Command extends infer C?C extends Command?Omit<C,'id'>:never:never

export class LiteRtRunnerClient{
 private nextId=0
 private pending=new Map<number,Pending>()
 private failure:Error|undefined
 private closing:Promise<void>|undefined
 constructor(private readonly worker:WorkerPort){
  worker.onmessage=event=>{
   const message=event.data as RunnerResponse
   const pending=this.pending.get(message.id)
   if(!pending)return
   if(message.type==='progress'){pending.progress?.(message.progress);return}
   this.pending.delete(message.id)
   if(message.type==='result')pending.resolve(message.value)
   else pending.reject(new Error(message.message))
  }
  worker.onerror=event=>this.fail(new Error(event.message||'LiteRT worker failed'))
  worker.onmessageerror=()=>this.fail(new Error('LiteRT worker message could not be decoded'))
 }
 private fail(error:Error){
  if(this.failure)return
  this.failure=error
  this.worker.terminate()
  for(const p of this.pending.values())p.reject(error)
  this.pending.clear()
 }
 private request<T>(body:CommandBody,progress?:(value:Progress)=>void,signal?:AbortSignal,transfer?:Transferable[]):Promise<T>{
  if(this.failure)return Promise.reject(this.failure)
  if(signal?.aborted)return Promise.reject(new DOMException('Load aborted','AbortError'))
  const id=++this.nextId
  const abort=()=>{try{this.worker.postMessage({type:'cancel-load',id})}catch(error){this.fail(new Error(String(error)))}}
  const result=new Promise<unknown>((resolve,reject)=>{
   this.pending.set(id,{resolve,reject,progress})
   try{if(transfer?.length)this.worker.postMessage({...body,id},transfer);else this.worker.postMessage({...body,id})}
   catch(error){this.pending.delete(id);reject(error)}
  })
  signal?.addEventListener('abort',abort,{once:true})
  return result.finally(()=>signal?.removeEventListener('abort',abort)) as Promise<T>
 }
 load(base:string,modelId:string,backend:BackendPreference,progress?:(value:Progress)=>void,signal?:AbortSignal){
  return this.request<RunnerState>({type:'load',base,modelId,backend},progress,signal)
 }
 run(values:Record<string,unknown>){
  // Transfer owned copies, never detach the UI's reusable PCM/tensor input.
  const owned={...values}
  const transfer:Transferable[]=[]
  for(const [key,value] of Object.entries(values)){
   if(value instanceof Float32Array||value instanceof Int32Array||value instanceof Int8Array||value instanceof Uint8Array){
    const copy=value.slice()
    owned[key]=copy
    transfer.push(copy.buffer)
   }
  }
  return this.request<RunResult>({type:'run',values:owned},undefined,undefined,transfer)
 }
 preflight(){return this.request<PreflightResult>({type:'preflight'})}
 dispose():Promise<void>{
  return this.closing??=(async()=>{
   if(this.failure)return
   try{await this.request<void>({type:'dispose'})}
   finally{this.fail(new Error('LiteRT worker retired'))}
  })()
 }
}
