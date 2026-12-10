import type {BackendPreference} from '@lil-local/runtime-litert'
import type {ModelAdapter} from '../adapters/types'
import {audioAdapters} from '../adapters/audio'
import {textAdapters} from '../adapters/text'
import {DirectLiteRtSession} from './litertEngine'
import {LiteRtRunnerClient} from './litertClient'
import type {Progress,RunnerState,RunResult,PreflightResult} from './litertProtocol'
export interface RunnerSession{
 executionContext:'worker'|'direct'
 load(base:string,adapter:ModelAdapter,target:BackendPreference,onProgress?:(value:Progress)=>void,signal?:AbortSignal):Promise<RunnerState>
 run(values:Record<string,unknown>):Promise<RunResult>
 preflight():Promise<PreflightResult>
 dispose():Promise<void>
}
const eligible=new Set([...audioAdapters,...textAdapters].map(adapter=>adapter.modelId))
export function createRunnerSession(adapter:ModelAdapter,target:BackendPreference):RunnerSession{
 // Explicit WASM only until GPU/WebNN worker paths are qualified. No silent
 // fallback on worker errors; no Worker in Node retains the direct path.
 if(typeof Worker!=='undefined' && !import.meta.env.DEV && target==='wasm' && eligible.has(adapter.modelId) && (!adapter.requiredBackend||adapter.requiredBackend==='wasm') && !adapter.graphs?.some(graph=>graph.requiredBackend&&graph.requiredBackend!=='wasm')){
  const client=new LiteRtRunnerClient(new Worker(new URL('./litertRunner.worker.ts',import.meta.url)))
  return {executionContext:'worker',
   load:(base,model,backend,progress,signal)=>client.load(base,model.modelId,backend,progress,signal),
   run:values=>client.run(values),preflight:()=>client.preflight(),dispose:()=>client.dispose()}
 }
 const session=new DirectLiteRtSession()
 return Object.assign(session,{executionContext:'direct' as const})
}
