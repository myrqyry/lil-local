import {audioAdapters} from '../adapters/audio'
import {textAdapters} from '../adapters/text'
import {DirectLiteRtSession,errorMessage} from './litertEngine'
import type {RunnerRequest,RunnerResponse} from './litertProtocol'
const adapters=new Map([...audioAdapters,...textAdapters].map(adapter=>[adapter.modelId,adapter]))
// Classic importScripts does not set document.currentScript. Emscripten
// otherwise resolves the wasm next to this bundled worker rather than the JS
// loader. LiteRT's wasm-utils passes the existing Module to ModuleFactory.
const runtimeBase='https://cdn.jsdelivr.net/npm/@litertjs/core@2.6.0/'
const workerGlobal=self as typeof self & {Module?:{locateFile:(path:string)=>string}}
const session=new DirectLiteRtSession(runtimeBase)
const post=(response:RunnerResponse)=>self.postMessage(response)
let tail=Promise.resolve()
let load:{id:number;controller:AbortController}|undefined
self.onmessage=(event:MessageEvent<RunnerRequest>)=>{
 const message=event.data
 if(message.type==='cancel-load'){
  if(load?.id===message.id)load.controller.abort()
  return
 }
 tail=tail.then(async()=>{
  try{
   let value:unknown
   switch(message.type){
    case 'load':{
     const adapter=adapters.get(message.modelId)
     if(!adapter)throw new Error('Adapter is not registered for worker inference')
     const controller=new AbortController()
     load={id:message.id,controller}
     workerGlobal.Module={locateFile:path=>new URL(path,new URL('wasm/',runtimeBase)).href}
     try{value=await session.load(message.base,adapter,message.backend,progress=>post({type:'progress',id:message.id,progress}),controller.signal)}
     finally{load=undefined;delete workerGlobal.Module}
     break
    }
    case 'run':value=await session.run(message.values);break
    case 'preflight':value=await session.preflight();break
    case 'dispose':await session.dispose();break
   }
   post({type:'result',id:message.id,value})
  }catch(error){post({type:'error',id:message.id,message:errorMessage(error)})}
 })
}
