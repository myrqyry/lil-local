import {JeverationSession,type JeverationResult} from '@lil-local/jeveration'
import * as ort from 'onnxruntime-web/webgpu'
import type {LocalJeverationFile,JeverationWorkerMessage} from './jeverationLocal'
let active:AbortController|undefined
let used=false
const send=(message:JeverationWorkerMessage,transfer:Transferable[]=[])=>self.postMessage(message,{transfer})
self.onmessage=async({data})=>{
 if(data.kind==='cancel'){active?.abort();return}
 if(data.kind!=='generate'||used)return
 used=true
 const controller=new AbortController()
 active=controller
 let session:JeverationSession|undefined,result:JeverationResult|undefined,error:unknown
 try{
  const files=new Map<string,File>((data.files as LocalJeverationFile[]).map(({path,file})=>[path,file]))
  ort.env.wasm.wasmPaths=data.wasmBase
  ort.env.wasm.numThreads=1
  ort.env.webgpu.powerPreference='high-performance'
  session=new JeverationSession({ort,assets:async(path,signal)=>{
   signal.throwIfAborted()
   const file=files.get(path)
   if(!file)throw Error('Missing local asset: '+path)
   const bytes=new Uint8Array(await file.arrayBuffer())
   signal.throwIfAborted()
   return bytes
  }})
  result=await session.generate(data.prompt,data.seed,{signal:controller.signal,progress:progress=>send({kind:'progress',progress})})
 }catch(e){error=e}
 try{await session?.dispose()}catch(e){send({kind:'done',outcome:'cleanup-error',message:String(e)});return}
 active=undefined
 if(error&&!(error instanceof DOMException&&error.name==='AbortError'))send({kind:'done',outcome:'error',message:String(error)})
 else if(controller.signal.aborted||!result)send({kind:'done',outcome:'cancelled'})
 else send({kind:'done',outcome:'success',result},[result.rgb.buffer as ArrayBuffer,result.codes.buffer as ArrayBuffer])
}
