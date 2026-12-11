import {JeverationSession,type JeverationResult,type JeverationEdit} from '@lil-local/jeveration'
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
  let edit:JeverationEdit|undefined
  if(data.edit){
   const file=data.edit.image as File
   if(file.size<=0||file.size>16*1024*1024||!['image/png','image/jpeg'].includes(file.type))throw Error('Choose a PNG/JPEG image up to 16 MiB')
   const bitmap=await createImageBitmap(file,{imageOrientation:'none',colorSpaceConversion:'none',premultiplyAlpha:'none'})
   try{
    controller.signal.throwIfAborted()
    if(bitmap.width!==512||bitmap.height!==512)throw Error('Choose an exact 512 × 512 image')
    const canvas=new OffscreenCanvas(512,512),ctx=canvas.getContext('2d')
    if(!ctx)throw Error('Image decoding canvas unavailable')
    ctx.drawImage(bitmap,0,0)
    const rgba=ctx.getImageData(0,0,512,512).data,rgb=new Uint8Array(512*512*3)
    for(let i=0;i<512*512;i++){
     if(rgba[4*i+3]!==255)throw Error('Choose an opaque RGB image')
     rgb.set(rgba.subarray(4*i,4*i+3),3*i)
    }
    edit={mode:data.edit.mode,rgb}
   }finally{bitmap.close()}
  }
  result=await session.generate(data.prompt,data.seed,{edit,signal:controller.signal,progress:progress=>send({kind:'progress',progress})})
 }catch(e){error=e}
 try{await session?.dispose()}catch(e){send({kind:'done',outcome:'cleanup-error',message:String(e)});return}
 active=undefined
 if(error&&!(error instanceof DOMException&&error.name==='AbortError'))send({kind:'done',outcome:'error',message:String(error)})
 else if(controller.signal.aborted||!result)send({kind:'done',outcome:'cancelled'})
 else send({kind:'done',outcome:'success',result},[result.rgb.buffer as ArrayBuffer,result.codes.buffer as ArrayBuffer])
}
