import {JeverationSession,type JeverationDenseRequest,type JeverationEdit} from '@lil-local/jeveration'
import * as ort from 'onnxruntime-web/webgpu'
import type {LocalJeverationFile,JeverationWorkerMessage,JeverationJobResult} from './jeverationLocal'
import {jeverationDownloadPlan} from '../catalogDownload'
import {readCatalogAsset} from '../modelStorage'
let active:AbortController|undefined
let used=false
const send=(message:JeverationWorkerMessage,transfer:Transferable[]=[])=>self.postMessage(message,{transfer})
self.onmessage=async({data})=>{
 if(data.kind==='cancel'){active?.abort();return}
 if(data.kind!=='generate'||used)return
 used=true
 const controller=new AbortController()
 active=controller
 let session:JeverationSession|undefined,result:JeverationJobResult|undefined,error:unknown
 try{
  const files=new Map<string,File>((data.files as LocalJeverationFile[]).map(({path,file})=>[path,file]))
  ort.env.wasm.wasmPaths=data.wasmBase
  ort.env.wasm.numThreads=1
  ort.env.webgpu.powerPreference='high-performance'
  session=new JeverationSession({ort,assets:async(path,signal)=>{
   signal.throwIfAborted()
   const file=files.get(path)
   const cached=data.cachedBase?jeverationDownloadPlan.assets.find(a=>a.id===path):undefined
   if(!file&&!cached)throw Error('Missing local asset: '+path)
   const bytes=new Uint8Array(file?await file.arrayBuffer():await readCatalogAsset(jeverationDownloadPlan,cached!,signal))
   signal.throwIfAborted()
   return bytes
  }})
  let edit:JeverationEdit|undefined
  let dense:JeverationDenseRequest|undefined
  if(data.edit&&data.dense)throw Error('Conflicting Jeveration modes')
  if(data.edit||data.dense){
   const file=(data.dense??data.edit).image as File
   if(file.size<=0||file.size>16*1024*1024||!['image/png','image/jpeg'].includes(file.type))throw Error('Choose a PNG/JPEG image up to 16 MiB')
   const bitmap=await createImageBitmap(file,{imageOrientation:'none',colorSpaceConversion:'none',premultiplyAlpha:'none'})
   try{
    controller.signal.throwIfAborted()
    const width=bitmap.width,height=bitmap.height
    if(data.dense?width<1||height<1||width>2048||height>2048:width!==512||height!==512)throw Error(data.dense?'Choose an image up to 2048 × 2048':'Choose an exact 512 × 512 image')
    const canvas=new OffscreenCanvas(width,height),ctx=canvas.getContext('2d')
    if(!ctx)throw Error('Image decoding canvas unavailable')
    ctx.drawImage(bitmap,0,0)
    const rgba=ctx.getImageData(0,0,width,height).data,rgb=new Uint8Array(width*height*3)
    for(let i=0;i<width*height;i++){
     if(rgba[4*i+3]!==255)throw Error('Choose an opaque RGB image')
     rgb.set(rgba.subarray(4*i,4*i+3),3*i)
    }
    if(data.dense)dense={task:data.dense.task,rgb,width,height}
    else edit={mode:data.edit.mode,rgb}
   }finally{bitmap.close()}
  }
  const options={signal:controller.signal,progress:(progress:import('@lil-local/jeveration').JeverationProgress)=>send({kind:'progress',progress})}
  result=dense?await session.predictDense(dense,options):await session.generate(data.prompt,data.seed,{...options,edit})
 }catch(e){error=e}
 try{await session?.dispose()}catch(e){send({kind:'done',outcome:'cleanup-error',message:String(e)});return}
 active=undefined
 if(error&&!(error instanceof DOMException&&error.name==='AbortError'))send({kind:'done',outcome:'error',message:String(error)})
 else if(controller.signal.aborted||!result)send({kind:'done',outcome:'cancelled'})
 else send({kind:'done',outcome:'success',result},'values' in result?[result.values.buffer as ArrayBuffer]:[result.rgb.buffer as ArrayBuffer,result.codes.buffer as ArrayBuffer])
}
