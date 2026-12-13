import {restorePixels,rgbToRgba,type PixelTarget,type PixelResult} from './pixelRestore'

export type RestoreJob={target?:PixelTarget} & ({file:File}|{rgb:Uint8Array;width:number;height:number})
export type RestoreReply={result:PixelResult}|{error:string}
self.onmessage=async(e:MessageEvent<RestoreJob>)=>{
 try{
  const job=e.data
  let result:PixelResult
  if('file' in job){
   if(job.file.size>16*1024*1024||!['image/png','image/jpeg'].includes(job.file.type))throw Error('Select a PNG or JPEG of at most 16 MiB')
   const bitmap=await createImageBitmap(job.file)
   try{
    if(bitmap.width>2048||bitmap.height>2048)throw Error('Image exceeds 2048 × 2048')
    const canvas=new OffscreenCanvas(bitmap.width,bitmap.height),ctx=canvas.getContext('2d')
    if(!ctx)throw Error('2D canvas unavailable')
    ctx.drawImage(bitmap,0,0)
    const rgba=ctx.getImageData(0,0,bitmap.width,bitmap.height)
    result=restorePixels({width:bitmap.width,height:bitmap.height,data:new Uint8Array(rgba.data)},job.target)
   }finally{bitmap.close()}
  }else result=restorePixels({width:job.width,height:job.height,data:rgbToRgba(job.rgb,job.width,job.height)},job.target)
  self.postMessage({result} satisfies RestoreReply,{transfer:[result.data.buffer as ArrayBuffer]})
 }catch(e){self.postMessage({error:String(e)} satisfies RestoreReply)}
}
