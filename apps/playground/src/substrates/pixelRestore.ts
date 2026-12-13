import {pixelize} from './vendor-realpixelart/pipeline.js'

export type PixelSource={width:number;height:number;data:Uint8Array}
export type PixelTarget=[number,number]
export type PixelResult=PixelSource & {warnings:string[];gridSource:string;confidence:number}

function size(width:number,height:number){
 if(!Number.isInteger(width)||!Number.isInteger(height)||width<1||height<1||width>2048||height>2048)
  throw Error('Image must be between 1 × 1 and 2048 × 2048 pixels')
 return width*height
}

export function rgbToRgba(rgb:Uint8Array,width:number,height:number){
 const n=size(width,height)
 if(rgb.length!==n*3)throw Error('Invalid RGB image length')
 const rgba=new Uint8Array(n*4)
 for(let i=0;i<n;i++){rgba.set(rgb.subarray(i*3,i*3+3),i*4);rgba[i*4+3]=255}
 return rgba
}

export function restorePixels(source:PixelSource,target?:PixelTarget):PixelResult{
 const {width,height,data}=source
 if(data.length!==size(width,height)*4)throw Error('Invalid RGBA image length')
 if(target&&(size(...target)>1_000_000||target[0]>width||target[1]>height))
  throw Error('Fixed dimensions must fit the source and one million pixels')
 const out=pixelize({width,height,data,has_alpha:true},target?{target_size:target}:{})
 return {width:out.image.width,height:out.image.height,data:out.image.data,warnings:out.diagnostics.warnings,gridSource:out.grid.source,confidence:out.confidence}
}
