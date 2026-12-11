export type JeverationEditMode='hed'|'depth'|'colorize'|'style'
export interface JeverationEdit {mode:JeverationEditMode;rgb:Uint8Array}
export function editTexts(mode:JeverationEditMode,caption:string){
 if(mode==='colorize')return {instruction:'Colorize this black-and-white photo.',decoderText:'Colorize this black-and-white photo.',task:3}
 if(!caption.trim()||caption.length>8192)throw Error('Enter a nonempty caption or style instruction')
 switch(mode){
 case 'hed':return {instruction:'Generate an image that follows this soft edge map. '+caption,decoderText:caption,task:1}
 case 'depth':return {instruction:'Generate an image with this depth map. '+caption,decoderText:caption,task:2}
 case 'style':return {instruction:'Edit the image: '+caption,decoderText:caption,task:4}
 default:throw Error('Unsupported conditional mode')
 }
}
export function conditionRgb(rgb:Uint8Array,mode:JeverationEditMode):Uint8Array<ArrayBuffer>{
 if(!(rgb instanceof Uint8Array)||rgb.length!==512*512*3)throw Error('Expected 512 × 512 RGB')
 const out=new Uint8Array(rgb)
 if(mode==='colorize')for(let i=0;i<out.length;i+=3){
  const y=(19595*out[i]+38470*out[i+1]+7471*out[i+2]+32768)>>>16
  out[i]=out[i+1]=out[i+2]=y
 }
 return out
}
export function patchifyRgb(rgb:Uint8Array):Float32Array<ArrayBuffer>{
 if(rgb.length!==512*512*3)throw Error('Expected 512 × 512 RGB')
 const out=new Float32Array(1024*1536);let i=0
 for(let r=0;r<32;r+=2)for(let c=0;c<32;c+=2)
 for(let dy=0;dy<2;dy++)for(let dx=0;dx<2;dx++)
 for(let channel=0;channel<3;channel++)for(let frame=0;frame<2;frame++)
 for(let y=0;y<16;y++)for(let x=0;x<16;x++)
  out[i++]=Math.fround(Math.fround(rgb[((r+dy)*16+y)*512*3+((c+dx)*16+x)*3+channel]/127.5)-1)
 return out
}
export function sourceIds(body:number[]):number[]{
 if(!body.length||body.length>114)throw Error('Instruction exceeds 114-token conditional budget')
 return [248045,846,198,248053,248054,...body,248046,198,248045,74455,198,248068,271,248069,271]
}
export function sourcePositions(length:number):BigInt64Array<ArrayBuffer>{
 if(!Number.isInteger(length)||length<399||length>512)throw Error('Invalid conditional sequence length')
 return BigInt64Array.from({length:3*length},(_,i)=>{
  const axis=Math.floor(i/length),pos=i%length
  if(pos<4)return BigInt(pos)
  if(pos<260){const cell=pos-4;return BigInt(4+(axis===0?0:axis===1?Math.floor(cell/16):cell%16))}
  return BigInt(20+pos-260)
 })
}
