export type Point=readonly [number,number]
export const DEFAULT_POLYGON:readonly Point[]=[[-.7,-.7],[.7,-.7],[.7,.7],[-.7,.7]]
export function rasterize(points:readonly Point[]):Float32Array{
 if(points.length<3||points.length>64||points.some(p=>p.some(x=>!Number.isFinite(x)||Math.abs(x)>1)))throw Error('Choose 3–64 vertices in the shape canvas')
 const out=new Float32Array(4096);let coverage=0
 for(let y=0;y<64;y++)for(let x=0;x<64;x++){
  let hits=0
  for(let sy=0;sy<4;sy++)for(let sx=0;sx<4;sx++){
   const px=(x+(sx+.5)/4)*2/64-1,py=1-(y+(sy+.5)/4)*2/64
   let inside=false
   for(let i=0,j=points.length-1;i<points.length;j=i++){
    const a=points[i]!,b=points[j]!
    if((a[1]>py)!==(b[1]>py)&&px<(b[0]-a[0])*(py-a[1])/(b[1]-a[1])+a[0])inside=!inside
   }
   if(inside)hits++
  }
  out[y*64+x]=hits/16;coverage+=hits/16
 }
 if(coverage<16)throw Error('Shape covers too little area')
 return out
}
const header=new TextEncoder().encode('P5\n64 64\n255\n')
export function encodeMask(mask:Float32Array):Uint8Array<ArrayBuffer>{
 if(mask.length!==4096||!mask.every(x=>Number.isFinite(x)&&x>=0&&x<=1))throw Error('Invalid 64×64 mask')
 const bytes=new Uint8Array(header.length+4096);bytes.set(header);bytes.set(mask.map(x=>Math.round(x*255)),header.length);return bytes
}
export function decodeMask(bytes:Uint8Array):Float32Array{
 if(bytes.length!==header.length+4096||!header.every((x,i)=>x===bytes[i]))throw Error('Expected binary P5 PGM, 64×64, maxval 255')
 const mask=Float32Array.from(bytes.subarray(header.length),x=>x/255)
 if(mask.reduce((a,b)=>a+b,0)<16)throw Error('Mask covers too little area')
 return mask
}
export function decodeResonator(raw:Float32Array):Float32Array{
 if(raw.length!==320||!raw.every(Number.isFinite))throw Error('Invalid neural output')
 const c=new Float32Array(384)
 for(let i=0;i<64;i++){
  const o=i*5,g=1/(1+Math.exp(-raw[o]!)),zr=raw[o+1]!,zi=raw[o+2]!,p=raw[o+3]!,q=raw[o+4]!,mag=Math.hypot(p,q),k=mag>1e-20?Math.tanh(mag)/mag:1
  c.set([g,-2*g*zr,g*(zr*zr+zi*zi),1,-2*p*k,(p*p+q*q)*k*k],i*6)
  const a1=c[i*6+4]!,a2=c[i*6+5]!
  if(!c.subarray(i*6,i*6+6).every(x=>Number.isFinite(x)&&Math.abs(x)<=32)||Math.abs(a2)>=1||1+a1+a2<=1e-8||1-a1+a2<=1e-8)throw Error('Unstable predicted coefficients')
 }
 return c
}
export function renderImpulse(c:Float32Array,rate=48000,duration=2,velocity=.5):Float32Array<ArrayBuffer>{
 if(c.length!==384||!c.every(Number.isFinite)||!Number.isFinite(duration)||duration<=0||duration>10||![44100,48000].includes(rate)||!Number.isFinite(velocity)||velocity<0||velocity>1)throw Error('Invalid impulse parameters')
 const s1=new Float64Array(64),s2=new Float64Array(64),out=new Float32Array(Math.round(rate*duration))
 for(let i=0;i<out.length;i++){
  let sum=0
  for(let branch=0;branch<64;branch+=2){
   let v=i===0?velocity:0
   for(let j=branch;j<branch+2;j++){
    const k=j*6,y=c[k]!*v+s1[j]!
    s1[j]=c[k+1]!*v-c[k+4]!*y+s2[j]!;s2[j]=c[k+2]!*v-c[k+5]!*y
    if(!Number.isFinite(y)||Math.abs(y)>1e6)throw Error('Resonator overflow')
    if(Math.abs(s1[j]!)<1e-25)s1[j]=0;if(Math.abs(s2[j]!)<1e-25)s2[j]=0
    v=y
   }
   sum+=v
  }
  out[i]=Math.max(-1,Math.min(1,sum*.2511886432))
 }
 return out
}
