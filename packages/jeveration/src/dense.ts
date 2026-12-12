export type JeverationDenseTask='seg'|'depth'|'normal'
export interface JeverationDenseRequest {task:JeverationDenseTask;rgb:Uint8Array;width:number;height:number}
export interface JeverationDenseResult {
 task:JeverationDenseTask;values:Float32Array;width:number;height:number;channels:1|3
 elapsedMs:number;modelRevision:string;requestedBackend:'webgpu'
}
export const NYU13_CLASSES=Object.freeze(['bed','books','ceiling','chair','floor','furniture','objects','picture','sofa','table','tv','wall','window'] as const)
export function denseSpec(task:JeverationDenseTask){
 switch(task){
 case 'seg':return {channels:13,instruction:'Segment the image: give every pixel one of these classes: '+NYU13_CLASSES.join(', ')+'.'}
 case 'depth':return {channels:1,instruction:'Estimate the depth of every pixel of the image, in meters.'}
 case 'normal':return {channels:3,instruction:'Estimate the surface normal of every pixel of the image.'}
 default:throw Error('Unsupported dense task')
 }
}
function dimensions(w:number,h:number){
 if(!Number.isInteger(w)||!Number.isInteger(h)||w<1||h<1||w>2048||h>2048)throw Error('Dense dimensions must be within 2048 × 2048')
}
const f=Math.fround
function axis(i:number,source:number,dest:number){
 const p=Math.max(0,Math.min(source-1,f(f(f(i+.5)*f(source/dest))-.5))),a=Math.floor(p)
 return [a,Math.min(a+1,source-1),f(p-a)] as const
}
function mix(a:number,b:number,t:number){return f(f(a*f(1-t))+f(b*t))}
function nearestEven(x:number){const n=Math.floor(x),r=x-n;return n+Number(r>.5||(r===.5&&n%2===1))}
export function densePatches(rgb:Uint8Array,w:number,h:number):Float32Array<ArrayBuffer>{
 dimensions(w,h)
 if(!(rgb instanceof Uint8Array)||rgb.length!==w*h*3)throw Error('Invalid dense RGB source')
 const W=768,H=576,resized=new Uint8Array(W*H*3)
 for(let y=0;y<H;y++){
  const [y0,y1,fy]=axis(y,h,H)
  for(let x=0;x<W;x++){
   const [x0,x1,fx]=axis(x,w,W)
   for(let c=0;c<3;c++)resized[(y*W+x)*3+c]=nearestEven(mix(mix(rgb[(y0*w+x0)*3+c],rgb[(y0*w+x1)*3+c],fx),mix(rgb[(y1*w+x0)*3+c],rgb[(y1*w+x1)*3+c],fx),fy))
  }
 }
 const out=new Float32Array(1728*1536);let i=0
 for(let r=0;r<36;r+=2)for(let c=0;c<48;c+=2)
 for(let dy=0;dy<2;dy++)for(let dx=0;dx<2;dx++)
 for(let ch=0;ch<3;ch++)for(let frame=0;frame<2;frame++)
 for(let y=0;y<16;y++)for(let x=0;x<16;x++)
  out[i++]=f(f(resized[((r+dy)*16+y)*W*3+((c+dx)*16+x)*3+ch]/127.5)-1)
 return out
}
export function denseIds(body:number[]):number[]{
 if(!body.length||body.length>146)throw Error('Dense instruction exceeds token budget')
 return [248045,846,198,248053,248054,...body,248046,198,248045,74455,198,248068,271,248069,271]
}
export function densePositions(text:number):BigInt64Array<ArrayBuffer>{
 if(!Number.isInteger(text)||text<15||text>160)throw Error('Invalid dense sequence')
 const prefix=text+432,l=prefix+432
 return BigInt64Array.from({length:3*l},(_,i)=>{
  const axis=Math.floor(i/l),pos=i%l
  if(pos<4)return BigInt(pos)
  if(pos<436){const cell=pos-4;return BigInt(4+(axis===0?0:axis===1?Math.floor(cell/24):cell%24))}
  if(pos<prefix)return BigInt(28+pos-436)
  const cell=pos-prefix;return BigInt(axis===0?24+text:4+(axis===1?Math.floor(cell/24):cell%24))
 })
}
export function assembleDense(windows:Float32Array,c:number,w:number,h:number):Float32Array<ArrayBuffer>{
 dimensions(w,h)
 if(![1,3,13].includes(c)||windows.length!==432*256*c||!windows.every(Number.isFinite))throw Error('Invalid dense windows')
 const PW=200,PH=152,num=new Float32Array(PW*PH*c),den=new Float32Array(PW*PH)
 const tent=Array.from({length:16},(_,i)=>1-Math.abs(i+.5-8)/8)
 for(let r=0;r<18;r++)for(let col=0;col<24;col++)for(let y=0;y<16;y++)for(let x=0;x<16;x++){
  const weight=tent[y]*tent[x],p=(r*8+y)*PW+col*8+x
  den[p]+=weight
  for(let ch=0;ch<c;ch++)num[p*c+ch]+=f(windows[(((r*24+col)*16+y)*16+x)*c+ch]*weight)
 }
 const lattice=new Float32Array(144*192*c)
 for(let y=0;y<144;y++)for(let x=0;x<192;x++){
  const p=(y+4)*PW+x+4
  for(let ch=0;ch<c;ch++)lattice[(y*192+x)*c+ch]=num[p*c+ch]/den[p]
 }
 const raw=new Float32Array(w*h*c)
 for(let y=0;y<h;y++){
  const [y0,y1,fy]=axis(y,144,h)
  for(let x=0;x<w;x++){
   const [x0,x1,fx]=axis(x,192,w)
   for(let ch=0;ch<c;ch++)raw[(ch*h+y)*w+x]=mix(mix(lattice[(y0*192+x0)*c+ch],lattice[(y0*192+x1)*c+ch],fx),mix(lattice[(y1*192+x0)*c+ch],lattice[(y1*192+x1)*c+ch],fx),fy)
  }
 }
 return raw
}
export function convertDense(task:JeverationDenseTask,raw:Float32Array,w:number,h:number):Float32Array<ArrayBuffer>{
 dimensions(w,h);const c=denseSpec(task).channels,n=w*h
 if(raw.length!==n*c||!raw.every(Number.isFinite))throw Error('Invalid raw dense map')
 const out=new Float32Array(n*(task==='normal'?3:1))
 for(let i=0;i<n;i++){
  if(task==='seg'){let best=0;for(let ch=1;ch<c;ch++)if(raw[ch*n+i]>raw[best*n+i])best=ch;out[i]=best}
  else if(task==='depth')out[i]=Math.exp(Math.max(-5,Math.min(5,raw[i])))
  else{const x=raw[i],y=raw[n+i],z=raw[2*n+i],d=Math.max(Math.hypot(x,y,z),1e-12);out.set([x/d,y/d,z/d],3*i)}
 }
 return out
}
