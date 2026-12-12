import type {JeverationDenseResult} from '@lil-local/jeveration'
export const densePalette=[[230,159,0],[204,121,167],[240,228,186],[213,94,0],[166,118,82],[86,180,233],[0,158,115],[240,200,60],[180,70,110],[120,90,200],[40,40,40],[200,205,215],[110,200,230]] as const
function validate(m:JeverationDenseResult){
 if(!['seg','depth','normal'].includes(m.task)||!Number.isInteger(m.width)||!Number.isInteger(m.height)||m.width<1||m.height<1||m.width>2048||m.height>2048||m.channels!==(m.task==='normal'?3:1)||m.values.length!==m.width*m.height*m.channels)throw Error('Invalid dense map')
 let lo=Infinity,hi=-Infinity
 for(const v of m.values){
  if(!Number.isFinite(v)||(m.task==='seg'&&(!Number.isInteger(v)||v<0||v>12))||(m.task==='depth'&&v<=0))throw Error('Invalid dense value')
  lo=Math.min(lo,v);hi=Math.max(hi,v)
 }
 return {lo,hi}
}
export function densePreview(m:JeverationDenseResult){
 const {lo,hi}=validate(m),scale=Math.max(m.width,m.height)
 const w=Math.max(1,Math.round(512*m.width/scale)),h=Math.max(1,Math.round(512*m.height/scale))
 const ox=Math.floor((512-w)/2),oy=Math.floor((512-h)/2),rgb=new Uint8Array(512*512*3)
 for(let y=0;y<h;y++)for(let x=0;x<w;x++){
  const sx=Math.min(m.width-1,Math.floor((x+.5)*m.width/w)),sy=Math.min(m.height-1,Math.floor((y+.5)*m.height/h))
  const src=sy*m.width+sx,dst=((oy+y)*512+ox+x)*3
  if(m.task==='seg')rgb.set(densePalette[m.values[src]],dst)
  else if(m.task==='depth'){const v=hi-lo>1e-6?Math.round(255*(hi-m.values[src])/(hi-lo)):0;rgb.fill(v,dst,dst+3)}
  else for(let c=0;c<3;c++)rgb[dst+c]=Math.round((Math.max(-1,Math.min(1,m.values[src*3+c]))+1)*127.5)
 }
 return rgb
}
// Self-describing little-endian Float32 C-order NumPy v1.0 data. No pickle.
export function denseNpy(m:JeverationDenseResult):Uint8Array<ArrayBuffer>{
 validate(m)
 const shape=m.channels===3?`(${m.height}, ${m.width}, 3)`:`(${m.height}, ${m.width})`
 const dict=`{'descr': '<f4', 'fortran_order': False, 'shape': ${shape}, }`
 const header=new TextEncoder().encode(dict+' '.repeat((64-(10+dict.length+1)%64)%64)+'\n')
 const out=new Uint8Array(10+header.length+m.values.length*4),view=new DataView(out.buffer)
 out.set([147,78,85,77,80,89,1,0]);view.setUint16(8,header.length,true);out.set(header,10)
 for(let i=0;i<m.values.length;i++)view.setFloat32(10+header.length+4*i,m.values[i],true)
 return out
}
