import {useEffect,useRef,useState,type PointerEvent} from 'react'
import {DEFAULT_POLYGON,rasterize,encodeMask,decodeMask,type Point} from '../substrates/neuralResonator'
import AudioOutput from './AudioOutput'
const fields=[['Density',1,0,2],['Stiffness',.5,0,1],['Poisson ratio',.5,-.5,1.5],['Damping alpha',.5,-.5,1.5],['Damping beta',.5,-.5,1.5]] as const
export function NeuralResonatorPanel(_props:{initialPreset?:string}){
 const [files,setFiles]=useState<[File|null,File|null]>([null,null])
 const [points,setPoints]=useState<readonly Point[]>(DEFAULT_POLYGON)
 const [hit,setHit]=useState<Point>([0,0])
 const [pickHit,setPickHit]=useState(false)
 const [mask,setMask]=useState<Float32Array|null>(null)
 const [material,setMaterial]=useState<number[]>(fields.map(f=>f[1]))
 const [busy,setBusy]=useState(false),[ready,setReady]=useState(false)
 const [status,setStatus]=useState('Choose the local converted model pair.')
 const [result,setResult]=useState<{samples:Float32Array;energy:number}|null>(null)
 const worker=useRef<Worker|null>(null),generation=useRef(0),drag=useRef<number|null>(null)
 useEffect(()=>()=>{generation.current++;worker.current?.terminate();worker.current=null},[])
 const invalidate=()=>setResult(null)
 const editFile=(index:number,f:File|null)=>{generation.current++;worker.current?.terminate();worker.current=null;setReady(false);setBusy(false);invalidate();setFiles(old=>index===0?[f,old[1]]:[old[0],f]);setStatus('Load the selected model pair.')}
 const load=async()=>{
  if(!files[0]||!files[1]||busy)return
  const request=++generation.current;worker.current?.terminate();setBusy(true);setReady(false);invalidate();setStatus('Verifying local weights and loading WASM…')
  try{
   if(files.some(f=>!f||f.size>40*1024*1024))throw Error('Unexpected file size')
   const [encoder,decoder]=await Promise.all([files[0].arrayBuffer(),files[1].arrayBuffer()])
   if(request!==generation.current)return
   const w=new Worker(new URL('../substrates/neuralResonator.worker.ts',import.meta.url),{type:'module'})
   worker.current=w
   w.onmessage=({data})=>{
    if(request!==generation.current)return
    setBusy(false)
    if(data.kind==='loaded'){setReady(true);setStatus('Ready · local WASM')}
    else if(data.kind==='predicted'){setResult({samples:data.samples,energy:data.energy});setStatus('Ready · 32 neural resonators')}
    else if(data.kind==='error'){setStatus(data.message);setResult(null)}
   }
   w.onerror=e=>{if(request===generation.current){setBusy(false);setReady(false);setStatus(e.message||'Inference worker failed')}}
   w.postMessage({kind:'load',encoder,decoder,wasmBase:new URL(import.meta.env.BASE_URL+'resonator-ort/',location.href).href},[encoder,decoder])
  }catch(e){if(request===generation.current){setBusy(false);setStatus(String(e))}}
 }
 const point=(e:PointerEvent<SVGSVGElement>):Point=>{const r=e.currentTarget.getBoundingClientRect();return [Math.max(-1,Math.min(1,(e.clientX-r.left)*2/r.width-1)),Math.max(-1,Math.min(1,1-(e.clientY-r.top)*2/r.height))]}
 const draw=(e:PointerEvent<SVGSVGElement>)=>{
  if(busy)return;const p=point(e);invalidate()
  if(pickHit){setHit(p);return}
  setMask(null);const i=points.findIndex(v=>Math.hypot(v[0]-p[0],v[1]-p[1])<.08)
  if(i>=0){if(e.button===2)setPoints(old=>old.filter((_,j)=>j!==i));else drag.current=i}
  else if(e.button===0&&points.length<64){drag.current=points.length;setPoints(old=>[...old,p])}
  e.currentTarget.setPointerCapture(e.pointerId)
 }
 const predict=()=>{
  if(!ready||busy||!worker.current)return
  try{setBusy(true);invalidate();setStatus('Predicting object resonance…');worker.current.postMessage({kind:'predict',mask:mask??rasterize(points),controls:[(hit[0]+1)/2,(1-hit[1])/2,...material]})}catch(e){setBusy(false);setStatus(String(e))}
 }
 const exportMask=()=>{try{const blob=new Blob([encodeMask(mask??rasterize(points))],{type:'image/x-portable-graymap'});const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download='resonator.pgm';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}catch(e){setStatus(String(e))}}
 const importMask=async(f:File|null)=>{if(!f)return;try{if(f.size>4200)throw Error('Mask must be 64×64 PGM');setMask(decodeMask(new Uint8Array(await f.arrayBuffer())));invalidate()}catch(e){setStatus(String(e))}}
 return <div className="space-y-4">
  <div><h2 className="font-semibold text-lg">Neural Resonator</h2><p className="text-sm text-on-surface-variant">Draw an object, choose material and strike position, then generate its audible impulse response. Local models, no upload.</p></div>
  <div className="grid gap-2 sm:grid-cols-2">
   <label className="text-sm">Encoder ONNX<input aria-label="Encoder ONNX" type="file" accept=".onnx" onChange={e=>editFile(0,e.target.files?.[0]??null)} /></label>
   <label className="text-sm">Decoder ONNX<input aria-label="Decoder ONNX" type="file" accept=".onnx" onChange={e=>editFile(1,e.target.files?.[0]??null)} /></label>
  </div>
  <button className="rounded-lg bg-primary text-on-primary px-3 py-2" disabled={busy||!files[0]||!files[1]} onClick={()=>void load()}>Load local models · WASM</button>
  <div className="grid gap-4 sm:grid-cols-2">
   <div className="space-y-2">
    <svg aria-label="Polygon and strike canvas" viewBox="-1 -1 2 2" className="w-full aspect-square rounded-xl border border-outline-variant bg-surface-container touch-none" onContextMenu={e=>e.preventDefault()} onPointerDown={draw} onPointerMove={e=>{if(busy||drag.current===null)return;const i=drag.current,p=point(e);setPoints(old=>old.map((v,j)=>i===j?p:v));invalidate()}} onPointerUp={()=>drag.current=null} onPointerCancel={()=>drag.current=null}>
     {mask?<g>{Array.from(mask,(v,i)=>v>.05?<rect key={i} x={(i%64)/32-1} y={Math.floor(i/64)/32-1} width={1/32} height={1/32} fill="currentColor" opacity={v*.5}/>:null)}</g>:<><polygon points={points.map(p=>p[0]+','+-p[1]).join(' ')} fill="currentColor" fillOpacity=".15" stroke="currentColor" strokeWidth=".012"/>{points.map((p,i)=><circle key={i} cx={p[0]} cy={-p[1]} r=".035" fill="currentColor"/>)}</>}
     <circle cx={hit[0]} cy={-hit[1]} r=".065" stroke="#eaa65e" strokeWidth=".018" fill="none"/><circle cx={hit[0]} cy={-hit[1]} r=".018" fill="#eaa65e"/>
    </svg>
    <div className="flex flex-wrap gap-2 text-sm">
     <button disabled={busy} onClick={()=>setPickHit(v=>!v)}>{pickHit?'Strike position mode':'Vertex edit mode'}</button>
     <button disabled={busy} onClick={()=>{setPoints([]);setMask(null);invalidate()}}>Clear vertices</button>
     <button disabled={busy} onClick={()=>{setPoints(DEFAULT_POLYGON);setMask(null);invalidate()}}>Reset shape</button>
     <button disabled={busy} onClick={exportMask}>Export PGM</button>
    </div>
    <label className="text-xs">Import segmentation mask (64×64 PGM)<input type="file" accept=".pgm" disabled={busy} onChange={e=>void importMask(e.target.files?.[0]??null)} /></label>
    <p className="text-xs text-on-surface-variant">Click to add, drag to move, right-click to remove. Switch modes to move the strike marker.</p>
   </div>
   <div className="space-y-3">{fields.map(([label,,min,max],i)=><label key={label} className="block text-sm">{label} · {material[i]?.toFixed(2)}<input className="w-full" type="range" min={min} max={max} step=".01" value={material[i]} disabled={busy} onChange={e=>{setMaterial(old=>old.map((v,j)=>j===i?Number(e.target.value):v));invalidate()}} /></label>)}
    <button disabled={!ready||busy} className="rounded-lg bg-primary text-on-primary px-3 py-2" onClick={predict}>Predict & generate strike</button>
    <p data-testid="resonator-status" className="text-sm">{status}</p>
   </div>
  </div>
  {result&&<div data-testid="resonator-output"><p className="text-sm">Impulse energy: {result.energy.toPrecision(5)}</p><AudioOutput samples={result.samples} sampleRate={48000} label="Generated object strike · 2 seconds"/></div>}
 </div>
}
