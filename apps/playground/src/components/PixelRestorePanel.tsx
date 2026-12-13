import {useEffect,useRef,useState} from 'react'
import type {JeverationResult} from '@lil-local/jeveration'
import type {PixelResult,PixelTarget} from '../substrates/pixelRestore'
import type {RestoreJob,RestoreReply} from '../substrates/pixelRestore.worker'

export function PixelRestorePanel({generated,disabled}:{generated?:JeverationResult;disabled:boolean}){
 const [file,setFile]=useState<File|null>(null)
 const [fixed,setFixed]=useState(false),[width,setWidth]=useState('48'),[height,setHeight]=useState('48')
 const [busy,setBusy]=useState(false),[error,setError]=useState('')
 const [output,setOutput]=useState<{result:PixelResult;label:string}|null>(null)
 const worker=useRef<Worker|null>(null),canvas=useRef<HTMLCanvasElement>(null)
 useEffect(()=>()=>{worker.current?.terminate();worker.current=null},[])
 useEffect(()=>{
  if(!output||!canvas.current)return
  const ctx=canvas.current.getContext('2d')
  if(!ctx)return
  const {width,height,data}=output.result
  ctx.putImageData(new ImageData(new Uint8ClampedArray(data),width,height),0,0)
 },[output])
 function cancel(){worker.current?.terminate();worker.current=null;setBusy(false)}
 const validTarget=!fixed||([width,height].every(v=>/^\d+$/.test(v)&&Number(v)>=1&&Number(v)<=2048)&&Number(width)*Number(height)<=1_000_000)
 function start(which:'generated'|'file'){
  if(worker.current||disabled||!validTarget)return
  const target:PixelTarget|undefined=fixed?[Number(width),Number(height)]:undefined
  const job:RestoreJob|null=which==='file'?(file?{file,target}:null):generated?{rgb:generated.rgb,width:generated.width,height:generated.height,target}:null
  if(!job)return
  const label=which==='file'?file!.name:'Jeveration seed '+generated!.seed
  setError('');setBusy(true);setOutput(null)
  try{
   const w=new Worker(new URL('../substrates/pixelRestore.worker.ts',import.meta.url),{type:'module'})
   worker.current=w
   const finish=(reply:RestoreReply)=>{
    if(worker.current!==w)return
    w.terminate();worker.current=null;setBusy(false)
    if('error' in reply)setError(reply.error)
    else setOutput({result:reply.result,label})
   }
   w.onmessage=(e:MessageEvent<RestoreReply>)=>finish(e.data)
   w.onerror=e=>finish({error:e.message||'Pixel restoration worker failed'})
   w.onmessageerror=()=>finish({error:'Pixel restoration reply could not be decoded'})
   w.postMessage(job)
  }catch(e){cancel();setError(String(e))}
 }
 function save(){
  canvas.current?.toBlob(blob=>{
   if(!blob)return
   const url=URL.createObjectURL(blob),a=document.createElement('a')
   a.href=url;a.download='restored-pixel-art.png';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)
  },'image/png')
 }
 return <section className="rounded-xl border border-outline-variant bg-surface-container p-4 space-y-3">
  <h3 className="font-semibold">Pixel art restoration</h3>
  <p className="text-xs text-on-surface-variant">Optional local Real-PixelArt grid recovery. Original generation and numerical maps remain unchanged. Still PNG/JPEG only (animated PNG uses its first frame). Automatic grids are heuristic; fixed size is a new sampling grid.</p>
  <label className="block text-sm">Restore an existing image<input aria-label="Pixel restoration source" type="file" accept="image/png,image/jpeg" className="block w-full mt-1" disabled={busy||disabled} onChange={e=>setFile(e.target.files?.[0]??null)}/></label>
  <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={fixed} disabled={busy||disabled} onChange={e=>setFixed(e.target.checked)}/>Fixed pixel dimensions</label>
  {fixed&&<div className="flex flex-wrap gap-2">{[['Width',width,setWidth],['Height',height,setHeight]].map(([name,value,set])=><label key={String(name)} className="text-sm">{String(name)}<input aria-label={'Pixel '+name} className="block w-24 rounded border border-outline-variant p-1" type="number" min={1} max={2048} value={String(value)} disabled={busy||disabled} onChange={e=>(set as (s:string)=>void)(e.target.value)}/></label>)}</div>}
  <div className="flex flex-wrap gap-2">
   <button className="rounded-lg border border-outline px-3 py-2 disabled:opacity-50" disabled={!file||busy||disabled||!validTarget} onClick={()=>start('file')}>Restore uploaded image</button>
   {generated&&<button className="rounded-lg border border-outline px-3 py-2 disabled:opacity-50" disabled={busy||disabled||!validTarget} onClick={()=>start('generated')}>Restore generated image</button>}
   {busy&&<button className="rounded-lg border border-outline px-3 py-2" onClick={cancel}>Cancel restoration</button>}
  </div>
  {busy&&<p role="status">Restoring on this device…</p>}
  {error&&<p role="alert" className="text-error text-sm">{error}</p>}
  {output&&<div className="space-y-2">
   <p data-testid="pixel-restore-result" className="text-sm">{output.label} · {output.result.width} × {output.result.height} · {output.result.gridSource}</p>
   <canvas aria-label="Restored pixel art" ref={canvas} width={output.result.width} height={output.result.height} style={{imageRendering:'pixelated',width:'auto',maxWidth:'100%',height:'auto'}} className="border border-outline-variant"/>
   {output.result.warnings.map((warning,i)=><p key={i} className="text-xs text-on-surface-variant">{warning}</p>)}
   <button className="rounded-lg border border-outline px-3 py-2" onClick={save}>Save restored PNG</button>
  </div>}
 </section>
}
