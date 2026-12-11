import {useEffect,useRef,useState} from 'react'
import {JEVERATION_MODEL_BYTES,JEVERATION_MODEL_ID,JEVERATION_MODEL_REVISION,type JeverationResult} from '@lil-local/jeveration'
import {selectJeverationFiles,runJeverationJob,type LocalJeverationFile} from '../substrates/jeverationLocal'

const defaultPrompt='a small red cabin beside a turquoise lake, mountains and pine trees, digital illustration'
export function JeverationPanel(_props:{initialPreset?:string}){
 const [files,setFiles]=useState<LocalJeverationFile[]>([])
 const [prompt,setPrompt]=useState(defaultPrompt),[seed,setSeed]=useState('42')
 const [busy,setBusy]=useState(false),[cancelling,setCancelling]=useState(false)
 const [status,setStatus]=useState('Choose the pinned model directory.')
 const [error,setError]=useState(''),[completed,setCompleted]=useState(0)
 const [result,setResult]=useState<JeverationResult|null>(null)
 const active=useRef<AbortController|null>(null),generation=useRef(0),canvas=useRef<HTMLCanvasElement>(null)
 useEffect(()=>()=>{generation.current++;active.current?.abort()},[])
 useEffect(()=>{
  if(!result||!canvas.current)return
  const context=canvas.current.getContext('2d')
  if(!context)return
  const image=context.createImageData(512,512)
  for(let i=0;i<512*512;i++){image.data[i*4]=result.rgb[i*3];image.data[i*4+1]=result.rgb[i*3+1];image.data[i*4+2]=result.rgb[i*3+2];image.data[i*4+3]=255}
  context.putImageData(image,0,0)
 },[result])
 function choose(list:FileList|null){
  if(busy)return
  setFiles([]);setError('')
  if(!list?.length){setStatus('Choose the pinned model directory.');return}
  try{setFiles(selectJeverationFiles(Array.from(list)));setStatus('35 files selected · hashes checked during generation')}
  catch(e){setStatus('Model folder incomplete');setError(String(e))}
 }
 async function generate(){
  if(active.current||!files.length||!prompt.trim()||!/^\d+$/.test(seed)||Number(seed)>0xffffffff)return
  const id=++generation.current,controller=new AbortController()
  active.current=controller;setBusy(true);setCancelling(false);setError('');setCompleted(0);setStatus('Waiting for exclusive workspace admission…')
  try{
   const output=await runJeverationJob({files,prompt,seed:Number(seed),wasmBase:new URL(import.meta.env.BASE_URL+'jeveration-ort/',location.href).href,signal:controller.signal,progress:p=>{
    if(id!==generation.current||controller.signal.aborted)return
    if(p.phase==='released')setCompleted(n=>n+1)
    setStatus(p.phase+' · '+p.graph)
   }})
   if(id!==generation.current)return
   setResult(output);setStatus('Image ready · local WebGPU requested')
  }catch(e){
   if(id!==generation.current)return
   if((e as Error).name==='AbortError')setStatus('Cancelled · worker retired')
   else {setError(String(e));setStatus('Generation failed')}
  }finally{
   if(active.current===controller)active.current=null
   if(id===generation.current){setBusy(false);setCancelling(false)}
  }
 }
 function cancel(){if(active.current){setCancelling(true);setStatus('Cancelling · waiting for graph retirement…');active.current.abort()}}
 function save(){canvas.current?.toBlob(blob=>{if(!blob)return;const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download='jeveration-'+result?.seed+'.png';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)},'image/png')}
 return <div className="space-y-4">
  <header><h2 className="font-semibold text-lg">Jeveration · Local image generation</h2><p className="text-sm text-on-surface-variant">Single-pass text-to-image, 512 × 512. Sequential ONNX graphs in a dedicated worker; no remote inference. Hardware WebGPU with shader-f16 required.</p></header>
  <div className="rounded-xl border border-outline-variant bg-surface-container p-4 space-y-2">
   <label className="block text-sm font-medium">Local model directory <input aria-label="Jeveration model directory" type="file" {...{webkitdirectory:''}} multiple disabled={busy} onChange={e=>choose(e.target.files)} className="block w-full mt-2 text-sm"/></label>
   <p className="text-xs text-on-surface-variant">35 pinned files · {(JEVERATION_MODEL_BYTES/1e9).toFixed(2)} GB. Select the folder containing assets, backbone_int8 and tokenizer. <a className="underline" href={'https://huggingface.co/'+JEVERATION_MODEL_ID+'/tree/'+JEVERATION_MODEL_REVISION} target="_blank" rel="noreferrer">Model files</a></p>
  </div>
  <div className="grid gap-4 md:grid-cols-2">
   <div className="space-y-3">
    <label className="block text-sm font-medium">Prompt<textarea aria-label="Jeveration prompt" className="block w-full mt-1 rounded-lg bg-surface-container border border-outline-variant p-3 resize-y" rows={5} maxLength={8192} value={prompt} disabled={busy} onChange={e=>setPrompt(e.target.value)}/></label>
    <label className="block text-sm">Seed<input aria-label="Jeveration seed" className="block w-full rounded-lg bg-surface-container border border-outline-variant p-2" type="number" min={0} max={4294967295} step={1} value={seed} disabled={busy} onChange={e=>setSeed(e.target.value)}/></label>
    <div className="flex flex-wrap gap-2">
     <button className="rounded-lg bg-primary text-on-primary px-4 py-2 disabled:opacity-50" disabled={busy||!files.length||!prompt.trim()||!/^\d+$/.test(seed)||Number(seed)>0xffffffff} onClick={()=>void generate()}>Generate image locally</button>
     {busy&&<button className="rounded-lg border border-outline px-4 py-2" disabled={cancelling} onClick={cancel}>Cancel generation</button>}
    </div>
    <progress aria-label="Graph progress" className="w-full" max={13} value={completed}/>
    <p role="status" data-testid="jeveration-status" className="text-sm break-words">{status}</p>
    {error&&<p role="alert" className="text-sm text-error break-words">{error}</p>}
   </div>
   <div className="space-y-2">
    {result?<><canvas ref={canvas} width={512} height={512} aria-label="Generated Jeveration image" className="w-full rounded-xl border border-outline-variant"/>
     <p className="text-xs text-on-surface-variant">Last successful image · seed {result.seed} · {(result.elapsedMs/1000).toFixed(2)} s · 512 × 512</p>
     <button className="rounded-lg border border-outline px-3 py-2" onClick={save}>Save PNG</button></>:<div className="aspect-square rounded-xl border border-outline-variant bg-surface-container grid place-items-center text-sm text-on-surface-variant">Generated image preview</div>}
   </div>
  </div>
 </div>
}
