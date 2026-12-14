import {useEffect,useRef,useState} from 'react'
import {jeverationDownloadPlan} from '../catalogDownload'
import {catalogDownloadStatus} from '../modelStorage'
import {JEVERATION_MODEL_BYTES,JEVERATION_MODEL_ID,JEVERATION_MODEL_REVISION,NYU13_CLASSES,type JeverationDenseTask,type JeverationEditMode} from '@lil-local/jeveration'
import {selectJeverationFiles,selectJeverationBundle,selectConditionalFiles,selectDenseFiles,runJeverationJob,type LocalJeverationFile,type ConditionalPart,type DensePart,type JeverationJobResult} from '../substrates/jeverationLocal'

import {PixelRestorePanel} from './PixelRestorePanel'
import {densePreview,denseNpy,densePalette} from '../substrates/jeverationDenseView'

type Mode='text'|JeverationEditMode|'analyze_seg'|'analyze_depth'|'analyze_normal'
const modeGroup=(mode:Mode)=>mode==='text'?'text':mode.startsWith('analyze_')?'analysis':'edit'
const defaultPrompt='a small red cabin beside a turquoise lake, mountains and pine trees, digital illustration'
export function JeverationPanel(_props:{initialPreset?:string}){
 const [cachedBase,setCachedBase]=useState(false)
 useEffect(()=>{let live=true;const refresh=()=>{void catalogDownloadStatus(jeverationDownloadPlan).then(s=>{if(live)setCachedBase(s.complete)}).catch(()=>{if(live)setCachedBase(false)})};refresh();window.addEventListener('lil-catalog-storage-change',refresh);return()=>{live=false;window.removeEventListener('lil-catalog-storage-change',refresh)}},[])
 const [files,setFiles]=useState<LocalJeverationFile[]>([])
 const [bundled,setBundled]=useState(false)
 const [mode,setMode]=useState<Mode>('text')
 const [conditional,setConditional]=useState<Record<ConditionalPart,LocalJeverationFile[]>>({backbone:[],vision:[],decoder:[]})
 const [denseFiles,setDenseFiles]=useState<Record<DensePart,LocalJeverationFile[]>>({backbone:[],heads:[]})
 const [source,setSource]=useState<File|null>(null)
 const task=mode.startsWith('analyze_')?mode.slice(8) as JeverationDenseTask:undefined
 const editing=mode!=='text'&&!task,ready=(files.length>0||(!bundled&&cachedBase))&&(task?!!source&&conditional.vision.length>0&&Object.values(denseFiles).every(a=>a.length>0):!editing||(!!source&&Object.values(conditional).every(a=>a.length>0)))
 const [prompt,setPrompt]=useState(defaultPrompt),[seed,setSeed]=useState('42')
 const [busy,setBusy]=useState(false),[cancelling,setCancelling]=useState(false)
 const [status,setStatus]=useState('Choose the pinned model directory.')
 const [error,setError]=useState(''),[completed,setCompleted]=useState(0)
 const [result,setResult]=useState<JeverationJobResult|null>(null)
 const active=useRef<AbortController|null>(null),generation=useRef(0),canvas=useRef<HTMLCanvasElement>(null)
 useEffect(()=>()=>{generation.current++;active.current?.abort()},[])
 useEffect(()=>{
  if(!result||!canvas.current)return
  const context=canvas.current.getContext('2d')
  if(!context)return
  const image=context.createImageData(512,512)
  const rgb='values' in result?densePreview(result):result.rgb
  for(let i=0;i<512*512;i++){image.data[i*4]=rgb[i*3];image.data[i*4+1]=rgb[i*3+1];image.data[i*4+2]=rgb[i*3+2];image.data[i*4+3]=255}
  context.putImageData(image,0,0)
 },[result])
 function choose(list:FileList|null){
  if(busy)return
  setFiles([]);setError('')
  if(!list?.length){setStatus('Choose the pinned model directory.');return}
  try{setFiles(selectJeverationFiles(Array.from(list)));setStatus('35 files selected · hashes checked during generation')}
  catch(e){setStatus('Model folder incomplete');setError(String(e))}
 }
 function chooseBundle(list:FileList|null){
  if(busy)return
  setError('');setFiles([]);setConditional({backbone:[],vision:[],decoder:[]});setDenseFiles({backbone:[],heads:[]})
  if(!list?.length){setStatus('Choose the complete model bundle.');return}
  try{
   const b=selectJeverationBundle(Array.from(list));setFiles(b.base);setConditional(b.conditional);setDenseFiles(b.dense)
   setStatus('74 files selected · all eight modes available · hashes checked during inference')
  }catch(e){setStatus('Model bundle incomplete');setError(String(e))}
 }
 function switchLayout(useBundle:boolean){
  setBundled(useBundle);setFiles([]);setConditional({backbone:[],vision:[],decoder:[]});setDenseFiles({backbone:[],heads:[]})
  setError('');setStatus(useBundle?'Choose the complete model bundle.':'Choose the pinned model directory.')
 }
 function chooseConditional(part:ConditionalPart,list:FileList|null){
  if(busy)return
  setError('')
  try{
   const selected=list?.length?selectConditionalFiles(part,Array.from(list)):[]
   setConditional(c=>({...c,[part]:selected}))
   setStatus(selected.length?part+' · '+selected.length+' files selected':'Choose conditional '+part+' directory')
  }catch(e){setConditional(c=>({...c,[part]:[]}));setError(String(e))}
 }
 function chooseDense(part:DensePart,list:FileList|null){
  if(busy)return
  setError('')
  try{const selected=list?.length?selectDenseFiles(part,Array.from(list)):[];setDenseFiles(c=>({...c,[part]:selected}));setStatus(part+' · '+selected.length+' files selected')}
  catch(e){setDenseFiles(c=>({...c,[part]:[]}));setError(String(e))}
 }
 const valid=ready&&(!!task||((mode==='colorize'||!!prompt.trim())&&/^\d+$/.test(seed)&&Number(seed)<=0xffffffff))
 async function generate(){
  if(active.current||!valid)return
  const id=++generation.current,controller=new AbortController()
  active.current=controller;setBusy(true);setCancelling(false);setError('');setCompleted(0);setStatus('Waiting for exclusive workspace admission…')
  try{
   const output=await runJeverationJob({cachedBase:!bundled&&cachedBase&&files.length===0,files:task?[...files,...conditional.vision,...Object.values(denseFiles).flat()]:editing?[...files,...Object.values(conditional).flat()]:files,prompt:task||mode==='colorize'?'':prompt,dense:task&&source?{task,image:source}:undefined,edit:editing&&source?{mode:mode as JeverationEditMode,image:source}:undefined,seed:task?42:Number(seed),wasmBase:new URL(import.meta.env.BASE_URL+'jeveration-ort/',location.href).href,signal:controller.signal,progress:p=>{
    if(id!==generation.current||controller.signal.aborted)return
    if(p.phase==='released')setCompleted(n=>n+1)
    setStatus(p.phase+' · '+p.graph)
   }})
   if(id!==generation.current)return
   setResult(output);setStatus(('values' in output?'Analysis ready':'Image ready')+' · local WebGPU requested')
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
 function save(){canvas.current?.toBlob(blob=>{if(!blob)return;const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download='jeveration-'+(result&&'values' in result?result.task:result?.seed)+'.png';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)},'image/png')}
 function saveMap(){
  if(!result||!('values' in result))return
  const url=URL.createObjectURL(new Blob([denseNpy(result)],{type:'application/octet-stream'})),a=document.createElement('a')
  a.href=url;a.download='jeveration-'+result.task+'.npy';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)
 }
 return <div className="space-y-4">
  <header><h2 className="font-semibold text-lg">Jeveration · Local image generation</h2><p className="text-sm text-on-surface-variant">Image generation, conditioning and still-image scene analysis. Sequential ONNX graphs in a dedicated worker; no remote inference. Hardware WebGPU with shader-f16 required.</p></header>
  <div className="rounded-xl border border-outline-variant bg-surface-container p-4 space-y-2">
   <label className="flex items-center gap-2 text-sm"><input type="checkbox" aria-label="Use complete Jeveration bundle" checked={bundled} disabled={busy} onChange={e=>switchLayout(e.target.checked)}/>Use complete model bundle (one folder for all modes)</label>
   {bundled?<label className="block text-sm font-medium">Complete model bundle<input aria-label="Jeveration complete bundle" type="file" {...{webkitdirectory:''}} multiple disabled={busy} onChange={e=>chooseBundle(e.target.files)} className="block w-full mt-2 text-sm"/></label>:<><label className="block text-sm font-medium">Local model directory <input aria-label="Jeveration model directory" type="file" {...{webkitdirectory:''}} multiple disabled={busy} onChange={e=>choose(e.target.files)} className="block w-full mt-2 text-sm"/></label>
   {cachedBase&&<p role="status" className="text-sm text-tertiary">Downloaded base ready · no directory selection needed for text to image.</p>}
   <p className="text-xs text-on-surface-variant">35 pinned files · {(JEVERATION_MODEL_BYTES/1e9).toFixed(2)} GB. Select the folder containing assets, backbone_int8 and tokenizer. <a className="underline" href={'https://huggingface.co/'+JEVERATION_MODEL_ID+'/tree/'+JEVERATION_MODEL_REVISION} target="_blank" rel="noreferrer">Model files</a></p></>}
  </div>
  <label className="block text-sm font-medium">Generation / scene analysis mode<select aria-label="Jeveration generation mode" className="block w-full rounded-lg bg-surface-container border border-outline-variant p-2" disabled={busy} value={mode} onChange={e=>{const next=e.target.value as Mode;if(modeGroup(next)!==modeGroup(mode))setSource(null);setMode(next);setError('');setCompleted(0)}}>
   <option value="text">Text to image</option><option value="style">Style transfer</option><option value="hed">Soft edge to image</option><option value="depth">Depth map to image</option><option value="colorize">Colorize photo</option><option value="analyze_seg">Scene analysis · semantic segmentation</option><option value="analyze_depth">Scene analysis · metric depth</option><option value="analyze_normal">Scene analysis · surface normals</option>
  </select></label>
  {task&&<div className="rounded-xl border border-outline-variant bg-surface-container p-4 space-y-3">
   <p className="text-xs text-on-surface-variant">{bundled?'Analysis uses the complete bundle.':'Choose the qualified 1024-token backbone, learned heads and shared vision encoder.'} No model downloads. Numerical maps preserve the original image dimensions.</p>
   {!bundled&&<>{(['backbone','heads'] as const).map(part=><label key={part} className="block text-sm font-medium">Dense {part} directory ({denseFiles[part].length} files)<input aria-label={'Jeveration dense '+part} type="file" {...{webkitdirectory:''}} multiple disabled={busy} onChange={e=>chooseDense(part,e.target.files)} className="block w-full mt-1 text-sm"/></label>)}
   <label className="block text-sm font-medium">Shared vision directory ({conditional.vision.length} files)<input aria-label="Jeveration conditional vision" type="file" {...{webkitdirectory:''}} multiple disabled={busy} onChange={e=>chooseConditional('vision',e.target.files)} className="block w-full mt-1 text-sm"/></label></>}
   <label className="block text-sm font-medium">Source photo (opaque PNG/JPEG, up to 2048 × 2048)<input aria-label="Jeveration source image" type="file" accept="image/png,image/jpeg" disabled={busy} onChange={e=>{setSource(e.target.files?.[0]??null);setError('')}} className="block w-full mt-1 text-sm"/></label>
  </div>}
  {editing&&<div className="rounded-xl border border-outline-variant bg-surface-container p-4 space-y-3">
   <p className="text-xs text-on-surface-variant">{bundled?'Using conditional assets from the complete bundle.':'Select the three qualified local conditional asset directories (19 pinned files).'} No additional model downloads are performed.</p>
   {!bundled&&(['backbone','vision','decoder'] as const).map(part=><label key={part} className="block text-sm font-medium">Conditional {part} directory ({conditional[part].length} files)<input aria-label={'Jeveration conditional '+part} type="file" {...{webkitdirectory:''}} multiple disabled={busy} onChange={e=>chooseConditional(part,e.target.files)} className="block w-full mt-1 text-sm"/></label>)}
   <label className="block text-sm font-medium">{mode==='hed'?'Soft edge map · white on black':mode==='depth'?'Depth map · bright = near':mode==='colorize'?'Photo · converted to grayscale':'Source photo'} (512 × 512 PNG/JPEG)
    <input aria-label="Jeveration source image" type="file" accept="image/png,image/jpeg" disabled={busy} onChange={e=>{setSource(e.target.files?.[0]??null);setError('')}} className="block w-full mt-1 text-sm"/>
   </label>
  </div>}
  <div className="grid gap-4 md:grid-cols-2">
   <div className="space-y-3">
    {!task&&mode!=='colorize'&&<label className="block text-sm font-medium">{mode==='style'?'Style instruction':mode==='text'?'Prompt':'Describe the desired image'}<textarea aria-label="Jeveration prompt" className="block w-full mt-1 rounded-lg bg-surface-container border border-outline-variant p-3 resize-y" rows={5} maxLength={8192} value={prompt} disabled={busy} onChange={e=>setPrompt(e.target.value)}/></label>}
    {!task&&<label className="block text-sm">Seed<input aria-label="Jeveration seed" className="block w-full rounded-lg bg-surface-container border border-outline-variant p-2" type="number" min={0} max={4294967295} step={1} value={seed} disabled={busy} onChange={e=>setSeed(e.target.value)}/></label>}
    <div className="flex flex-wrap gap-2">
     <button className="rounded-lg bg-primary text-on-primary px-4 py-2 disabled:opacity-50" disabled={busy||!valid} onClick={()=>void generate()}>{task?'Analyze image locally':'Generate image locally'}</button>
     {busy&&<button className="rounded-lg border border-outline px-4 py-2" disabled={cancelling} onClick={cancel}>Cancel generation</button>}
    </div>
    <progress aria-label="Graph progress" className="w-full" max={task?12:editing?14:13} value={completed}/>
    <p role="status" data-testid="jeveration-status" className="text-sm break-words">{status}</p>
    {error&&<p role="alert" className="text-sm text-error break-words">{error}</p>}
   </div>
   <div className="space-y-2">
    {result?<><canvas ref={canvas} width={512} height={512} aria-label="Generated Jeveration image" className="w-full rounded-xl border border-outline-variant"/>
     <p className="text-xs text-on-surface-variant">Last successful {'values' in result?result.task:'image · seed '+result.seed} · {(result.elapsedMs/1000).toFixed(2)} s · {result.width} × {result.height}</p>
     <button className="rounded-lg border border-outline px-3 py-2" onClick={save}>Save PNG</button>
     {'values' in result&&<><button className="rounded-lg border border-outline px-3 py-2 ml-2" onClick={saveMap}>Save numerical map (.npy)</button>
      <p className="text-xs text-on-surface-variant">{result.task==='seg'?'NYU13 class IDs (0–12)':result.task==='depth'?'Estimated meters · preview normalized near-white, far-black':'XYZ normal vectors · RGB preview maps −1…1 to 0…255'}</p>
      {result.task==='seg'&&<div className="flex flex-wrap gap-2 text-xs">{NYU13_CLASSES.map((label,i)=><span key={label} className="inline-flex items-center gap-1"><span className="w-3 h-3 rounded-sm" style={{backgroundColor:'rgb('+densePalette[i].join(',')+')'}}/>{label}</span>)}</div>}</>}
</>:<div className="aspect-square rounded-xl border border-outline-variant bg-surface-container grid place-items-center text-sm text-on-surface-variant">Generated image preview</div>}
   </div>
  </div>
  <PixelRestorePanel generated={result&&!('values' in result)?result:undefined} disabled={busy}/>
 </div>
}
