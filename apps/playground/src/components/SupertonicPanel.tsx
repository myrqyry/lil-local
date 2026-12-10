import {useEffect,useRef,useState} from 'react'
import {SUPER_LANGUAGES,validateSupertonic,conditionSupertonic,type SupertonicRequest} from '../substrates/supertonic'
import AudioOutput from './AudioOutput'
import {encodeWav} from '../audioUtils'
export function SupertonicPanel(_props:{initialPreset?:string}){
 const worker=useRef<Worker|null>(null),generation=useRef(0),deadline=useRef<ReturnType<typeof setTimeout>|null>(null)
 const [request,setRequest]=useState<SupertonicRequest>({text:'Hello! This is local speech synthesis.',speaker:0,language:'en',speed:1,steps:5,seed:42})
 const [ready,setReady]=useState(false),[busy,setBusy]=useState(false),[status,setStatus]=useState('Load the pinned local WASM package.')
 const [audio,setAudio]=useState<Float32Array|null>(null)
 const timerClear=()=>{if(deadline.current!==null){clearTimeout(deadline.current);deadline.current=null}}
 const reset=()=>{generation.current++;timerClear();worker.current?.terminate();worker.current=null;setReady(false);setBusy(false);setAudio(null)}
 useEffect(()=>()=>{generation.current++;timerClear();worker.current?.terminate()},[])
 const fail=(message:string)=>{reset();setStatus(message)}
 const load=()=>{
  reset();setBusy(true);setStatus('Verifying and loading the local INT8 model…')
  const g=generation.current
  try{
   const w=new Worker(new URL(import.meta.env.BASE_URL+'sherpa-supertonic-worker.js',location.href))
   worker.current=w
   w.onmessage=({data})=>{
    if(g!==generation.current)return
    timerClear();setBusy(false)
    if(data.kind==='ready'&&data.speakers===10&&data.rate===44100){setReady(true);setStatus('Ready · local WASM')}
    else if(data.kind==='generated'){
     try{setAudio(conditionSupertonic(data.samples,data.sampleRate));setStatus('Local synthesis complete · '+Math.round(data.elapsedMs)+' ms')}
     catch(e){fail(String(e))}
    }else fail(data.message??'Unexpected Supertonic response')
   }
   w.onerror=e=>{if(g===generation.current)fail(e.message||'WASM worker failed')}
   deadline.current=setTimeout(()=>{if(g===generation.current)fail('Local runtime initialization timed out')},120000)
   w.postMessage({kind:'load'})
  }catch(e){fail(String(e))}
 }
 const change=(patch:Partial<SupertonicRequest>)=>{setAudio(null);setRequest(old=>({...old,...patch}));if(ready)setStatus('Ready · local WASM')}
 const generate=()=>{
  if(!ready||busy||!worker.current)return
  try{
   const value=validateSupertonic(request),g=generation.current
   setBusy(true);setAudio(null);setStatus('Synthesizing speech…')
   deadline.current=setTimeout(()=>{if(g===generation.current)fail('Speech synthesis timed out')},120000)
   worker.current.postMessage({kind:'generate',request:value})
  }catch(e){timerClear();setBusy(false);setStatus(String(e))}
 }
 const download=()=>{
  if(!audio)return
  const url=URL.createObjectURL(new Blob([encodeWav(audio,44100)],{type:'audio/wav'}))
  const a=document.createElement('a');a.href=url;a.download='supertonic3.wav';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)
 }
 const languageLabel=(code:string)=>code==='na'?'Auto':new Intl.DisplayNames(['en'],{type:'language'}).of(code)+' ('+code+')'
 return <section className="space-y-4">
  <div><h2 className="text-lg font-semibold">Supertonic 3 · Local INT8 speech</h2><p className="text-sm text-on-surface-variant">Browser CPU/WASM · 10 preset voices · 44.1 kHz. Requires the optional self-hosted model package (~160 MB extracted). No native service, upload or cloud fallback.</p></div>
  <button className="rounded-lg border border-outline-variant px-3 py-2" disabled={busy||ready} onClick={load}>Load local Supertonic · WASM</button>
  <label className="block text-sm">Speech prompt<textarea className="block w-full rounded-lg bg-surface-container p-2" value={request.text} disabled={busy} maxLength={256} rows={3} onChange={e=>change({text:e.target.value})}/></label>
  <div className="grid gap-3 sm:grid-cols-2">
   <label className="text-sm">Speaker<select className="block w-full rounded-lg bg-surface-container p-2" value={request.speaker} disabled={busy} onChange={e=>change({speaker:Number(e.target.value)})}>{Array.from({length:10},(_,i)=><option key={i} value={i}>Speaker {i+1}</option>)}</select></label>
   <label className="text-sm">Language<select className="block w-full rounded-lg bg-surface-container p-2" value={request.language} disabled={busy} onChange={e=>change({language:e.target.value})}>{SUPER_LANGUAGES.map(code=><option key={code} value={code}>{languageLabel(code)}</option>)}</select></label>
   <label className="text-sm">Speed · {request.speed.toFixed(2)}<input className="block w-full" type="range" min=".5" max="2" step=".05" value={request.speed} disabled={busy} onChange={e=>change({speed:Number(e.target.value)})}/></label>
   <label className="text-sm">Denoising steps · {request.steps}<input className="block w-full" type="range" min="1" max="10" step="1" value={request.steps} disabled={busy} onChange={e=>change({steps:Number(e.target.value)})}/></label>
   <label className="text-sm">Seed (-1 = random)<input className="block w-full rounded-lg bg-surface-container p-2" type="number" min="-1" max="2147483647" step="1" value={request.seed} disabled={busy} onChange={e=>change({seed:Number(e.target.value)})}/></label>
  </div>
  <div className="flex flex-wrap gap-2">
   <button className="rounded-lg bg-primary text-on-primary px-3 py-2" disabled={!ready||busy||!request.text.trim()} onClick={generate}>Generate speech</button>
   {busy&&<button onClick={()=>{reset();setStatus('Cancelled. Reload to continue.')}}>Cancel</button>}
   {ready&&!busy&&<button onClick={()=>{reset();setStatus('Runtime released.')}}>Unload</button>}
  </div>
  <p role="status" data-testid="supertonic-status" className="text-sm">{status}</p>
  {audio&&<div data-testid="supertonic-output"><AudioOutput samples={audio} sampleRate={44100} label="Generated speech"/><button onClick={download}>Download WAV</button></div>}
 </section>
}
