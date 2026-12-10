import {useEffect,useRef,useState} from 'react'
import {MAX_WAV_BYTES,parseSpeechWav,validateEnhancedAudio} from '../substrates/gtcrn'
import AudioOutput from './AudioOutput'
import {encodeWav} from '../audioUtils'
type Audio={samples:Float32Array;sampleRate:number}
export function GtcrnPanel(_props:{initialPreset?:string}){
 const worker=useRef<Worker|null>(null),generation=useRef(0),deadline=useRef<ReturnType<typeof setTimeout>|null>(null)
 const [input,setInput]=useState<Audio|null>(null),[output,setOutput]=useState<Audio|null>(null)
 const [ready,setReady]=useState(false),[busy,setBusy]=useState(false),[status,setStatus]=useState('Load the pinned local WASM package.')
 const clearTimer=()=>{if(deadline.current!==null){clearTimeout(deadline.current);deadline.current=null}}
 const reset=()=>{generation.current++;clearTimer();worker.current?.terminate();worker.current=null;setReady(false);setBusy(false)}
 useEffect(()=>()=>{generation.current++;clearTimer();worker.current?.terminate();worker.current=null},[])
 const fail=(message:string)=>{reset();setOutput(null);setStatus(message)}
 const load=()=>{
  reset();setOutput(null);setBusy(true);setStatus('Verifying local model and WASM…')
  const g=generation.current
  try{
   const w=new Worker(new URL(import.meta.env.BASE_URL+'sherpa-gtcrn-worker.js',location.href))
   worker.current=w
   w.onmessage=({data})=>{
    if(g!==generation.current)return
    clearTimer();setBusy(false)
    if(data.kind==='ready'){setReady(true);setStatus('Ready · local WASM')}
    else if(data.kind==='enhanced'){
     try{validateEnhancedAudio(data.samples,data.sampleRate,expectedSeconds.current);setOutput({samples:data.samples,sampleRate:data.sampleRate});setStatus('Enhanced locally · '+Math.round(data.elapsedMs)+' ms')}
     catch(e){fail(String(e))}
    }else fail(data.message??'Unexpected GTCRN result')
   }
   w.onerror=e=>{if(g===generation.current)fail(e.message||'Local WASM worker failed')}
   deadline.current=setTimeout(()=>{if(g===generation.current)fail('Local runtime initialization timed out')},60000)
   w.postMessage({kind:'load'})
  }catch(e){fail(String(e))}
 }
 const inputRevision=useRef(0),expectedSeconds=useRef(0)
 const choose=async(file:File|null)=>{
  const rev=++inputRevision.current;setInput(null);setOutput(null)
  if(!file)return
  try{
   if(file.size>MAX_WAV_BYTES)throw Error('WAV exceeds size limit')
   const audio=parseSpeechWav(await file.arrayBuffer())
   if(rev!==inputRevision.current)return
   setInput(audio);setStatus(ready?'Ready · local WASM':'Audio ready; load the local WASM package.')
  }catch(e){if(rev===inputRevision.current)setStatus(String(e))}
 }
 const enhance=()=>{
  if(!ready||busy||!input||!worker.current)return
  setBusy(true);setOutput(null);setStatus('Enhancing speech…')
  expectedSeconds.current=input.samples.length/input.sampleRate
  const samples=input.samples.slice()
  const g=generation.current
  deadline.current=setTimeout(()=>{if(g===generation.current)fail('Speech enhancement timed out')},60000)
  worker.current.postMessage({kind:'enhance',samples,sampleRate:input.sampleRate},[samples.buffer])
 }
 const download=()=>{
  if(!output)return
  const url=URL.createObjectURL(new Blob([encodeWav(output.samples,output.sampleRate)],{type:'audio/wav'}))
  const a=document.createElement('a');a.href=url;a.download='gtcrn-enhanced.wav';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)
 }
 return <div className="space-y-4">
  <div><h2 className="font-semibold text-lg">GTCRN · Speech enhancement</h2><p className="text-sm text-on-surface-variant">Reduce background noise in a local WAV using Sherpa-ONNX 2.0.4, browser CPU/WASM. No microphone, upload or cloud fallback. Output is mono 16 kHz.</p></div>
  <label className="block text-sm">Speech WAV (PCM16, 0.25–30 seconds)<input aria-label="Speech WAV" type="file" accept=".wav,audio/wav" disabled={busy} onChange={e=>void choose(e.target.files?.[0]??null)}/></label>
  <div className="flex flex-wrap gap-2">
   <button className="rounded-lg px-3 py-2 border border-outline-variant" disabled={busy||ready} onClick={load}>Load local GTCRN · WASM</button>
   <button className="rounded-lg bg-primary text-on-primary px-3 py-2" disabled={!ready||busy||!input} onClick={enhance}>Enhance speech</button>
   {busy&&<button onClick={()=>{reset();setOutput(null);setStatus('Cancelled. Reload to continue.')}}>Cancel</button>}
   {ready&&!busy&&<button onClick={()=>{reset();setOutput(null);setStatus('Runtime released.')}}>Unload</button>}
  </div>
  <p data-testid="gtcrn-status" className="text-sm">{status}</p>
  {input&&<AudioOutput samples={input.samples} sampleRate={input.sampleRate} label="Original · mono preview"/>}
  {output&&<div data-testid="gtcrn-output"><AudioOutput samples={output.samples} sampleRate={output.sampleRate} label="Enhanced audio"/><button className="mt-2" onClick={download}>Download enhanced WAV</button></div>}
 </div>
}
