import {useEffect,useRef,useState} from 'react'
import {connectBark,synthesizeBark,type BarkVoice} from '../substrates/barkNative'
const labels:Record<BarkVoice,string>={default:'Unconditioned',en_speaker_0:'English speaker 0',en_speaker_1:'English speaker 1'}
export function BarkNativePanel(_props:{initialPreset?:string}){
 const [voices,setVoices]=useState<BarkVoice[]>([]),[voice,setVoice]=useState<BarkVoice>('default')
 const [text,setText]=useState("Hello! It’s a local audio test."),[seed,setSeed]=useState(42),[temp,setTemp]=useState(.7),[fine,setFine]=useState(.5)
 const [busy,setBusy]=useState(false),[status,setStatus]=useState('Connect to your explicitly enabled local Bark bridge.')
 const [audio,setAudio]=useState<{url:string;seconds:number;peak:number}|null>(null)
 const active=useRef<AbortController|null>(null)
 const objectUrl=useRef<string|null>(null)
 const clear=()=>{if(objectUrl.current)URL.revokeObjectURL(objectUrl.current);objectUrl.current=null;setAudio(null)}
 useEffect(()=>()=>{active.current?.abort();active.current=null;if(objectUrl.current)URL.revokeObjectURL(objectUrl.current)},[])
 const connect=async()=>{
  if(active.current)return
  const c=new AbortController();active.current=c;setBusy(true);clear();setVoices([])
  try{const available=await connectBark((url,init)=>fetch(url,{...init,signal:AbortSignal.any([c.signal,init?.signal??c.signal])}));if(active.current!==c)return;setVoices(available);setVoice(available.includes(voice)?voice:available[0]!);setStatus('Connected · local native Bark service')}
  catch(e){if(active.current===c)setStatus(String(e))}
  finally{if(active.current===c){active.current=null;setBusy(false)}}
 }
 const generate=async()=>{
  if(active.current)return
  const c=new AbortController();active.current=c;setBusy(true);clear();setStatus('Generating on local native worker…')
  try{
   const result=await synthesizeBark(text,voice,voices,seed,temp,fine,c.signal)
   if(active.current!==c)return
   const url=URL.createObjectURL(new Blob([new Uint8Array(result.bytes).buffer],{type:'audio/wav'}));objectUrl.current=url;setAudio({url,seconds:result.seconds,peak:result.peak});setStatus('Local synthesis complete')
  }catch(e){if(active.current===c)setStatus(String(e))}
  finally{if(active.current===c){active.current=null;setBusy(false)}}
 }
 const stop=()=>{active.current?.abort();active.current=null;setBusy(false);clear();setStatus('Stopped.')}
 return <section className="space-y-4">
  <div><h2 className="text-lg font-semibold">Bark Small · Native expressive speech</h2><p className="text-sm text-on-surface-variant">Uses your existing local Sound/Voxa service. No model downloads, cloud fallback or in-browser model execution.</p></div>
  <button disabled={busy} className="rounded-lg bg-primary text-on-primary px-3 py-2" onClick={()=>void connect()}>Connect local Bark</button>
  <p className="text-xs text-on-surface-variant">Start lil-local locally with LIL_LOCAL_BARK=1 and keep the Voxa API on 127.0.0.1:8000. Hosted static builds cannot use this bridge.</p>
  <label className="block text-sm">Voice<select className="block w-full bg-surface-container rounded-lg p-2" value={voice} disabled={busy||!voices.length} onChange={e=>{clear();setVoice(e.target.value as BarkVoice)}}>{voices.map(v=><option key={v} value={v}>{labels[v]}</option>)}</select></label>
  <label className="block text-sm">Speech prompt<textarea className="block w-full bg-surface-container rounded-lg p-2" rows={3} maxLength={160} disabled={busy} value={text} onChange={e=>setText(e.target.value)}/></label>
  <div className="grid gap-3 sm:grid-cols-3">
   <label className="text-sm">Seed<input className="block w-full bg-surface-container rounded-lg p-2" type="number" min={0} max={2147483647} value={seed} disabled={busy} onChange={e=>setSeed(Number(e.target.value))}/></label>
   <label className="text-sm">Expression · {temp.toFixed(2)}<input className="block w-full" type="range" min=".1" max="1" step=".05" value={temp} disabled={busy} onChange={e=>setTemp(Number(e.target.value))}/></label>
   <label className="text-sm">Acoustic variation · {fine.toFixed(2)}<input className="block w-full" type="range" min=".1" max="1" step=".05" value={fine} disabled={busy} onChange={e=>setFine(Number(e.target.value))}/></label>
  </div>
  <div className="flex gap-2"><button className="rounded-lg bg-primary text-on-primary px-3 py-2" disabled={busy||!voices.length||!text.trim()} onClick={()=>void generate()}>Generate speech</button><button className="rounded-lg border border-outline-variant px-3 py-2" disabled={!busy&&!audio} onClick={stop}>Stop</button></div>
  <p role="status" data-testid="bark-status" className="text-sm">{status}</p>
  {audio&&<div data-testid="bark-output"><audio controls className="w-full" src={audio.url}/><p className="text-xs">{audio.seconds.toFixed(2)} s · 24 kHz · peak {audio.peak.toFixed(3)}</p><a href={audio.url} download="bark.wav">Download WAV</a></div>}
 </section>
}
