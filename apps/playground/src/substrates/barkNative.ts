export const BARK_VOICES=['default','en_speaker_0','en_speaker_1'] as const
export type BarkVoice=typeof BARK_VOICES[number]
const MAX_WAV=768044
export function isBarkLocalOrigin(origin:string):boolean{
 return /^http:\/\/(?:127\.0\.0\.1|localhost):[0-9]{1,5}$/.test(origin)
}
function requireLocalOrigin(){
 if(typeof location!=='undefined'&&!isBarkLocalOrigin(location.origin))throw Error('Bark native bridge requires a local HTTP playground.')
}
export async function connectBark(fetcher:typeof fetch=fetch):Promise<BarkVoice[]>{
 requireLocalOrigin()
 const r=await fetcher('/api/lil-local/bark/status',{signal:AbortSignal.timeout(5000),redirect:'error',cache:'no-store'})
 if(!r.ok)throw Error('Local Bark bridge unavailable. Enable the local bridge and start Voxa/Sound.')
 const data=await r.json() as {available?:boolean;voices?:unknown}
 if(data.available!==true||!Array.isArray(data.voices))throw Error('Local Bark service unavailable.')
 const voices=BARK_VOICES.filter(v=>(data.voices as unknown[]).includes(v))
 if(!voices.length)throw Error('No qualified Bark voices reported.')
 return voices
}
export function validateBarkWav(bytes:Uint8Array){
 const v=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength)
 const tag=(i:number,n:number)=>String.fromCharCode(...bytes.subarray(i,i+n))
 if(bytes.length<4844||bytes.length>MAX_WAV||tag(0,4)!=='RIFF'||tag(8,8)!=='WAVEfmt '||tag(36,4)!=='data'
 ||v.getUint32(4,true)!==bytes.length-8||v.getUint32(16,true)!==16||v.getUint16(20,true)!==1||v.getUint16(22,true)!==1
 ||v.getUint32(24,true)!==24000||v.getUint32(28,true)!==48000||v.getUint16(32,true)!==2||v.getUint16(34,true)!==16
 ||v.getUint32(40,true)!==bytes.length-44||(bytes.length-44)%2)throw Error('Invalid Bark WAV')
 let peak=0
 for(let i=44;i<bytes.length;i+=2)peak=Math.max(peak,Math.abs(v.getInt16(i,true)))
 if(!peak)throw Error('Silent Bark output')
 return {bytes,seconds:(bytes.length-44)/48000,peak:peak/32767}
}
export async function synthesizeBark(text:string,voice:BarkVoice,voices:readonly BarkVoice[],seed:number,temperature:number,fine_temperature:number,signal:AbortSignal,fetcher:typeof fetch=fetch){
 requireLocalOrigin()
 if(!voices.includes(voice)||!BARK_VOICES.includes(voice))throw Error('Selected Bark voice unavailable')
 if(!text.trim()||text.length>160||!Number.isInteger(seed)||seed<0||seed>2147483647||![temperature,fine_temperature].every(v=>Number.isFinite(v)&&v>=.1&&v<=1))throw Error('Invalid Bark prompt or sampling options')
 const r=await fetcher('/api/lil-local/bark/speech',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text,voice,seed,temperature,fine_temperature}),signal:AbortSignal.any([signal,AbortSignal.timeout(46000)]),redirect:'error',cache:'no-store'})
 if(!r.ok)throw Error('Local Bark failed: HTTP '+r.status)
 if(r.headers.get('Content-Type')?.split(';')[0]!=='audio/wav')throw Error('Expected Bark WAV')
 const reader=r.body?.getReader()
 if(!reader)throw Error('Empty Bark response')
 const chunks:Uint8Array[]=[];let size=0
 try{
  while(true){const {done,value}=await reader.read();if(done)break;size+=value.length;if(size>MAX_WAV)throw Error('Bark response too large');chunks.push(value)}
 }finally{await reader.cancel().catch(()=>{});reader.releaseLock()}
 const bytes=new Uint8Array(size);let at=0
 for(const c of chunks){bytes.set(c,at);at+=c.length}
 return validateBarkWav(bytes)
}
