/** Bounded local WAV admission; no unbounded compressed audio decoding. */
export const MAX_WAV_BYTES=30*48000*4+65536
export function parseSpeechWav(data:ArrayBuffer):{samples:Float32Array<ArrayBuffer>;sampleRate:number}{
 if(data.byteLength<44||data.byteLength>MAX_WAV_BYTES)throw Error('Choose a PCM16 WAV up to 30 seconds')
 const v=new DataView(data),tag=(o:number)=>String.fromCharCode(...new Uint8Array(data,o,4))
 if(tag(0)!=='RIFF'||tag(8)!=='WAVE'||v.getUint32(4,true)+8!==data.byteLength)throw Error('Invalid RIFF/WAVE container')
 let format:{channels:number;rate:number;align:number}|undefined,pcm:{start:number;length:number}|undefined
 for(let p=12;p<data.byteLength;){
  if(p+8>data.byteLength)throw Error('Truncated WAV chunk')
  const name=tag(p),size=v.getUint32(p+4,true),start=p+8,end=start+size,next=end+(size&1)
  if(next>data.byteLength)throw Error('Truncated WAV payload')
  if(name==='fmt '){
   if(format||size<16||v.getUint16(start,true)!==1||v.getUint16(start+14,true)!==16)throw Error('Expected PCM16 WAV')
   const channels=v.getUint16(start+2,true),rate=v.getUint32(start+4,true),align=v.getUint16(start+12,true)
   if(![1,2].includes(channels)||rate<8000||rate>48000||align!==2*channels||v.getUint32(start+8,true)!==rate*align)throw Error('Expected mono/stereo PCM16 at 8–48 kHz')
   format={channels,rate,align}
  }else if(name==='data'){
   if(pcm)throw Error('Multiple WAV data chunks')
   pcm={start,length:size}
  }
  p=next
 }
 if(!format||!pcm||pcm.length%format.align)throw Error('Missing or incomplete PCM')
 const n=pcm.length/format.align
 if(n<format.rate/4||n>format.rate*30)throw Error('Choose 0.25–30 seconds of audio')
 const samples=new Float32Array(n)
 for(let i=0;i<n;i++){
  let sum=0
  for(let ch=0;ch<format.channels;ch++)sum+=v.getInt16(pcm.start+i*format.align+2*ch,true)/32768
  samples[i]=sum/format.channels
 }
 return {samples,sampleRate:format.rate}
}
export function validateEnhancedAudio(samples:Float32Array,rate:number,seconds:number){
 if(!(samples instanceof Float32Array)||rate!==16000||!samples.length||Math.abs(samples.length/rate-seconds)>.1||!samples.every(v=>Number.isFinite(v)&&Math.abs(v)<=4))throw Error('Invalid GTCRN audio result')
}
