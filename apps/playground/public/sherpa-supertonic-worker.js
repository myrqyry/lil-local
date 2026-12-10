/* Dedicated classic worker; exact upstream WASM and model data, no cloud fallback. */
const files={
 'sherpa-onnx-tts.js':[41576,'7b249c2189d1bd267f07f40b592529f92e26b495ce43c6ec23d406bc42d11eb8'],
 'sherpa-onnx-wasm-main-tts.js':[83913,'6ed45488f8b2861b3bc7873d106873bfe44a00402560aef09282cc908ac41200'],
 'sherpa-onnx-wasm-main-tts.wasm':[14369768,'a1f84e77d62cb72e7a652e97ad80940c3899583d0ca3697018ab941a8dd898f4'],
 'sherpa-onnx-wasm-main-tts.data':[145300764,'c0d883ea0d96e11567e78547b8ee789302324f268af949e5a779f7f8651a8203']
};
const languages='en ko ja ar bg cs da de el es et fi fr hi hr hu id it lt lv nl pl pt ro ru sk sl sv tr uk vi na'.split(' ');
let tts,started=false,busy=false;
async function verified(name){
 const [size,expected]=files[name],url=new URL('./sherpa-supertonic/'+name,self.location.href);
 const response=await fetch(url,{redirect:'error'});
 if(!response.ok)throw Error('Local Supertonic assets unavailable; prepare the pinned WASM package.');
 // Bound the response while reading, even when Content-Length is missing.
 const reader=response.body?.getReader();
 if(!reader)throw Error('Missing runtime asset stream');
 const buffer=new Uint8Array(size);let used=0;
 try{
  for(;;){const {done,value}=await reader.read();if(done)break;
   if(used+value.byteLength>size)throw Error('Unexpected Sherpa asset size: '+name);
   buffer.set(value,used);used+=value.byteLength;
  }
 }finally{await reader.cancel().catch(()=>{})}
 if(used!==size)throw Error('Unexpected Sherpa asset size: '+name);
 const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',buffer)),x=>x.toString(16).padStart(2,'0')).join('');
 if(hash!==expected)throw Error('Sherpa asset checksum mismatch: '+name);
 return buffer.buffer;
}
function script(bytes){
 const url=URL.createObjectURL(new Blob([bytes],{type:'text/javascript'}));
 try{importScripts(url)}finally{URL.revokeObjectURL(url)}
}
self.onmessage=async({data})=>{
 if(busy)return;
 busy=true;
 try{
  if(data.kind==='load'){
   if(started)throw Error('Create a new worker to reload');
   started=true;
   const [wrapper,loader,wasm,pack]=await Promise.all(Object.keys(files).map(verified));
   await new Promise((resolve,reject)=>{
    self.Module={
     wasmBinary:new Uint8Array(wasm),
     getPreloadedPackage:(_name,size)=>{if(size!==pack.byteLength)throw Error('Invalid packaged model');return pack},
     locateFile:name=>new URL('./sherpa-supertonic/'+name,self.location.href).href,
     onAbort:()=>reject(Error('Supertonic WASM initialization failed')),
     onRuntimeInitialized:()=>{try{
      if(getDefaultOfflineTtsModelType()!==7)throw Error('Unexpected TTS model type');
      tts=createOfflineTts(self.Module);
      if(tts.sampleRate!==44100||tts.numSpeakers!==10)throw Error('Unexpected Supertonic model contract');
      resolve()
     }catch(e){reject(e)}}
    };
    try{script(wrapper);script(loader)}catch(e){reject(e)}
   });
   self.postMessage({kind:'ready',speakers:tts.numSpeakers,rate:tts.sampleRate});
  }else if(data.kind==='generate'){
   if(!tts)throw Error('Load Supertonic first');
   const {text,speaker,language,speed,steps,seed}=data.request;
   if(typeof text!=='string'||!text.trim()||text.length>256||text.includes('\0')||
      !Number.isInteger(speaker)||speaker<0||speaker>=10||!languages.includes(language)||
      !Number.isFinite(speed)||speed<.5||speed>2||!Number.isInteger(steps)||steps<1||steps>10||
      !Number.isInteger(seed)||seed< -1||seed>2147483647)throw Error('Invalid Supertonic request');
   const start=performance.now();
   const audio=tts.generateWithConfig(text.trim(),{sid:speaker,speed,numSteps:steps,silenceScale:.2,extra:{lang:language,seed:String(seed)}});
   if(audio.sampleRate!==44100||!(audio.samples instanceof Float32Array)||!audio.samples.length||audio.samples.length>44100*90||
      !audio.samples.every(Number.isFinite))throw Error('Unexpected Supertonic audio output');
   self.postMessage({kind:'generated',samples:audio.samples,sampleRate:audio.sampleRate,elapsedMs:performance.now()-start},[audio.samples.buffer]);
  }else throw Error('Unsupported worker request');
 }catch(e){self.postMessage({kind:'error',message:e instanceof Error?e.message:String(e)})}
 finally{busy=false}
};
