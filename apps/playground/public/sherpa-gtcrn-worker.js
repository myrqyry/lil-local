/* Classic worker for the exact upstream Emscripten build. No audio is uploaded. */
const files={
 'sherpa-onnx-speech-enhancement.js':[9906,'14fa198906483926b07c36e13be71dcc43da6666b51d87233e0ee385b274b495'],
 'sherpa-onnx-wasm-main-speech-enhancement.js':[82216,'e0c42f2fa9f5d792393edc21c6b32e96390cd02f45a3f8179e605e8390c7abed'],
 'sherpa-onnx-wasm-main-speech-enhancement.wasm':[13015865,'0b0882bb1ae1e7db17a4bda69b8ac428e6879b8b317de2c122855f79e7ff09e3'],
 'sherpa-onnx-wasm-main-speech-enhancement.data':[536683,'bf873b4a9f7f4f0344d58622a1d0ce6bc2f8d26c9fcc08854753a204069bcc08']
};
let denoiser,started=false,busy=false;
async function verified(name){
 const [size,expected]=files[name];
 const url=new URL('./sherpa-gtcrn/'+name,self.location.href);
 const response=await fetch(url,{redirect:'error'});
 if(!response.ok)throw Error('Local Sherpa assets unavailable; prepare the pinned GTCRN package.');
 const bytes=await response.arrayBuffer();
 if(bytes.byteLength!==size)throw Error('Unexpected Sherpa asset size: '+name);
 const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),x=>x.toString(16).padStart(2,'0')).join('');
 if(hash!==expected)throw Error('Sherpa asset checksum mismatch: '+name);
 return bytes;
}
function loadScript(bytes){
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
     locateFile:name=>new URL('./sherpa-gtcrn/'+name,self.location.href).href,
     onAbort:()=>reject(Error('Sherpa WASM initialization failed')),
     onRuntimeInitialized:()=>{try{
      denoiser=createOfflineSpeechDenoiser(self.Module);
      if(denoiser.sampleRate!==16000)throw Error('Unexpected GTCRN sample rate');
      resolve()
     }catch(e){reject(e)}}
    };
    try{loadScript(wrapper);loadScript(loader)}catch(e){reject(e)}
   });
   self.postMessage({kind:'ready'});
  }else if(data.kind==='enhance'){
   if(!denoiser)throw Error('Load GTCRN first');
   const {samples,sampleRate}=data;
   if(!(samples instanceof Float32Array)||!Number.isInteger(sampleRate)||sampleRate<8000||sampleRate>48000||
      samples.length<sampleRate/4||samples.length>sampleRate*30||!samples.every(v=>Number.isFinite(v)&&Math.abs(v)<=1))throw Error('Invalid local audio input');
   const begin=performance.now();
   const result=denoiser.run(samples,sampleRate);
   if(result.sampleRate!==16000||!result.samples.length||Math.abs(result.samples.length/16000-samples.length/sampleRate)>.1||!result.samples.every(v=>Number.isFinite(v)&&Math.abs(v)<=4))throw Error('Invalid GTCRN output');
   self.postMessage({kind:'enhanced',samples:result.samples,sampleRate:result.sampleRate,elapsedMs:performance.now()-begin},[result.samples.buffer]);
  }else throw Error('Unsupported worker request');
 }catch(e){self.postMessage({kind:'error',message:e instanceof Error?e.message:String(e)})}
 finally{busy=false}
};
