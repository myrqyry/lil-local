import {decodeResonator,renderImpulse} from './neuralResonator'
import type {InferenceSession} from 'onnxruntime-web'
let encoder:InferenceSession|undefined,decoder:InferenceSession|undefined
let lastMask:Float32Array|undefined,lastFeatures:Float32Array|undefined
const hashes=['30e80681b9ae44c2a20d58ffa58d002884ebe63090461dcb03227864f0918598','1e7ad23ea9cdae9f0d9c2c8f29e723d8b192e75a1ff3f90901849cbd893547ca']
async function verify(file:ArrayBuffer,expected:string){
 if(file.byteLength>40*1024*1024)throw Error('Unexpected model size')
 const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',file)),x=>x.toString(16).padStart(2,'0')).join('')
 if(hash!==expected)throw Error('Model hash does not match the qualified export')
}
self.onmessage=async({data})=>{
 try{
  const ort=await import('onnxruntime-web/wasm')
  if(data.kind==='load'){
   await verify(data.encoder,hashes[0]!);await verify(data.decoder,hashes[1]!)
   ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths=data.wasmBase
   await encoder?.release();await decoder?.release();encoder=decoder=undefined;lastMask=lastFeatures=undefined
   try{encoder=await ort.InferenceSession.create(data.encoder,{executionProviders:['wasm']});decoder=await ort.InferenceSession.create(data.decoder,{executionProviders:['wasm']})}
   catch(e){await encoder?.release();encoder=undefined;throw e}
   self.postMessage({kind:'loaded'});return
  }
  if(data.kind==='predict'){
   if(!encoder||!decoder)throw Error('Load the local model pair first')
   const mask=data.mask as Float32Array,controls=data.controls as number[]
   if(mask.length!==4096||!mask.every(x=>Number.isFinite(x)&&x>=0&&x<=1)||controls.length!==7||!controls.every(Number.isFinite))throw Error('Invalid shape/material input')
   if(!lastMask||!lastFeatures||!mask.every((v,i)=>v===lastMask![i])){
    const image=new Float32Array(3*4096);for(let c=0;c<3;c++)image.set(mask,c*4096)
    const output=await encoder.run({shape:new ort.Tensor('float32',image,[1,3,64,64])})
    const f=output.features
    if(!f||f.type!=='float32'||f.dims.join(',')!=='1,1000')throw Error('Unexpected encoder output')
    lastMask=mask.slice();lastFeatures=new Float32Array(f.data as Float32Array);f.dispose()
   }
   const features=new Float32Array(1007);features.set(lastFeatures);features.set(controls,1000)
   const output=await decoder.run({features_material:new ort.Tensor('float32',features,[1,1007])})
   const raw=output.raw
   if(!raw||raw.type!=='float32'||raw.dims.join(',')!=='1,320')throw Error('Unexpected decoder output')
   const coeffs=decodeResonator(raw.data as Float32Array);raw.dispose()
   const samples=renderImpulse(coeffs)
   const energy=samples.reduce((sum,x)=>sum+x*x,0)
   self.postMessage({kind:'predicted',samples,energy})
  }
 }catch(error){self.postMessage({kind:'error',message:error instanceof Error?error.message:String(error)})}
}
