#!/usr/bin/env node
// Explicit opt-in preparation from the verified upstream extracted release.
import {createHash} from 'node:crypto'
import {readFile,mkdir,writeFile} from 'node:fs/promises'
import {join,resolve} from 'node:path'
const source=process.argv[2],dest=resolve('apps/playground/public/sherpa-gtcrn')
if(!source)throw Error('Provide the extracted official Sherpa GTCRN WASM directory')
const files={
 'sherpa-onnx-speech-enhancement.js':'14fa198906483926b07c36e13be71dcc43da6666b51d87233e0ee385b274b495',
 'sherpa-onnx-wasm-main-speech-enhancement.js':'e0c42f2fa9f5d792393edc21c6b32e96390cd02f45a3f8179e605e8390c7abed',
 'sherpa-onnx-wasm-main-speech-enhancement.wasm':'0b0882bb1ae1e7db17a4bda69b8ac428e6879b8b317de2c122855f79e7ff09e3',
 'sherpa-onnx-wasm-main-speech-enhancement.data':'bf873b4a9f7f4f0344d58622a1d0ce6bc2f8d26c9fcc08854753a204069bcc08',
}
const assets=[]
for(const [name,hash] of Object.entries(files)){
 const bytes=await readFile(join(source,name))
 if(createHash('sha256').update(bytes).digest('hex')!==hash)throw Error('Unqualified asset: '+name)
 assets.push([name,bytes])
}
// Preserve the upstream license material supplied explicitly alongside the release.
for(const name of ['SHERPA-LICENSE','ONNXRUNTIME-LICENSE','ONNXRUNTIME-THIRDPARTYNOTICES.TXT','GTCRN-LICENSE']){
 const bytes=await readFile(join(source,name));if(!bytes.length)throw Error('Missing license: '+name);assets.push([name,bytes])
}
await mkdir(dest,{recursive:true})
for(const [name,bytes] of assets)await writeFile(join(dest,name),bytes)
console.log('Verified local Sherpa GTCRN WASM assets')
