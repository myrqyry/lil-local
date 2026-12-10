// Explicit preparation of the pinned release; no downloads.
import {createHash} from 'node:crypto'
import {readFile,mkdir,copyFile,symlink,realpath,lstat} from 'node:fs/promises'
import {join,resolve} from 'node:path'
const source=process.argv[2],publicDir=resolve('apps/playground/public/sherpa-supertonic')
const destination=process.argv[3]?resolve(process.argv[3]):publicDir
if(!source)throw Error('Provide the extracted official Supertonic WASM directory [optional external staging directory]')
const hashes={
 'sherpa-onnx-tts.js':'7b249c2189d1bd267f07f40b592529f92e26b495ce43c6ec23d406bc42d11eb8',
 'sherpa-onnx-wasm-main-tts.js':'6ed45488f8b2861b3bc7873d106873bfe44a00402560aef09282cc908ac41200',
 'sherpa-onnx-wasm-main-tts.wasm':'a1f84e77d62cb72e7a652e97ad80940c3899583d0ca3697018ab941a8dd898f4',
 'sherpa-onnx-wasm-main-tts.data':'c0d883ea0d96e11567e78547b8ee789302324f268af949e5a779f7f8651a8203'
}
const notices=['SHERPA-LICENSE','ONNXRUNTIME-LICENSE','ONNXRUNTIME-THIRDPARTYNOTICES.TXT','SUPERTONIC-LICENSE']
for(const [name,expected] of Object.entries(hashes)){
 if(createHash('sha256').update(await readFile(join(source,name))).digest('hex')!==expected)throw Error('Unqualified asset: '+name)
}
for(const name of notices)if(!(await readFile(join(source,name))).length)throw Error('Missing notice: '+name)
if(destination!==publicDir){
 const existing=await lstat(publicDir).catch(e=>{if(e.code!=='ENOENT')throw e;return null})
 if(existing&&(!existing.isSymbolicLink()||await realpath(publicDir)!==await realpath(destination)))throw Error('Existing public assets point elsewhere; preserve or move explicitly')
}
await mkdir(destination,{recursive:true})
for(const name of [...Object.keys(hashes),...notices])await copyFile(join(source,name),join(destination,name))
if(destination!==publicDir&&!await lstat(publicDir).catch(e=>{if(e.code!=='ENOENT')throw e;return null}))await symlink(destination,publicDir,'dir')
console.log('Verified local Supertonic WASM assets',destination)
