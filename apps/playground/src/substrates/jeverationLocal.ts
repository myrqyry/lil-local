import {jeverationAssetManifest,jeverationConditionalAssetManifest,jeverationDenseAssetManifest,type JeverationDenseTask,type JeverationDenseResult,type JeverationEditMode,type JeverationResult,type JeverationProgress} from '@lil-local/jeveration'
import {workspaceAdmission,type WorkspaceAdmission} from '../workspaceAdmission'
export type LocalJeverationFile={path:string;file:File}
export type JeverationWorkerPort=Pick<Worker,'onmessage'|'onerror'|'onmessageerror'|'postMessage'|'terminate'>
export type JeverationJobResult=JeverationResult|JeverationDenseResult
export type JeverationWorkerMessage={kind:'progress';progress:JeverationProgress}|{kind:'done';outcome:'success';result:JeverationJobResult}|{kind:'done';outcome:'cancelled'}|{kind:'done';outcome:'error'|'cleanup-error';message:string}
type AssetSpec={path:string;bytes:number}
function selectFiles(files:Iterable<File>,manifest:readonly AssetSpec[],prefix=''):LocalJeverationFile[]{
 const expected=new Map(manifest.map(a=>[a.path,a]))
 const found=new Map<string,File>()
 for(const f of files){
  const path=prefix+f.webkitRelativePath.split('/').slice(1).join('/')
  const asset=expected.get(path)
  if(!asset)continue
  if(found.has(path))throw Error('Duplicate model asset: '+path)
  if(f.size!==asset.bytes)throw Error('Size mismatch: '+path)
  found.set(path,f)
 }
 return manifest.map(a=>{
  const file=found.get(a.path)
  if(!file)throw Error('Missing model asset: '+a.path)
  return {path:a.path,file}
 })
}
export function selectJeverationFiles(files:Iterable<File>):LocalJeverationFile[]{
 return selectFiles(files,jeverationAssetManifest)
}
export type ConditionalPart='backbone'|'vision'|'decoder'
export function selectConditionalFiles(part:ConditionalPart,files:Iterable<File>):LocalJeverationFile[]{
 const prefix='conditional/'+part+'/'
 return selectFiles(files,jeverationConditionalAssetManifest.filter(a=>a.path.startsWith(prefix)),prefix)
}
export type DensePart='backbone'|'heads'
export function selectDenseFiles(part:DensePart,files:Iterable<File>):LocalJeverationFile[]{
 const prefix='dense/'+part+'/'
 return selectFiles(files,jeverationDenseAssetManifest.filter(a=>a.path.startsWith(prefix)),prefix)
}
export function selectJeverationBundle(files:Iterable<File>){
 const all=selectFiles(files,[...jeverationAssetManifest,...jeverationConditionalAssetManifest,...jeverationDenseAssetManifest])
 const part=(prefix:string)=>all.filter(a=>a.path.startsWith(prefix))
 return {base:all.slice(0,jeverationAssetManifest.length),
  conditional:{backbone:part('conditional/backbone/'),vision:part('conditional/vision/'),decoder:part('conditional/decoder/')},
  dense:{backbone:part('dense/backbone/'),heads:part('dense/heads/')}}
}
type JobOptions={
 files:LocalJeverationFile[];cachedBase?:boolean;prompt:string;seed:number;wasmBase:string;signal?:AbortSignal;edit?:{mode:JeverationEditMode;image:File};
 progress?:(p:JeverationProgress)=>void;admission?:WorkspaceAdmission;createWorker?:()=>JeverationWorkerPort
 dense?:{task:JeverationDenseTask;image:File}
}
export function runJeverationJob(options:JobOptions&{dense:{task:JeverationDenseTask;image:File}}):Promise<JeverationDenseResult>
export function runJeverationJob(options:JobOptions&{dense?:undefined}):Promise<JeverationResult>
export function runJeverationJob(options:JobOptions):Promise<JeverationJobResult>
export async function runJeverationJob(options:JobOptions):Promise<JeverationJobResult>{
 const {signal}=options
 const lease=await (options.admission??workspaceAdmission).acquire('Jeveration',signal)
 let worker:JeverationWorkerPort|undefined,cleanupError:Error|undefined
 let abort=()=>{}
 try{
  signal?.throwIfAborted()
  worker=options.createWorker?.()??new Worker(new URL('./jeveration.worker.ts',import.meta.url),{type:'module'})
  const w=worker
  const result=await new Promise<JeverationJobResult>((resolve,reject)=>{
   let settled=false
   const finish=(fn:()=>void)=>{if(settled)return;settled=true;clearTimeout(timeout);fn()}
   const fail=(error:Error)=>finish(()=>{cleanupError=error;reject(error)})
   const timeout=setTimeout(()=>fail(Error('Jeveration worker retirement not acknowledged')),180000)
   abort=()=>{try{w.postMessage({kind:'cancel'})}catch(e){fail(Error(String(e)))}}
   w.onmessage=({data}:{data:JeverationWorkerMessage})=>{
    if(settled)return
    if(data.kind==='progress'){if(!signal?.aborted)options.progress?.(data.progress);return}
    if(data.kind!=='done'){fail(Error('Invalid Jeveration worker response'));return}
    if(data.outcome==='cleanup-error'){fail(Error(data.message));return}
    finish(()=>{
     if(data.outcome==='error')reject(Error(data.message))
     else if(data.outcome==='cancelled'||signal?.aborted)reject(new DOMException('Generation cancelled','AbortError'))
     else if(data.outcome==='success'){if(!!options.dense!==('values' in data.result))reject(Error('Wrong Jeveration result kind'));else resolve(data.result)}
     else reject(Error('Invalid Jeveration outcome'))
    })
   }
   w.onerror=e=>fail(Error(e.message||'Jeveration worker crashed'))
   w.onmessageerror=()=>fail(Error('Jeveration worker message failed'))
   signal?.addEventListener('abort',abort,{once:true})
   try{
    w.postMessage({kind:'generate',files:options.files,cachedBase:options.cachedBase,prompt:options.prompt,seed:options.seed,wasmBase:options.wasmBase,edit:options.edit,dense:options.dense})
    if(signal?.aborted)abort()
   }catch(e){fail(Error(String(e)))}
  })
  signal?.throwIfAborted()
  return result
 }finally{
  signal?.removeEventListener('abort',abort)
  worker?.terminate()
  await lease.releaseAfter(cleanupError?Promise.reject(cleanupError):Promise.resolve())
 }
}
