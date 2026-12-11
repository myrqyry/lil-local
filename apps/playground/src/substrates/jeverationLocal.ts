import {jeverationAssetManifest,type JeverationResult,type JeverationProgress} from '@lil-local/jeveration'
import {workspaceAdmission,type WorkspaceAdmission} from '../workspaceAdmission'
export type LocalJeverationFile={path:string;file:File}
export type JeverationWorkerPort=Pick<Worker,'onmessage'|'onerror'|'onmessageerror'|'postMessage'|'terminate'>
export type JeverationWorkerMessage={kind:'progress';progress:JeverationProgress}|{kind:'done';outcome:'success';result:JeverationResult}|{kind:'done';outcome:'cancelled'}|{kind:'done';outcome:'error'|'cleanup-error';message:string}
export function selectJeverationFiles(files:Iterable<File>):LocalJeverationFile[]{
 const expected=new Map(jeverationAssetManifest.map(a=>[a.path,a]))
 const found=new Map<string,File>()
 for(const f of files){
  const path=f.webkitRelativePath.split('/').slice(1).join('/')
  const asset=expected.get(path)
  if(!asset)continue
  if(found.has(path))throw Error('Duplicate model asset: '+path)
  if(f.size!==asset.bytes)throw Error('Size mismatch: '+path)
  found.set(path,f)
 }
 return jeverationAssetManifest.map(a=>{
  const file=found.get(a.path)
  if(!file)throw Error('Missing model asset: '+a.path)
  return {path:a.path,file}
 })
}
export async function runJeverationJob(options:{
 files:LocalJeverationFile[];prompt:string;seed:number;wasmBase:string;signal?:AbortSignal;
 progress?:(p:JeverationProgress)=>void;admission?:WorkspaceAdmission;createWorker?:()=>JeverationWorkerPort
}):Promise<JeverationResult>{
 const {signal}=options
 const lease=await (options.admission??workspaceAdmission).acquire('Jeveration',signal)
 let worker:JeverationWorkerPort|undefined,cleanupError:Error|undefined
 let abort=()=>{}
 try{
  signal?.throwIfAborted()
  worker=options.createWorker?.()??new Worker(new URL('./jeveration.worker.ts',import.meta.url),{type:'module'})
  const w=worker
  const result=await new Promise<JeverationResult>((resolve,reject)=>{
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
     else if(data.outcome==='success')resolve(data.result)
     else reject(Error('Invalid Jeveration outcome'))
    })
   }
   w.onerror=e=>fail(Error(e.message||'Jeveration worker crashed'))
   w.onmessageerror=()=>fail(Error('Jeveration worker message failed'))
   signal?.addEventListener('abort',abort,{once:true})
   try{
    w.postMessage({kind:'generate',files:options.files,prompt:options.prompt,seed:options.seed,wasmBase:options.wasmBase})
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
