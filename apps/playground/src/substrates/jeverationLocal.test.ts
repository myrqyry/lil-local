import { describe, expect, it } from 'vitest'
import { selectJeverationFiles, selectJeverationBundle, selectConditionalFiles, selectDenseFiles, runJeverationJob, type JeverationWorkerPort } from './jeverationLocal'
import { jeverationAssetManifest,jeverationConditionalAssetManifest,jeverationDenseAssetManifest } from '@lil-local/jeveration'
import { WorkspaceAdmission } from '../workspaceAdmission'

const fixture=()=>jeverationAssetManifest.map(a=>({name:a.path.split('/').pop(),webkitRelativePath:'model/'+a.path,size:a.bytes} as File))
describe('Jeveration local directory',()=>{
 it('maps exactly the pinned paths, without reading model bytes',()=>{
  const files=fixture()
  expect(selectJeverationFiles([...files,{webkitRelativePath:'model/README.md',size:1} as File])).toEqual(jeverationAssetManifest.map((a,i)=>({path:a.path,file:files[i]})))
 })
 it('rejects missing, duplicate and wrong-size assets',()=>{
  expect(()=>selectJeverationFiles(fixture().slice(1))).toThrow(/Missing/)
  const f=fixture(); expect(()=>selectJeverationFiles([...f,f[0]])).toThrow(/Duplicate/)
  expect(()=>selectJeverationFiles([{...f[0],size:0} as File,...f.slice(1)])).toThrow(/Size/)
 })
})
function fake(){
 let sent:unknown[]=[];let terminated=false
 const worker:JeverationWorkerPort={
  onmessage:null,onerror:null,onmessageerror:null,
  postMessage:m=>{sent.push(m)},terminate:()=>{terminated=true},
 }
 return {worker,sent,terminated:()=>terminated,emit:(data:unknown)=>worker.onmessage?.call(worker as Worker,{data} as MessageEvent)}
}
describe('admitted Jeveration worker',()=>{
 it('holds admission until acknowledged retirement, even on cancellation',async()=>{
  const admission=new WorkspaceAdmission(), f=fake(),controller=new AbortController()
  const run=runJeverationJob({files:[],prompt:'cabin',seed:42,wasmBase:'/ort/',signal:controller.signal,admission,createWorker:()=>f.worker})
  const rejected=expect(run).rejects.toMatchObject({name:'AbortError'})
  await Promise.resolve();await Promise.resolve()
  controller.abort()
  expect(f.sent).toContainEqual({kind:'cancel'})
  let granted=false
  const next=admission.acquire('next').then(v=>{granted=true;return v})
  await Promise.resolve()
  expect(granted).toBe(false);expect(f.terminated()).toBe(false)
  f.emit({kind:'done',outcome:'cancelled'})
  await rejected
  const lease=await next
  expect(f.terminated()).toBe(true);await lease.releaseAfter(Promise.resolve())
 })
 it('fails closed on unknown cleanup after worker crash',async()=>{
  const admission=new WorkspaceAdmission(),f=fake()
  const run=runJeverationJob({files:[],prompt:'cabin',seed:42,wasmBase:'/ort/',admission,createWorker:()=>f.worker})
  const rejected=expect(run).rejects.toThrow(/worker/)
  await Promise.resolve();await Promise.resolve()
  f.worker.onerror?.call(f.worker as Worker,{message:'worker crashed'} as ErrorEvent)
  await rejected
  expect(f.terminated()).toBe(true)
  await expect(admission.acquire('next')).rejects.toThrow(/cleanup failed/)
 })
})

it('selects each conditional root without reading or confusing original weights',()=>{
 for(const part of ['backbone','vision','decoder'] as const){
  const prefix='conditional/'+part+'/'
  const assets=jeverationConditionalAssetManifest.filter(a=>a.path.startsWith(prefix))
  const files=assets.map(a=>({webkitRelativePath:'root/'+a.path.slice(prefix.length),size:a.bytes} as File))
  expect(selectConditionalFiles(part,files)).toEqual(assets.map((a,i)=>({path:a.path,file:files[i]})))
  expect(()=>selectConditionalFiles(part,files.slice(1))).toThrow(/Missing/)
 }
})

it('keeps the extended dense backbone separate from image generation weights',()=>{
 for(const part of ['backbone','heads'] as const){
  const prefix='dense/'+part+'/'
  const assets=jeverationDenseAssetManifest.filter(a=>a.path.startsWith(prefix))
  const files=assets.map(a=>({webkitRelativePath:'root/'+a.path.slice(prefix.length),size:a.bytes} as File))
  expect(selectDenseFiles(part,files)).toEqual(assets.map((a,i)=>({path:a.path,file:files[i]})))
  expect(()=>selectDenseFiles(part,files.slice(1))).toThrow(/Missing/)
 }
})
it('returns numerical maps through the same admitted worker',async()=>{
 const admission=new WorkspaceAdmission(),f=fake()
 const dense={task:'depth' as const,image:{} as File}
 const pending=runJeverationJob({files:[],prompt:'',seed:42,wasmBase:'/ort/',dense,admission,createWorker:()=>f.worker})
 await Promise.resolve();await Promise.resolve()
 expect(f.sent).toContainEqual(expect.objectContaining({kind:'generate',dense}))
 const result={task:'depth',values:Float32Array.of(2),width:1,height:1,channels:1,elapsedMs:1,modelRevision:'test',requestedBackend:'webgpu'}
 f.emit({kind:'done',outcome:'success',result})
 expect(await pending).toEqual(result)
 expect(f.terminated()).toBe(true)
})

it('selects a complete bundle in one pick, with no partial or ambiguous assets',()=>{
 const manifest=[...jeverationAssetManifest,...jeverationConditionalAssetManifest,...jeverationDenseAssetManifest]
 const files=manifest.map(a=>({webkitRelativePath:'bundle/'+a.path,size:a.bytes} as File))
 const selected=selectJeverationBundle(files)
 expect(selected.base.length).toBe(35)
 expect(selected.conditional.vision.length).toBe(2)
 expect(selected.dense.backbone.length).toBe(16)
 expect(selected.dense.heads.length).toBe(4)
 expect(()=>selectJeverationBundle(files.slice(1))).toThrow(/Missing/)
 expect(()=>selectJeverationBundle([...files,files[0]])).toThrow(/Duplicate/)
 expect(()=>selectJeverationBundle([...files.slice(0,-1),{...files[files.length-1],size:0} as File])).toThrow(/Size/)
})
