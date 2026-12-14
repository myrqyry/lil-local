import {describe,it,expect,vi} from 'vitest'
import {catalogDownloadPlan} from './catalogDownload'
import type {ModelAdapter} from './adapters/types'
import {JEVERATION_MODEL_BYTES,JEVERATION_MODEL_REVISION} from '@lil-local/jeveration'
const adapter=(id:string,overrides:Partial<ModelAdapter>={}):ModelAdapter=>({modelId:id,metadata:{name:id,description:'',modelPath:'model.tflite',tags:[]},inputSpecs:[],outputSpecs:[],prepareInputs:()=>({}),parseOutputs:async()=>({}),...overrides})
describe('catalog download plans',()=>{
 it('uses the exact base Jeveration manifest, not unpublished local components',()=>{
  const p=catalogDownloadPlan(adapter('jeveration-onnx-webgpu',{isPipeline:true}),'https://example.test/')!
  expect(p.assets).toHaveLength(35);expect(p.assets.reduce((n,a)=>n+(a.bytes??0),0)).toBe(JEVERATION_MODEL_BYTES)
  expect(p.assets.every(a=>a.path.includes('/resolve/'+JEVERATION_MODEL_REVISION+'/')&&(a.sha256||a.gitBlobSha1))).toBe(true)
 });
 it('downloads every generic graph without inventing assets for other pipelines',()=>{
  const p=catalogDownloadPlan(adapter('generic',{graphs:[{name:'second',modelPath:'other.tflite'}]}),'https://example.test/')!
  expect(p.assets.map(a=>a.path)).toEqual(['model.tflite','other.tflite']);expect(p.base).toBe('https://example.test/')
  expect(catalogDownloadPlan(adapter('local-only',{isPipeline:true}),'https://example.test/')).toBeNull()
  expect(catalogDownloadPlan(adapter('disabled',{disabled:true}),'https://example.test/')).toBeNull()
 });
})

import {catalogDownloadStatus,downloadCatalogPlan,readCatalogAsset,createModelLibraryAssetResolver,registerModelAssets} from './modelStorage'
import {createHash} from 'node:crypto'
import {afterEach,beforeEach} from 'vitest'
import type {DownloadPlan} from './catalogDownload'
const payload=new TextEncoder().encode('small pinned model asset')
const sha256=createHash('sha256').update(payload).digest('hex')
const sha1=createHash('sha1').update('blob '+payload.length+'\0').update(payload).digest('hex')
const plan:DownloadPlan={modelId:'test-download',base:'https://models.test/',assets:[{id:'model',path:'model.bin',bytes:payload.length,sha256},{id:'tokenizer',path:'tokenizer.json',bytes:payload.length,gitBlobSha1:sha1}]}
let cache:Map<string,{bytes:ArrayBuffer;headers:Headers}>
beforeEach(()=>{
 cache=new Map();vi.stubGlobal('caches',{has:async()=>true,open:async()=>({match:async(req:Request)=>{const entry=cache.get(req.url);return entry?new Response(entry.bytes.slice(0),{headers:entry.headers}):undefined},put:async(req:Request,res:Response)=>{const bytes=await res.arrayBuffer();cache.set(req.url,{bytes,headers:new Headers(res.headers)})}})})
})
afterEach(()=>vi.unstubAllGlobals())
it('commits verified assets one at a time and resumes only missing files',async()=>{
 const fetcher=vi.fn(async(url:string)=>url.endsWith('model.bin')?new Response(payload):new Response('bad'))
 vi.stubGlobal('fetch',fetcher)
 await expect(downloadCatalogPlan(plan)).rejects.toThrow(/size|digest|asset/i)
 expect(await catalogDownloadStatus(plan)).toEqual({complete:false,files:1,bytes:payload.length})
 fetcher.mockImplementation(async()=>new Response(payload))
 await downloadCatalogPlan(plan)
 expect(fetcher.mock.calls.filter(([url])=>url.endsWith('model.bin'))).toHaveLength(1)
 expect(await catalogDownloadStatus(plan)).toEqual({complete:true,files:2,bytes:payload.length*2})
 expect(new Uint8Array(await readCatalogAsset(plan,plan.assets[1]))).toEqual(payload)
})
it('rejects wrong digest and cancellation without marking a partial asset ready',async()=>{
 vi.stubGlobal('fetch',vi.fn(async()=>new Response(new Uint8Array(payload.length))))
 await expect(downloadCatalogPlan(plan)).rejects.toThrow(/SHA-256/)
 expect((await catalogDownloadStatus(plan)).files).toBe(0)
 const controller=new AbortController();controller.abort()
 await expect(downloadCatalogPlan(plan,{signal:controller.signal})).rejects.toMatchObject({name:'AbortError'})
 expect(cache.size).toBe(0)
})
it('generic graph downloader and existing model resolver share exact cache identity',async()=>{
 const generic:DownloadPlan={modelId:'generic',base:'https://models.test/',assets:[{id:'model',path:'model.tflite'}]}
 const fetcher=vi.fn(async()=>new Response(payload,{headers:{'content-length':String(payload.length)}}));vi.stubGlobal('fetch',fetcher)
 await downloadCatalogPlan(generic)
 registerModelAssets('generic',['model.tflite'])
 expect(new Uint8Array(await createModelLibraryAssetResolver(generic.base).resolve(generic.assets[0]))).toEqual(payload)
 expect(fetcher).toHaveBeenCalledTimes(1)
})
it('returns a correctly named cached file for a Blob-aware runtime without fetching again',async()=>{
 const {readDownloadedModelFile}=await import('./modelStorage')
 const fetcher=vi.fn(async()=>new Response(payload));vi.stubGlobal('fetch',fetcher)
 const single:DownloadPlan={...plan,assets:[{...plan.assets[0],path:'checkpoint.litertlm'}]}
 expect(await readDownloadedModelFile(single,single.assets[0])).toBeUndefined()
 await downloadCatalogPlan(single)
 const file=await readDownloadedModelFile(single,single.assets[0]);expect(file?.name).toBe('checkpoint.litertlm');expect(new Uint8Array(await file!.arrayBuffer())).toEqual(payload);expect(fetcher).toHaveBeenCalledTimes(1)
})
