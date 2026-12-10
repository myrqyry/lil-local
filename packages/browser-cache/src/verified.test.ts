import {describe,it,expect,vi} from 'vitest';
import {modelFileUrl,createHuggingFaceCache,removeModelCache,upstreamRevision,removeOlderModelCache,type ModelGroup} from './verified';
const {variantStatus,installModelVariant}=createHuggingFaceCache();
const bytes=new Uint8Array([1,2,3]);
const digest='039058c6f2c0cb492c533b0a4d14ef77cc0f78abccced5287d84a1a2011cfb81';
const group:ModelGroup={repo:'Xenova/test',name:'Test',revision:'a'.repeat(40),variants:[{id:'q8',label:'Q8',files:[{name:'config.json',bytes:3,sha256:digest},{name:'onnx/model_quantized.onnx',bytes:3,sha256:digest}]}]};
const variant=group.variants[0];
function fixture(){
 const entries=new Map<string,Response>();
 const cache={match:async(key:string)=>entries.get(key)?.clone(),put:async(key:string,r:Response)=>{const data=await r.arrayBuffer();entries.set(key,new Response(data,{headers:r.headers}));},keys:async()=>[...entries.keys()].map(url=>({url})),delete:async(key:string)=>entries.delete(key)};
 return {entries,cache,fetch:vi.fn(async()=>new Response(bytes))};
}
describe('pinned Hugging Face model cache',()=>{
 it('downloads verified files under the exact Transformers cache keys and reuses them',async()=>{
  const f=fixture();expect(await variantStatus(group,variant,f.cache)).toBe('missing');
  await installModelVariant(group,variant,f.cache,f.fetch);
  expect(await variantStatus(group,variant,f.cache)).toBe('verified');
  expect([...f.entries.keys()]).toEqual(variant.files.map(file=>modelFileUrl(group,file.name)));
  await installModelVariant(group,variant,f.cache,f.fetch);expect(f.fetch).toHaveBeenCalledTimes(2);
 });
 it('detects lazy cache files and verifies rather than downloading them again',async()=>{
  const f=fixture();for(const file of variant.files)f.entries.set(modelFileUrl(group,file.name),new Response(bytes));
  expect(await variantStatus(group,variant,f.cache)).toBe('cached');
  await installModelVariant(group,variant,f.cache,f.fetch);
  expect(await variantStatus(group,variant,f.cache)).toBe('verified');expect(f.fetch).not.toHaveBeenCalled();
 });
 it('never overwrites a working cached file on an invalid download',async()=>{
  const f=fixture();const key=modelFileUrl(group,variant.files[0].name);f.entries.set(key,new Response(new Uint8Array([4,5,6])));
  f.fetch.mockImplementation(async()=>new Response(new Uint8Array([7,8,9])));
  await expect(installModelVariant(group,variant,f.cache,f.fetch)).rejects.toThrow(/integrity/i);
  expect(new Uint8Array(await f.entries.get(key)!.clone().arrayBuffer())).toEqual(new Uint8Array([4,5,6]));
  expect(await variantStatus(group,variant,f.cache)).toBe('partial');
 });
 it('keeps the pinned revision when removing only obsolete cache files',async()=>{
  const f=fixture();const pinned=modelFileUrl(group,'config.json');const old='https://huggingface.co/Xenova/test/resolve/main/config.json';const unrelated='https://huggingface.co/Xenova/other/resolve/main/config.json';
  for(const key of [pinned,old,unrelated])f.entries.set(key,new Response(bytes));
  expect(await removeOlderModelCache(group,f.cache)).toBe(1);expect([...f.entries.keys()]).toEqual([pinned,unrelated]);
 });
 it('checks publisher revision without modifying the cache',async()=>{
  const fetcher=vi.fn(async()=>new Response(JSON.stringify({sha:'b'.repeat(40)})));
  expect(await upstreamRevision(group,fetcher as typeof fetch)).toBe('b'.repeat(40));
  expect(fetcher).toHaveBeenCalledWith('https://huggingface.co/api/models/Xenova/test',expect.any(Object));
  await expect(upstreamRevision(group,(async()=>new Response(JSON.stringify({sha:'main'}))) as typeof fetch)).rejects.toThrow(/valid revision/);
 });
 it('removes only exact repository cache keys including old revisions, preserving other models and saves',async()=>{
  const f=fixture();const keys=[modelFileUrl(group,'config.json'),'https://huggingface.co/Xenova/test/resolve/main/onnx/model.onnx','https://huggingface.co/Xenova/test-other/resolve/main/config.json','https://example.com/Xenova/test/resolve/main/config.json','https://example.com/save'];
  for(const key of keys)f.entries.set(key,new Response(bytes));
  expect(await removeModelCache(group,f.cache)).toBe(2);expect([...f.entries.keys()]).toEqual(keys.slice(2));
 });
});

import {createVerifiedPackInstaller,type AssetPack} from './verified';
const pack:AssetPack={id:'demo',name:'Demo',version:'1',source:'https://example.test',files:[{path:'/runtime/a.wasm',url:'https://example.test/a.wasm',bytes:3,sha256:digest}]};
it('keeps caller-defined cache names, markers and existing integrity metadata',async()=>{
 const f=fixture();const storage={open:async(name:string)=>{expect(name).toBe('consumer-demo');return f.cache;}};
 const api=createVerifiedPackInstaller({cacheName:id=>'consumer-'+id,markerPath:id=>'/complete/'+id,integrityHeader:'x-existing-sha256'});
 await api.installPack(pack,{storage,fetch:f.fetch,digest:async()=>digest});
 expect(await api.packInstalled(pack,storage)).toBe(true);
 expect(f.entries.get('/runtime/a.wasm')?.headers.get('x-existing-sha256')).toBe(digest);
 expect(f.entries.get('/runtime/a.wasm')?.headers.get('content-type')).toBe('application/wasm');
 expect(await f.entries.get('/complete/demo')?.clone().text()).toBe('installed');
});
it('accepts an existing app-specific verified header without another download',async()=>{
 const f=fixture();for(const file of variant.files)f.entries.set(modelFileUrl(group,file.name),new Response(bytes,{headers:{'content-length':'3','x-existing-sha256':digest}}));
 const api=createHuggingFaceCache({integrityHeader:'x-existing-sha256'});
 expect(await api.variantStatus(group,variant,f.cache)).toBe('verified');
 await api.installModelVariant(group,variant,f.cache,f.fetch);expect(f.fetch).not.toHaveBeenCalled();
});


import {createManifestVerifyingAssetResolver,type ModelManifest} from '@lil-local/inference-core';
import {createSha256Hasher} from './verified';

it('verifies real incremental SHA-256 through the public manifest resolver',async()=>{
 const payload=Uint8Array.from({length:262147},(_,i)=>i%251);
 const expected=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',payload)),b=>b.toString(16).padStart(2,'0')).join('');
 const asset={id:'model',path:'model.bin',bytes:payload.length,sha256:expected};
 const manifest:ModelManifest={modelId:'test',name:'Test',version:'1',capabilities:['image-classification'],backends:{wasm:true},memory:{downloadBytes:payload.length,residentBytes:payload.length},assets:[asset]};
 const source=(data:Uint8Array)=>new ReadableStream<Uint8Array>({
  start(c){for(let i=0;i<data.length;i+=8191)c.enqueue(data.subarray(i,i+8191));c.close();}
 });
 const verify=(data:Uint8Array)=>createManifestVerifyingAssetResolver(manifest,{
  resolve:async()=>new Uint8Array(data).buffer,stream:async()=>source(data),
 },{maxSha256Bytes:1,createHasher:createSha256Hasher});
 expect(new Uint8Array(await new Response(await verify(payload).stream!(asset)).arrayBuffer())).toEqual(payload);
 expect(new Uint8Array(await verify(payload).resolve(asset))).toEqual(payload);
 const corrupt=payload.slice();corrupt[corrupt.length-1]^=1;
 await expect(new Response(await verify(corrupt).stream!(asset)).arrayBuffer()).rejects.toMatchObject({code:'ASSET_INTEGRITY_FAILED'});
 await expect(verify(corrupt).resolve(asset)).rejects.toMatchObject({code:'ASSET_INTEGRITY_FAILED'});
});
