import {sha256} from '@noble/hashes/sha256';
import {bytesToHex} from '@noble/hashes/utils';
import type {IncrementalHasher} from '@lil-local/inference-core';

/** Fresh bounded-memory SHA-256 state for manifest verification. */
export function createSha256Hasher(): IncrementalHasher {
 const hash=sha256.create();
 return {update:chunk=>{hash.update(chunk);},digestHex:()=>bytesToHex(hash.digest())};
}

export type ModelFile={name:string;bytes:number;sha256:string};
export type ModelVariant={id:string;label:string;files:ModelFile[]};
export type ModelGroup={repo:string;name:string;revision:string;variants:ModelVariant[]};
export const hfCacheName='transformers-cache';
export interface HuggingFaceInventoryEntry {
 url:string;
 repo:string|null;
 revision:string|null;
 path:string;
 /** Header-reported size, not measured disk usage. Null when unknown. */
 bytes:number|null;
}
function modelUrlParts(url:string):Pick<HuggingFaceInventoryEntry,'repo'|'revision'|'path'> {
 const parsed=new URL(url);
 const match=parsed.origin==='https://huggingface.co' && /^\/([^/]+)\/([^/]+)\/resolve\/([^/]+)\/(.+)$/.exec(parsed.pathname);
 return match ? {repo:match[1]+'/'+match[2],revision:match[3],path:match[4]} : {repo:null,revision:null,path:url};
}
async function existingHfCache():Promise<Cache|undefined>{
 if(typeof caches==='undefined')throw Error('Cache Storage unavailable');
 return await caches.has(hfCacheName)?caches.open(hfCacheName):undefined;
}
/** Metadata-only listing, including unrecognized entries (not removable here). */
export async function listHuggingFaceEntries():Promise<HuggingFaceInventoryEntry[]> {
 const cache=await existingHfCache();
 if(!cache)return [];
 const entries:HuggingFaceInventoryEntry[]=[];
 for(const request of await cache.keys()){
  const response=await cache.match(request);
  if(!response)continue;
  const size=response.headers.get('content-length');
  const bytes=size!==null && /^\d+$/.test(size) && Number.isSafeInteger(Number(size)) ? Number(size):null;
  entries.push({url:request.url,...modelUrlParts(request.url),bytes});
 }
 return entries;
}
/** Remove only this URL from the Transformers cache, not sibling revisions/repositories. */
export async function removeHuggingFaceEntry(url:string):Promise<boolean>{
 if(!modelUrlParts(url).repo)throw Error('Unrecognized Hugging Face model URL');
 const cache=await existingHfCache();
 if(!cache)return false;
 let removed=false;
 for(const request of await cache.keys())if(request.url===url)removed=await cache.delete(request)||removed;
 return removed;
}
export const modelFileUrl=(group:ModelGroup,name:string)=>`https://huggingface.co/${group.repo}/resolve/${group.revision}/${name}`;
export const variantBytes=(v:ModelVariant)=>v.files.reduce((n,f)=>n+f.bytes,0);
export type ModelStatus='missing'|'partial'|'cached'|'verified';
type ModelCache={match(key:string):Promise<Response|undefined>;put(key:string,response:Response):Promise<void>;keys():Promise<readonly {url:string}[]>;delete(key:string):Promise<boolean>};
const verified=(r:Response|undefined,f:ModelFile,header:string)=>!!r&&r.headers.get(header)===f.sha256&&r.headers.get('content-length')===String(f.bytes);
async function variantStatus(group:ModelGroup,variant:ModelVariant,cache:ModelCache,header:string):Promise<ModelStatus>{
 let count=0,good=0;
 for(const f of variant.files){const r=await cache.match(modelFileUrl(group,f.name));if(r){count++;if(verified(r,f,header))good++;}}
 return good===variant.files.length?'verified':count===variant.files.length?'cached':count?'partial':'missing';
}
export async function modelCacheKeys(group:ModelGroup,cache:ModelCache){
 const prefix=`https://huggingface.co/${group.repo}/resolve/`;
 return (await cache.keys()).map(r=>r.url).filter(url=>url.startsWith(prefix));
}
export async function removeModelCache(group:ModelGroup,cache:ModelCache){
 let removed=0;for(const key of await modelCacheKeys(group,cache))if(await cache.delete(key))removed++;return removed;
}
export async function removeOlderModelCache(group:ModelGroup,cache:ModelCache){
 const prefix=`https://huggingface.co/${group.repo}/resolve/${group.revision}/`;
 let removed=0;for(const key of await modelCacheKeys(group,cache))if(!key.startsWith(prefix)&&await cache.delete(key))removed++;return removed;
}
function verifiedBody(response:Response,file:ModelFile,header:string,progress:(n:number)=>void,signal?:AbortSignal){
 if(!response.ok||!response.body)throw Error(`Download failed (${response.status}): ${file.name}`);
 const hash=createSha256Hasher();let size=0,lastProgress=0;
 const stream=response.body.pipeThrough(new TransformStream<Uint8Array,Uint8Array>({
  transform(chunk,controller){signal?.throwIfAborted();size+=chunk.byteLength;if(size>file.bytes)throw Error(`Unexpected size: ${file.name}`);hash.update(chunk);if(size-lastProgress>=1048576||size===file.bytes){lastProgress=size;progress(size);}controller.enqueue(chunk);},
  flush(){signal?.throwIfAborted();if(size!==file.bytes||hash.digestHex()!==file.sha256)throw Error(`Integrity check failed: ${file.name}`);},
 }));
 return new Response(stream,{headers:{'content-type':file.name.endsWith('.json')?'application/json':'application/octet-stream','content-length':String(file.bytes),[header]:file.sha256}});
}
/** Cache.put commits only after consuming a complete response; a failed hash,
 * truncated response or cancellation cannot replace an existing entry. Verify
 * cached lazy-load files in place first, streaming even very large DA3 shards. */
async function installModelVariant(group:ModelGroup,variant:ModelVariant,cache:ModelCache,header:string,download:(url:string)=>Promise<Response>,progress:(n:number)=>void=()=>{},signal?:AbortSignal){
 let done=0;
 for(const file of variant.files){
  signal?.throwIfAborted();const key=modelFileUrl(group,file.name);const existing=await cache.match(key);
  if(!verified(existing,file,header)){
   let installed=false;
   if(existing){
    try{await cache.put(key,verifiedBody(existing,file,header,n=>progress(done+n),signal));installed=true;}
    catch(error){signal?.throwIfAborted();if(!(error instanceof Error))throw error;}
   }
   if(!installed)await cache.put(key,verifiedBody(await download(key),file,header,n=>progress(done+n),signal));
  }
  done+=file.bytes;progress(done);
 }
}
export async function upstreamRevision(group:ModelGroup,download:typeof fetch=fetch):Promise<string>{
 const response=await download(`https://huggingface.co/api/models/${group.repo}`,{credentials:'omit',cache:'no-store'});
 if(!response.ok)throw Error(`Update check failed (${response.status})`);
 const data=await response.json() as {sha?:unknown};
 if(typeof data.sha!=='string'||!/^[a-f0-9]{40}$/.test(data.sha))throw Error('Publisher did not return a valid revision');
 return data.sha;
}

/** URL-keyed Cache Storage adapter for consumers of Transformers.js. Keeps
 * the caller's existing cache namespace and verification header if supplied. */
export function createHuggingFaceCache(options:{integrityHeader?:string}={}) {
 const header=options.integrityHeader??'x-lil-local-sha256';
 return {
  variantStatus:(group:ModelGroup,variant:ModelVariant,cache:ModelCache)=>variantStatus(group,variant,cache,header),
  installModelVariant:(group:ModelGroup,variant:ModelVariant,cache:ModelCache,download:(url:string)=>Promise<Response>,progress?:(n:number)=>void,signal?:AbortSignal)=>installModelVariant(group,variant,cache,header,download,progress,signal),
 };
}

export type AssetFile = {path:string;url:string;bytes:number;sha256:string};
export type AssetPack = {id:string;name:string;version:string;source:string;files:AssetFile[]};
export type AssetStorage={open(name:string):Promise<{match(path:string):Promise<Response|undefined>;put(path:string,response:Response):Promise<void>}>};
export type InstallerDependencies={storage:AssetStorage;fetch:(url:string)=>Promise<Response>;digest:(bytes:ArrayBuffer)=>Promise<string>};
const mime=(path:string)=>path.endsWith('.wasm')?'application/wasm':/\.(m?js)$/.test(path)?'text/javascript':path.endsWith('.css')?'text/css':path.endsWith('.json')?'application/json':'application/octet-stream';

/** Install complete, small runtime packs with consumer-owned cache identity. */
export function createVerifiedPackInstaller(policy:{cacheName:(id:string)=>string;markerPath:(id:string)=>string;integrityHeader?:string}) {
 const header=policy.integrityHeader??'x-lil-local-sha256';
async function packInstalled(pack:AssetPack,storage:AssetStorage):Promise<boolean>{
 const cache=await storage.open(policy.cacheName(pack.id));
 const marker=await cache.match(policy.markerPath(pack.id));
 if(!marker||await marker.text()!=='installed')return false;
 for(const file of pack.files){
  const saved=await cache.match(file.path);
  if(!saved||saved.headers.get(header)!==file.sha256)return false;
 }
 return true;
}
async function installPack(pack:AssetPack,deps:InstallerDependencies,onProgress:(bytes:number)=>void=()=>{},repair=false,signal?:AbortSignal):Promise<void>{
 signal?.throwIfAborted();
 if(!repair&&await packInstalled(pack,deps.storage))return;
 const cache=await deps.storage.open(policy.cacheName(pack.id));
 let done=0;
 for(const file of pack.files){
  signal?.throwIfAborted();
  const response=await deps.fetch(file.url);
  if(!response.ok)throw Error(`Download failed (${response.status}): ${file.path}`);
  const bytes=await response.arrayBuffer();
  if(bytes.byteLength!==file.bytes)throw Error(`Unexpected download size: ${file.path}`);
  if(await deps.digest(bytes)!==file.sha256)throw Error(`Download integrity check failed: ${file.path}`);
  signal?.throwIfAborted();
  await cache.put(file.path,new Response(bytes,{headers:{'content-type':mime(file.path),'content-length':String(file.bytes),[header]:file.sha256,'access-control-allow-origin':'*','cross-origin-resource-policy':'cross-origin'}}));
  done+=file.bytes;onProgress(done);
 }
 signal?.throwIfAborted();
 await cache.put(policy.markerPath(pack.id),new Response('installed'));
}
 return {packInstalled,installPack};
}
