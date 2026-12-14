import type {DownloadAsset,DownloadPlan} from './catalogDownload'
import {
  InferenceError,
  createHttpAssetResolver,
  createManifestVerifyingAssetResolver,
  type AssetIntegrityVerificationOptions,
  type AssetRequestOptions,
  type AssetResolver,
  type ModelAsset,
  type ModelManifest,
} from '@lil-local/inference-core'
import { createSha256Hasher } from '@lil-local/browser-cache/verified'

const CACHE_NAME = 'lil-tart-model-library-v1'
const CACHE_PATH = '/__lil_tart_model_cache__/'
const assetOwners = new Map<string, string>()

export interface StoredModelInfo {
  modelId: string
  bytes: number
  assets: number
  unverified?: boolean
  unknownSizeAssets?: number
}

export interface ModelLibraryIntegrityOptions {
  manifest: ModelManifest
  verificationOptions?: AssetIntegrityVerificationOptions
}

function pageBase(): string {
  if (typeof document !== 'undefined' && document.baseURI) return document.baseURI
  if (typeof location !== 'undefined') return location.href
  return 'http://localhost/'
}

function cacheStorage(): CacheStorage | null {
  return typeof caches === 'undefined' ? null : caches
}

function cacheKey(modelId: string, assetUrl: string): Request {
  const origin = new URL(pageBase()).origin
  const url = new URL(`${CACHE_PATH}${encodeURIComponent(modelId)}/${encodeURIComponent(assetUrl)}`, origin)
  return new Request(url.href)
}

function modelIdFromRequest(request: Request): string | null {
  const pathname = new URL(request.url).pathname
  if (!pathname.startsWith(CACHE_PATH)) return null
  const encoded = pathname.slice(CACHE_PATH.length).split('/')[0]
  return encoded ? decodeURIComponent(encoded) : null
}

function resolvedAssetUrl(path: string, base: string): string {
  return new URL(path, new URL(base, pageBase())).href
}

function normalizeBase(base: string): string {
  return new URL(base, pageBase()).href
}

// Membership follows the resolver's exact URL semantics, including absolute,
// root-relative and slash-less paths. Old entries may lack the original path;
// recover it from registered assets when possible, otherwise preserve the bytes
// as unverified rather than guessing that they are safe to delete.
function belongsToBase(response: Response | undefined, modelId: string, base: string): boolean | null {
  const assetUrl = response?.headers.get('x-lil-tart-asset-url')
  if (!assetUrl) return null
  try {
    const target = normalizeBase(base)
    const path = response?.headers.get('x-lil-tart-asset-path')
    if (path) return resolvedAssetUrl(path, target) === assetUrl

    const recordedBase = response?.headers.get('x-lil-tart-base')
    const candidates = [...assetOwners].filter(([, owner]) => owner === modelId)
    // A currently registered path resolving to this key proves reachability even
    // when the cache predates path/base metadata.
    if (candidates.some(([candidate]) => resolvedAssetUrl(candidate, target) === assetUrl)) return true
    if (recordedBase) {
      if (normalizeBase(recordedBase) === target) return true
      if (candidates.some(([candidate]) => resolvedAssetUrl(candidate, recordedBase) === assetUrl)) return false
    }
    return null
  } catch {
    return null
  }
}

export function registerModelAssets(modelId: string, paths: readonly string[]): void {
  for (const path of paths) {
    if (!path) continue
    assetOwners.set(path, modelId)
  }
}

export function createModelLibraryAssetResolver(
  base: string,
  integrity?: ModelLibraryIntegrityOptions,
): AssetResolver {
  const inner = createHttpAssetResolver(base)
  const verifiedSource = integrity
    ? createManifestVerifyingAssetResolver(
        integrity.manifest,
        inner,
        integrity.verificationOptions,
      )
    : inner

  async function verifyCached(asset: ModelAsset, value: ArrayBuffer): Promise<ArrayBuffer> {
    if (!integrity) return value
    return createManifestVerifyingAssetResolver(
      integrity.manifest,
      { resolve: async () => value },
      integrity.verificationOptions,
    ).resolve(asset)
  }

  async function resolve(asset: ModelAsset, options?: AssetRequestOptions): Promise<ArrayBuffer> {
    const owner = assetOwners.get(asset.path) ?? assetOwners.get(asset.id)
    const storage = cacheStorage()
    if (!owner || !storage) return verifiedSource.resolve(asset, options)

    const assetUrl = resolvedAssetUrl(asset.path, base)
    const key = cacheKey(owner, assetUrl)

    let cache: Cache | null = null
    try {
      cache = await storage.open(CACHE_NAME)
    } catch {
      cache = null
    }

    if (cache) {
      const activeCache = cache
      let cached: Response | undefined
      try {
        cached = await activeCache.match(key)
      } catch {
        cache = null
      }

      if (cached) {
        let cachedBytes: ArrayBuffer | null = null
        try {
          cachedBytes = await cached.arrayBuffer()
        } catch {
          // A cached body that can no longer be read is unusable storage, not
          // an integrity verdict. Evict it and recover from the verified source.
          try {
            await activeCache.delete(key)
          } catch {
            cache = null
          }
        }

        if (cachedBytes) {
          try {
            return await verifyCached(asset, cachedBytes)
          } catch (error) {
            if (!(error instanceof InferenceError) || error.code !== 'ASSET_INTEGRITY_FAILED') {
              throw error
            }

            // Only an actual integrity verdict proves readable bytes are
            // poisoned. Eviction failure degrades persistence, not the verified
            // fresh-fetch path below.
            try {
              await activeCache.delete(key)
            } catch {
              cache = null
            }
          }
        }
      }
    }

    // Integrity-aware callers verify fresh bytes before they are persisted.
    const fresh = await verifiedSource.resolve(asset, options)
    if (cache) {
      try {
        await cache.put(
          key,
          new Response(fresh, {
            headers: {
              'content-type': asset.mimeType ?? 'application/octet-stream',
              'x-lil-tart-bytes': String(fresh.byteLength),
              'x-lil-tart-model-id': owner,
              'x-lil-tart-asset-url': assetUrl,
              'x-lil-tart-base': normalizeBase(base),
              'x-lil-tart-asset-path': asset.path,
            },
          }),
        )
      } catch {
        // Persistent storage is optional; the fresh model can still run.
      }
    }
    return fresh
  }

  return {
    resolve,
    stream: async (asset, options) => {
      const value = await resolve(asset, options)
      return new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(new Uint8Array(value))
          controller.close()
        },
      })
    },
  }
}

/** Stage a pinned checkpoint into the existing model library without a whole
 * ArrayBuffer or tee. Cache.put publishes only after the verified body reaches
 * EOF; the engine subsequently reads the committed response as a stream.
 * Storage failure is explicit, rather than silently downloading twice. */
export async function openVerifiedModelStream(
  base: string,
  manifest: ModelManifest,
  path: string,
  options?: AssetRequestOptions,
): Promise<ReadableStream<Uint8Array>> {
  const asset = manifest.assets.find(candidate => candidate.path === path)
  if (!asset || !asset.bytes || !asset.sha256 || !/^[a-f0-9]{64}$/i.test(asset.sha256)) {
    throw new Error('Streaming model cache requires an exact pinned manifest path, byte length and SHA-256')
  }
  options?.signal?.throwIfAborted()
  const storage = cacheStorage()
  if (!storage) throw new Error('Browser model storage is unavailable')
  const cache = await storage.open(CACHE_NAME)
  const assetUrl = resolvedAssetUrl(path, base)
  const key = cacheKey(manifest.modelId, assetUrl)
  const digest = asset.sha256.toLowerCase()
  const matches = (response: Response | undefined) => response?.body
    && response.headers.get('x-lil-local-sha256') === digest
    && response.headers.get('x-lil-tart-bytes') === String(asset.bytes)
  let saved = await cache.match(key)
  options?.signal?.throwIfAborted()
  if (matches(saved)) return saved!.body!
  // Do not delete older bytes before a verified replacement has committed.
  // A single consumer provides backpressure all the way to the network.
  const resolver = createManifestVerifyingAssetResolver(
    manifest, createHttpAssetResolver(normalizeBase(base)), { createHasher: createSha256Hasher },
  )
  const stream = await resolver.stream!(asset, options)
  try {
    await cache.put(key, new Response(stream, { headers: {
      'content-type': asset.mimeType ?? 'application/octet-stream',
      'x-lil-tart-bytes': String(asset.bytes),
      'x-lil-tart-model-id': manifest.modelId,
      'x-lil-tart-asset-url': assetUrl,
      'x-lil-tart-base': normalizeBase(base),
      'x-lil-tart-asset-path': path,
      'x-lil-local-sha256': digest,
    } }))
  } catch (error) {
    if (!stream.locked) await stream.cancel(error).catch(() => undefined)
    throw error
  }
  options?.signal?.throwIfAborted()
  saved = await cache.match(key)
  if (!matches(saved)) throw new Error('Verified model was not retained by browser storage')
  return saved!.body!
}

export async function listStoredModels(base: string, strict = false): Promise<StoredModelInfo[]> {
  return collectStoredModels(base, true, strict)
}

// Lists unreachable and unverified legacy entries without deleting them. The
// free-text ModelRunner leaves them for deliberate removal. The fixed-base LFM
// panel also calls pruneSupersededModelCaches after loading; that removes only
// proven orphans for its model. Unverified entries are retained in both paths.
export async function listOrphanedModels(base: string, strict = false): Promise<StoredModelInfo[]> {
  return collectStoredModels(base, false, strict)
}

async function collectStoredModels(base: string, keepMatching: boolean, strict: boolean): Promise<StoredModelInfo[]> {
  const storage = cacheStorage()
  if (!storage) { if (strict) throw new Error('Cache Storage unavailable'); return [] }

  try {
    if (strict && !await storage.has(CACHE_NAME)) return []
    const cache = await storage.open(CACHE_NAME)
    const requests = await cache.keys()
    const models = new Map<string, StoredModelInfo>()

    for (const request of requests) {
      const modelId = modelIdFromRequest(request)
      if (!modelId) continue
      const response = await cache.match(request)
      const matches = belongsToBase(response, modelId, base)
      if (keepMatching ? matches !== true : matches === true) continue
      const size = response?.headers.get('x-lil-tart-bytes')
      const bytes = size != null && /^\d+$/.test(size) && Number.isSafeInteger(Number(size)) ? Number(size) : null
      const current = models.get(modelId) ?? { modelId, bytes: 0, assets: 0 }
      current.bytes += bytes ?? 0
      if (bytes === null) current.unknownSizeAssets = (current.unknownSizeAssets ?? 0) + 1
      current.assets += 1
      if (matches === null) current.unverified = true
      models.set(modelId, current)
    }

    return [...models.values()].sort((a, b) => a.modelId < b.modelId ? -1 : a.modelId > b.modelId ? 1 : 0)
  } catch (error) {
    if (strict) throw error
    return []
  }
}

// Reclaims proven orphans for one model relative to the supplied base. This is
// currently called only by the fixed-base LFM panel. Another panel using the same
// model id at a different base would share this deletion scope. Unknown legacy
// entries are never pruned. Returns how many entries were removed.
export async function pruneSupersededModelCaches(modelId: string, base: string): Promise<number> {
  const storage = cacheStorage()
  if (!storage) return 0

  try {
    const cache = await storage.open(CACHE_NAME)
    const requests = await cache.keys()
    let removed = 0
    for (const request of requests) {
      if (modelIdFromRequest(request) !== modelId) continue
      const response = await cache.match(request)
      if (belongsToBase(response, modelId, base) !== false) continue
      if (await cache.delete(request)) removed += 1
    }
    return removed
  } catch {
    // Storage may be unavailable or blocked.
    return 0
  }
}

// Base-scoped removal. A model id can hold entries under more than one base, so
// every delete must say which ones it means: otherwise a "reclaim the previous
// base" action also destroys the live copy.
export async function removeStoredModel(modelId: string, base: string): Promise<void> {
  await removeMatching(modelId, base, true)
}

export async function removeOrphanedModel(modelId: string, base: string): Promise<void> {
  await removeMatching(modelId, base, false)
}

async function removeMatching(modelId: string, base: string, keepMatching: boolean): Promise<void> {
  const storage = cacheStorage()
  if (!storage) return

  try {
    const cache = await storage.open(CACHE_NAME)
    const requests = await cache.keys()
    for (const request of requests) {
      if (modelIdFromRequest(request) !== modelId) continue
      const response = await cache.match(request)
      const matches = belongsToBase(response, modelId, base)
      if (matches !== keepMatching) continue
      await cache.delete(request)
    }
  } catch {
    // Storage may be unavailable or blocked.
  }
}

export async function clearStoredModels(): Promise<void> {
  const storage = cacheStorage()
  if (!storage) return
  try {
    await storage.delete(CACHE_NAME)
  } catch {
    // Storage may be unavailable or blocked.
  }
}

// Catalog acquisition uses the same exact cache keys as model loading. A
// complete response is committed atomically by Cache.put; no inference or
// entire multi-gigabyte buffer is needed. Unpinned generic graphs are stored
// as observed bytes, not described as publisher-verified.
function downloadMatches(response:Response|undefined,asset:DownloadAsset):boolean {
 if(!response?.body)return false
 if(asset.bytes!==undefined&&response.headers.get('x-lil-tart-bytes')!==String(asset.bytes))return false
 if(asset.sha256)return response.headers.get('x-lil-local-sha256')===asset.sha256.toLowerCase()
 if(asset.gitBlobSha1)return response.headers.get('x-lil-catalog-git-sha1')===asset.gitBlobSha1.toLowerCase()
 return response.headers.get('x-lil-catalog-ready')==='1'||response.headers.has('x-lil-tart-bytes')
}
export async function catalogDownloadStatus(plan:DownloadPlan):Promise<{complete:boolean;files:number;bytes:number}> {
 const storage=cacheStorage();if(!storage||!await storage.has(CACHE_NAME))return {complete:false,files:0,bytes:0}
 const cache=await storage.open(CACHE_NAME);let files=0,bytes=0
 for(const asset of plan.assets){
  const response=await cache.match(cacheKey(plan.modelId,resolvedAssetUrl(asset.path,plan.base)))
  if(downloadMatches(response,asset)){files++;bytes+=Number(response!.headers.get('x-lil-tart-bytes'))||0}
 }
 return {complete:plan.assets.length>0&&files===plan.assets.length,files,bytes}
}
export async function readCatalogAsset(plan:DownloadPlan,asset:DownloadAsset,signal?:AbortSignal):Promise<ArrayBuffer>{
 signal?.throwIfAborted();const storage=cacheStorage();if(!storage)throw Error('Model storage unavailable')
 const response=await (await storage.open(CACHE_NAME)).match(cacheKey(plan.modelId,resolvedAssetUrl(asset.path,plan.base)))
 if(!downloadMatches(response,asset))throw Error('Missing downloaded asset: '+asset.id)
 const bytes=await response!.arrayBuffer();signal?.throwIfAborted();return bytes
}
/** A cached single-file model can be consumed by Blob-aware engines without
 * a second publisher request or a whole ArrayBuffer in JS. */
export async function readDownloadedModelFile(plan:DownloadPlan,asset:DownloadAsset,signal?:AbortSignal):Promise<File|undefined>{
 signal?.throwIfAborted();const storage=cacheStorage();if(!storage||!await storage.has(CACHE_NAME))return undefined
 const response=await (await storage.open(CACHE_NAME)).match(cacheKey(plan.modelId,resolvedAssetUrl(asset.path,plan.base)))
 if(!downloadMatches(response,asset))return undefined
 const blob=await response!.blob();signal?.throwIfAborted()
 if(asset.bytes!==undefined&&blob.size!==asset.bytes)throw Error('Cached model size changed: '+asset.id)
 return new File([blob],new URL(asset.path,normalizeBase(plan.base)).pathname.split('/').pop()!,{type:'application/octet-stream'})
}
export async function downloadCatalogPlan(plan:DownloadPlan,options:{signal?:AbortSignal;progress?:(value:{loadedBytes:number;totalBytes?:number;files:number;totalFiles:number})=>void}={}):Promise<void>{
 const {signal,progress}=options;const storage=cacheStorage();if(!storage)throw Error('Browser model storage unavailable')
 if(!plan.assets.length)throw Error('No downloadable assets')
 const cache=await storage.open(CACHE_NAME);const totalBytes=plan.assets.every(a=>a.bytes!==undefined)?plan.assets.reduce((n,a)=>n+a.bytes!,0):undefined
 let done=0,files=0
 const emit=(n=0)=>progress?.({loadedBytes:done+n,totalBytes,files,totalFiles:plan.assets.length})
 for(const asset of plan.assets){
  signal?.throwIfAborted();const url=resolvedAssetUrl(asset.path,plan.base),key=cacheKey(plan.modelId,url)
  const existing=await cache.match(key)
  if(downloadMatches(existing,asset)){done+=Number(existing!.headers.get('x-lil-tart-bytes'))||0;files++;emit();continue}
  const response=await fetch(url,{signal,credentials:'omit'});if(!response.ok||!response.body)throw Error(`Download failed (${response.status}): ${asset.id}`)
  if(response.headers.get('content-type')?.includes('text/html')){await response.body.cancel();throw Error('Publisher returned HTML instead of model data: '+asset.id)}
  const hash=asset.sha256?createSha256Hasher():undefined
  // The six Git blob SHA-1 assets are small JSON files. Bound this legacy
  // digest path so it can never buffer a weight shard.
  if(asset.gitBlobSha1&&(!asset.bytes||asset.bytes>4*1024*1024)){await response.body.cancel();throw Error('Unsupported large Git blob digest')}
  const small:Uint8Array<ArrayBuffer>[]=[];let size=0,last=0
  const length=response.headers.get('content-length');const declared=asset.bytes??(length&&/^\d+$/.test(length)&&!response.headers.get('content-encoding')?Number(length):undefined)
  const stream=response.body.pipeThrough(new TransformStream<Uint8Array,Uint8Array>({
   transform(chunk,controller){signal?.throwIfAborted();size+=chunk.byteLength;if(declared!==undefined&&size>declared)throw Error('Unexpected size: '+asset.id);hash?.update(chunk);if(asset.gitBlobSha1)small.push(new Uint8Array(chunk));if(size-last>=1048576){last=size;emit(size)}controller.enqueue(chunk)},
   async flush(){signal?.throwIfAborted();if(!size||(declared!==undefined&&size!==declared))throw Error('Incomplete asset: '+asset.id);if(hash&&hash.digestHex()!==asset.sha256?.toLowerCase())throw Error('SHA-256 mismatch: '+asset.id);if(asset.gitBlobSha1){const prefix=new TextEncoder().encode('blob '+size+'\0'),input=new Uint8Array(prefix.length+size);input.set(prefix);let offset=prefix.length;for(const chunk of small){input.set(chunk,offset);offset+=chunk.length}const digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-1',input)),v=>v.toString(16).padStart(2,'0')).join('');if(digest!==asset.gitBlobSha1.toLowerCase())throw Error('Git blob digest mismatch: '+asset.id)}signal?.throwIfAborted();emit(size)}
  }))
  const headers:Record<string,string>={'content-type':asset.mimeType??'application/octet-stream','x-lil-tart-model-id':plan.modelId,'x-lil-tart-asset-url':url,'x-lil-tart-base':normalizeBase(plan.base),'x-lil-tart-asset-path':asset.path,'x-lil-catalog-ready':'1'}
  if(declared!==undefined)headers['x-lil-tart-bytes']=String(declared)
  if(asset.sha256)headers['x-lil-local-sha256']=asset.sha256.toLowerCase()
  if(asset.gitBlobSha1)headers['x-lil-catalog-git-sha1']=asset.gitBlobSha1.toLowerCase()
  try{await cache.put(key,new Response(stream,{headers}))}catch(error){if(!stream.locked)await stream.cancel(error).catch(()=>undefined);throw error}
  signal?.throwIfAborted();done+=size;files++;emit()
 }
 if(!(await catalogDownloadStatus(plan)).complete)throw Error('Download was not retained by browser storage')
}
