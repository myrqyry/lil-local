import manifest from './assets.json'
import conditional from './conditional-assets.json'
import dense from './dense-assets.json'
import { checkAbort } from './lifecycle'

export const JEVERATION_MODEL_ID = manifest.repository
export const JEVERATION_MODEL_REVISION = manifest.revision
export const JEVERATION_MODEL_BYTES = manifest.totalBytes
export type JeverationAssets = (path: string, signal: AbortSignal) => Promise<Uint8Array>
export const jeverationAssetManifest = Object.freeze(manifest.assets.map(a=>Object.freeze({...a})))

export const jeverationConditionalAssetManifest = Object.freeze(conditional.map(a=>Object.freeze({...a,gitBlobSha1:undefined})))

export const jeverationDenseAssetManifest = Object.freeze(dense.map(a=>Object.freeze({...a,gitBlobSha1:undefined})))

export async function verifiedAsset(read: JeverationAssets, path: string, signal: AbortSignal): Promise<Uint8Array<ArrayBuffer>> {
  const a=jeverationAssetManifest.find(a=>a.path===path)??jeverationConditionalAssetManifest.find(a=>a.path===path)??jeverationDenseAssetManifest.find(a=>a.path===path)
  if(!a)throw new Error('Unknown Jeveration asset: '+path)
  checkAbort(signal)
  const raw=await read(path,signal)
  checkAbort(signal)
  if(raw.byteLength!==a.bytes)throw new Error('Jeveration asset size mismatch: '+path)
  // Do not copy large, already-owned ArrayBuffers. Reader transfers ownership.
  const bytes=raw.buffer instanceof ArrayBuffer && raw.byteOffset===0 && raw.byteLength===raw.buffer.byteLength
    ? raw as Uint8Array<ArrayBuffer> : new Uint8Array(raw)
  let input=bytes
  if(!a.sha256){
    const prefix=new TextEncoder().encode('blob '+a.bytes+'\0')
    input=new Uint8Array(prefix.length+bytes.length)
    input.set(prefix);input.set(bytes,prefix.length)
  }
  const digest=Array.from(new Uint8Array(await crypto.subtle.digest(a.sha256?'SHA-256':'SHA-1',input)),v=>v.toString(16).padStart(2,'0')).join('')
  checkAbort(signal)
  if(digest!==(a.sha256??a.gitBlobSha1))throw new Error('Jeveration asset digest mismatch: '+path)
  return bytes
}
