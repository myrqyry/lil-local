import type {ModelAdapter} from './adapters/types'
import {JEVERATION_MODEL_ID,JEVERATION_MODEL_REVISION,jeverationAssetManifest} from '@lil-local/jeveration'
import type {ModelAsset,ModelManifest} from '@lil-local/inference-core'
export type DownloadAsset=ModelAsset & {gitBlobSha1?:string}
export type DownloadPlan={modelId:string;base:string;assets:DownloadAsset[]}
export const JEVERATION_CATALOG_ID='jeveration-onnx-webgpu'
export const jeverationAssetUrl=(path:string)=>`https://huggingface.co/${JEVERATION_MODEL_ID}/resolve/${JEVERATION_MODEL_REVISION}/${path}`
export const jeverationDownloadPlan:DownloadPlan={modelId:JEVERATION_CATALOG_ID,base:'https://huggingface.co/',assets:jeverationAssetManifest.map(a=>({...a,id:a.path,path:jeverationAssetUrl(a.path)}))}
export function manifestDownloadPlan(manifest:ModelManifest):DownloadPlan {return {modelId:manifest.modelId,base:'https://huggingface.co/',assets:manifest.assets.filter(a=>!a.optional)}}
export function catalogDownloadPlan(adapter:ModelAdapter,base:string):DownloadPlan|null {
 if(adapter.disabled)return null
 if(adapter.modelId===JEVERATION_CATALOG_ID)return jeverationDownloadPlan
 if(adapter.downloadManifest)return manifestDownloadPlan(adapter.downloadManifest)
 if(adapter.isPipeline||!adapter.metadata.modelPath)return null
 const paths=[...new Set([adapter.metadata.modelPath,...(adapter.graphs??[]).map(g=>g.modelPath)])]
 if(!paths.every(path=>{try{return ['http:','https:'].includes(new URL(path,new URL(base,typeof location==='undefined'?'http://localhost/':location.href)).protocol)}catch{return false}}))return null
 return {modelId:adapter.modelId,base,assets:paths.map(path=>({id:path,path}))}
}
