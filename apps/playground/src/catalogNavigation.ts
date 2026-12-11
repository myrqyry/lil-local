import type { ModelAdapter } from './adapters/types'
export const MODEL_FAMILIES = ['Language', 'Speech & audio', 'Vision & image', 'Other'] as const
export type ModelFamily = typeof MODEL_FAMILIES[number]
export const FAVORITES_KEY = 'lil-local-favorites-v1'

export function modelFamily(adapter: ModelAdapter): ModelFamily {
  const tags = new Set(adapter.metadata.tags.map(tag=>tag.toLowerCase()))
  const has = (values: string[]) => values.some(value=>tags.has(value))
  // Explicit intent wins over multimodal inputs. Pipeline is an implementation, not a task.
  if(has(['llm','retrieval','reranker','decisions','language','text','encoder'])) return 'Language'
  if(has(['tts','asr','speech','audio','music','codec','voice'])) return 'Speech & audio'
  if(has(['vision','image','ocr','segmentation','detection','depth','pose','restoration'])) return 'Vision & image'
  const name = adapter.metadata.name.toLowerCase()
  if(/wav2vec|whisper|speech|audio|music|voice|tts|asr/.test(name)) return 'Speech & audio'
  if(/image|vision|ocr|segment|detect|depth|pose|clipseg|sam|yolo/.test(name)) return 'Vision & image'
  if(/text|language|embed|encoder|rerank|colbert|llm/.test(name)) return 'Language'
  return 'Other'
}
export function readFavorites(raw: string | null): string[] {
  try {
    const parsed: unknown = JSON.parse(raw ?? '[]')
    return Array.isArray(parsed) ? [...new Set(parsed.filter((id): id is string => typeof id==='string' && !!id))] : []
  } catch { return [] }
}
export function toggleFavorite(ids: readonly string[], id: string): string[] {
  return ids.includes(id) ? ids.filter(value=>value!==id) : [...ids,id]
}
export function sortCatalog(adapters: readonly ModelAdapter[], loadedId: string|null|undefined, favorites: ReadonlySet<string>, downloaded: ReadonlySet<string>): ModelAdapter[] {
  const weight = (adapter: ModelAdapter) => adapter.disabled ? 5 : adapter.modelId===loadedId ? 0 : favorites.has(adapter.modelId) ? 1 : downloaded.has(adapter.modelId) ? 2 : adapter.isPipeline ? 3 : 4
  return [...adapters].sort((a,b)=>weight(a)-weight(b))
}

export const TASK_GROUPS = [
  {label:'Text', tasks:['Chat & generate text','Multimodal chat','Identify language','Read text in images','Find related content','Create embeddings','Rerank results','Make decisions','Classify text','Check grammar','Detect private information','Check content policy']},
  {label:'Audio', tasks:['Transcribe speech','Synthesize speech','Enhance speech','Recognize sounds','Spot keywords','Detect pitch','Transcribe music','Generate music','Audio codec']},
  {label:'Images & video', tasks:['Detect objects','Track landmarks','Segment images','Interactive masks','Remove backgrounds','Estimate depth','Estimate geometry','Classify images','Visual attention','Detect lines','Upscale images','Restore images','Inpaint images','Stylize images','Translate images','Generate images']},
  {label:'Components', tasks:['Pipeline components','Other tools']},
] as const
export type ModelTask = typeof TASK_GROUPS[number]['tasks'][number]

/** Only describe exposed adapter capabilities; a graph component is not an end-to-end workflow. */
export function modelTasks(adapter: ModelAdapter): ModelTask[] {
  if(adapter.catalogVariant) return adapter.catalogVariant.tasks
  const explicit: Record<string,ModelTask[]> = {
    'gemma-4-webgpu':['Chat & generate text','Multimodal chat'],
    'lfm2.5-pipelines':['Chat & generate text','Find related content','Create embeddings','Check grammar','Check content policy'],
    'd1-omni-600m-onnx-webgpu':['Make decisions'],
    'mediapipe-language-detector':['Identify language'],
    'universal-embedding-retrieval-mediapipe':['Find related content','Create embeddings'],
    'mediapipe-vision-local':['Detect objects','Track landmarks','Classify images','Segment images','Remove backgrounds','Estimate depth'],
    'magic-touch-v2-mediapipe':['Interactive masks'],
    'pix2pix-edges2shoes-webgpu':['Translate images'],
    'jeveration-onnx-webgpu':['Generate images'],
    'neural-resonator-local':['Generate music'],
    'gtcrn-sherpa-wasm':['Enhance speech'],
    'bonsai2-2b-onnx-webgpu-candidate':['Chat & generate text'],
    'tipsv2-b14-dpt':['Estimate depth','Estimate geometry','Segment images'],
    'u2net-salient':['Visual attention','Segment images'],
    'sam2-encoder':['Pipeline components'],
    'sam2-decoder':['Pipeline components'],
    'audio_preprocessor':['Pipeline components'],
    'music_encoder':['Pipeline components'],
    'text_encoder':['Pipeline components'],
    'mapper':['Pipeline components'],
    'quantizer':['Pipeline components'],
  }
  if(Object.prototype.hasOwnProperty.call(explicit,adapter.modelId)) return explicit[adapter.modelId]
  const tags=new Set(adapter.metadata.tags.map(t=>t.toLowerCase()))
  const has=(...values:string[])=>values.some(v=>tags.has(v))
  const tasks:ModelTask[]=[]
  if(has('ocr')) tasks.push('Read text in images')
  if(has('asr')) tasks.push('Transcribe speech')
  if(has('tts')) tasks.push('Synthesize speech')
  if(has('keyword-spotting')) tasks.push('Spot keywords')
  else if(has('audio')&&has('classification','tagging')) tasks.push('Recognize sounds')
  if(has('pitch','tuner')) tasks.push('Detect pitch')
  if(has('codec')) tasks.push('Audio codec')
  if(has('music','magenta')&&has('transcription')) tasks.push('Transcribe music')
  else if(has('magenta')) tasks.push('Generate music')
  if(has('llm')) tasks.push('Chat & generate text')
  if(has('retrieval')) tasks.push('Find related content')
  if(has('embedding','embeddings')) tasks.push('Create embeddings')
  if(has('reranker')) tasks.push('Rerank results')
  if(has('decisions')) tasks.push('Make decisions')
  if(has('privacy','ner')) tasks.push('Detect private information')
  if(has('policy','compliance')) tasks.push('Check content policy')
  if(has('grammar','spellcheck')) tasks.push('Check grammar')
  if(has('classification')&&!has('audio','vision','image')) tasks.push('Classify text')
  if(has('detection')) tasks.push('Detect objects')
  if(has('pose')) tasks.push('Track landmarks')
  if(has('segmentation')) tasks.push('Segment images')
  if(has('matting')) tasks.push('Remove backgrounds')
  if(has('depth')) tasks.push('Estimate depth')
  if(has('geometry')) tasks.push('Estimate geometry')
  if(has('saliency')) tasks.push('Visual attention')
  if(has('line-detection')) tasks.push('Detect lines')
  if(has('classification')&&has('vision','image')) tasks.push('Classify images')
  if(has('super-resolution')||/super resolution/i.test(adapter.metadata.name)) tasks.push('Upscale images')
  else if(has('enhancement','restoration','denoising')) tasks.push('Restore images')
  if(has('inpainting')) tasks.push('Inpaint images')
  if(has('creative')) tasks.push('Stylize images')
  return tasks.length ? tasks : ['Other tools']
}

export function nextModelStep(state:{
 selected:boolean; loaded:boolean; pipeline:boolean; unavailable:boolean; busy:boolean; stored:boolean;
 inputKinds:readonly string[]
}):string {
 if(!state.selected) return 'Choose a task in the library, then select a model.'
 if(state.unavailable) return 'This model is not available for inference. Inspect its evidence or choose another model.'
 if(state.pipeline) return 'Open the workspace to select a model and configure its inputs.'
 if(state.busy) return 'The runtime is busy; progress appears in this workspace.'
 if(!state.loaded) return state.stored?'Select Load model to prepare the downloaded weights.':'Select Download & load to fetch and prepare the model.'
 const prompts=state.inputKinds.map(k=>k==='image'?'Choose an image':k==='audio'?'Choose an audio file':'Fill in the input fields')
 return (prompts.length?prompts.join('. ')+'. Then select Run inference.':'Select Run inference to execute the model.')+' For a quick synthetic check, use Preflight.'
}

export function pipelinePreset(id:string,task?:ModelTask):string|undefined {
 if(!task)return
 const presets:Record<string,Partial<Record<ModelTask,string>>> = {
  'mediapipe-vision-local':{'Detect objects':'object','Track landmarks':'face','Classify images':'classifier','Segment images':'semantic','Remove backgrounds':'person','Estimate depth':'depthV2'},
  'lfm2.5-pipelines':{'Chat & generate text':'lfm2.5-1.2b-instruct','Find related content':'lfm2.5-colbert-350m','Create embeddings':'lfm2.5-encoder-230m','Check grammar':'lfm2.5-encoder-350m-spellchecker','Check content policy':'lfm2.5-encoder-350m-policy-linter'},
  'gemma-4-webgpu':{'Multimodal chat':'full','Chat & generate text':'e2b'}
 }
 return presets[id]?.[task]
}

export function catalogTitle(adapter:ModelAdapter):string {
 if(adapter.catalogVariant) return adapter.metadata.name
 const names:Record<string,string>={
  'gemma-4-webgpu':'Gemma 4',
  'qwen3-tts':'Qwen3-TTS',
  'lfm2.5-pipelines':'LFM2.5',
  'd1-omni-600m-onnx-webgpu':'D1 Omni 600M · WebGPU',
  'pix2pix-edges2shoes-webgpu':'Pix2Pix · edges2shoes',
  'nemotron-3.5-asr-onnx-int4':'Nemotron 3.5 · INT4',
  'parakeet-tdt-0.6b-mediapipe':'Parakeet TDT · MediaPipe',
  'yamnet-mediapipe':'YAMNet',
  'universal-embedding-retrieval-mediapipe':'Universal Embedder',
  'mediapipe-vision-local':'Live Vision',
  'magic-touch-v2-mediapipe':'MagicTouch V2',
  'mediapipe-language-detector':'MediaPipe Language Detector',
 }
 return names[adapter.modelId]??adapter.metadata.name.replace(/\s+—\s+(Speech Recognition|Object Detection|Image Embedding|Super Resolution|Image Inpainting|Depth|Head Pose|Face Detection|BG Removal)$/i,'')
}

/** Same resolution semantics as the model library, but no fetching on discovery. */
export function modelFileLinks(adapter:ModelAdapter,base:string,origin:string):{label:string;url:string}[] {
 const files=adapter.catalogAssets??(!adapter.isPipeline&&adapter.metadata.modelPath?[
  {label:'Model file',path:adapter.metadata.modelPath},
  ...(adapter.graphs??[]).map(graph=>({label:graph.name,path:graph.modelPath}))
 ]:[])
 return files.flatMap(file=>{
  try {const url=new URL(file.path,new URL(base,origin));return ['http:','https:'].includes(url.protocol)?[{label:file.label,url:url.href}]:[]}
  catch{return []}
 })
}

export function modelMatchesSearch(adapter:ModelAdapter,query:string):boolean {
 const term=query.trim().toLowerCase()
 if(!term)return true
 const fields=[catalogTitle(adapter),adapter.metadata.name,adapter.modelId,...modelTasks(adapter)]
 if(!adapter.catalogVariant) fields.push(adapter.metadata.description,...adapter.metadata.tags)
 return fields.some(field=>field.toLowerCase().includes(term))
}
