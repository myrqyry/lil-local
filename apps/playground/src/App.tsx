import ModelRunner from './components/ModelRunner'
import type { ModelTask } from './catalogNavigation'
import { MEDIAPIPE_VISION_MODELS } from '@lil-local/vision-mediapipe'
import { DEPTH_ANYTHING_V2 } from '@lil-local/depth-estimation'
import { LANGUAGE_DETECTOR_MODEL } from '@lil-local/text-mediapipe'
import { D1_MODEL_ID, D1_MODEL_REVISION } from '@lil-local/decision-onnx'
import { MODEL_ROOT as NEMOTRON_ROOT } from '@lil-local/nemotron-asr'
import { YAMNET_MODEL, PARAKEET_MODEL_URL } from '@lil-local/audio-mediapipe'
import { EMBEDDING_GEMMA2_TEXT_270M } from '@lil-local/retrieval-mediapipe'
import { gemma4E2bManifest,gemma4E4bManifest,gemma4E4bGpuManifest,gemma4E2bWebManifest,gemma4E4bWebManifest } from '@lil-local/text-gen/litertlm'
import { lfm2_5InstructManifest,lfm2_5ThinkingManifest } from '@lil-local/text-gen'
import { encoder230mManifest,encoderSpellcheckerManifest,encoderPolicyLinterManifest } from '@lil-local/encoder'
import { colbertManifest } from '@lil-local/retrieval'
import { QWEN3_TTS_UPSTREAM_REPOSITORY,QWEN3_TTS_UPSTREAM_REVISION } from "@lil-local/qwen3-tts"
import type { ModelManifest } from '@lil-local/inference-core'
import { Qwen3TtsPanel } from './components/Qwen3TtsPanel'
import { LfmPipelinePanel } from './components/LfmPipelinePanel'
import { Gemma4Panel } from './components/Gemma4Panel'
import { D1DecisionPanel } from './components/D1DecisionPanel'
import { JeverationPanel } from './components/JeverationPanel'
import { JEVERATION_MODEL_ID, JEVERATION_MODEL_REVISION } from '@lil-local/jeveration'
import { Pix2PixPanel } from './components/Pix2PixPanel'
import { NeuralResonatorPanel } from './components/NeuralResonatorPanel'
import { SupertonicPanel } from './components/SupertonicPanel'
import { GtcrnPanel } from './components/GtcrnPanel'
import { BarkNativePanel } from './components/BarkNativePanel'
import { NemotronAsrPanel } from './components/NemotronAsrPanel'
import { ParakeetAsrPanel } from './components/ParakeetAsrPanel'
import { MediaPipeAudioClassifierPanel } from './components/MediaPipeAudioClassifierPanel'
import { MediaPipeVisionPanel } from './components/MediaPipeVisionPanel'
import { MediaPipeLanguagePanel } from './components/MediaPipeLanguagePanel'
import { MediaPipeInteractivePanel } from './components/MediaPipeInteractivePanel'
import { MediaPipeRetrievalPanel } from './components/MediaPipeRetrievalPanel'
import { registeredAdapters } from './adapters/registry'
import type { ModelAdapter } from './adapters/types'

const languageDetectionEntry: ModelAdapter = {
  modelId:'mediapipe-language-detector',
  metadata:{
    name:'Language Detector · MediaPipe Text',
    description:'Local text language identification with scored ISO language codes; SHA-verified 315 KB model and explicit WebGL/CPU choice.',
    modelPath:'',tags:['language','identification','text','mediapipe','multilingual','pipeline'],
  },
  inputSpecs:[],outputSpecs:[],isPipeline:true,
  prepareInputs:()=>({}),parseOutputs:async()=>({}),
}

const universalRetrieverEntry: ModelAdapter = {
  modelId: 'universal-embedding-retrieval-mediapipe',
  metadata: {
    name: 'Universal Embedder · MediaPipe Search',
    description: 'One caller-selected LiteRT-LM model for text/image/audio embeddings and an in-memory semantic index. Local WebGPU; model selection required.',
    modelPath: '',
    tags: ['retrieval', 'embedding', 'text', 'image', 'audio', 'mediapipe', 'webgpu', 'pipeline'],
  },
  inputSpecs: [],
  outputSpecs: [],
  isPipeline: true,
  prepareInputs: () => ({}),
  parseOutputs: async () => ({}),
}

const ttsEntry: ModelAdapter = {
  modelId: 'qwen3-tts',
  metadata: { name: 'Qwen3-TTS (Speech Synthesis)', description: 'Multilingual TTS via 3-graph pipeline', modelPath: '', tags: ['tts', 'pipeline'] },
  inputSpecs: [],
  outputSpecs: [],
  isPipeline: true,
  prepareInputs: () => ({}),
  parseOutputs: async () => ({}),
}

const gemmaEntry: ModelAdapter = {
  modelId: 'gemma-4-webgpu',
  metadata: {
    name: 'Gemma 4 · Browser Inference',
    description: 'Local Gemma 4 through one LiteRT-LM worker: full E2B text/image/WAV audio (GPU vision, CPU audio), plus smaller optimized E2B/E4B text-only variants.',
    modelPath: '', tags: ['gemma', 'llm', 'webgpu', 'vision', 'audio', 'local', 'pipeline'],
  },
  inputSpecs: [], outputSpecs: [], isPipeline: true,
  prepareInputs: () => ({}), parseOutputs: async () => ({}),
}

const lfmEntry: ModelAdapter = {
  modelId: 'lfm2.5-pipelines',
  metadata: { name: 'LFM2.5 Pipelines', description: 'LFM2.5 text generation, ColBERT retrieval, and encoders via shared pipelines', modelPath: '', tags: ['llm', 'retrieval', 'encoder', 'pipeline'] },
  inputSpecs: [],
  outputSpecs: [],
  isPipeline: true,
  prepareInputs: () => ({}),
  parseOutputs: async () => ({}),
}

const d1Entry: ModelAdapter = {
  modelId: 'd1-omni-600m-onnx-webgpu',
  metadata: {
    name: 'D1 Omni 600M (WebGPU Decisions)',
    description: 'Opt-in Q8 ONNX text-only System One decisions using ONNX Runtime Web. Browser qualification pending.',
    modelPath: '',
    tags: ['language', 'decisions', 'onnx', 'webgpu', 'pipeline'],
  },
  inputSpecs: [],
  outputSpecs: [],
  isPipeline: true,
  prepareInputs: () => ({}),
  parseOutputs: async () => ({}),
}

const jeverationEntry:ModelAdapter={
 modelId:'jeveration-onnx-webgpu',
 metadata:{name:'Jeveration · Local image generation',description:'Single-pass 512×512 text-to-image. Pinned INT8 ONNX graphs, local directory, dedicated WebGPU worker.',modelPath:'',tags:['image','image-generation','onnx','webgpu','pipeline','local-file']},
 inputSpecs:[],outputSpecs:[],isPipeline:true,prepareInputs:()=>({}),parseOutputs:async()=>({}),
 catalogAssets:[{label:'Model files',path:'https://huggingface.co/'+JEVERATION_MODEL_ID+'/tree/'+JEVERATION_MODEL_REVISION}],
}
const pix2pixEntry: ModelAdapter = {
  modelId: 'pix2pix-edges2shoes-webgpu',
  metadata: {
    name: 'Pix2Pix · edges2shoes (Local WebGPU)',
    description: 'Choose verified folded weights from disk and run the official edges2shoes U-Net through the custom Rust/Wasm WebGPU runtime.',
    modelPath: '',
    tags: ['image', 'image-edit', 'pix2pix', 'webgpu', 'pipeline', 'local-file'],
  },
  inputSpecs: [],
  outputSpecs: [],
  isPipeline: true,
  prepareInputs: () => ({}),
  parseOutputs: async () => ({}),
}

const nemotronAsrEntry: ModelAdapter = {
  modelId: 'nemotron-3.5-asr-onnx-int4',
  metadata: { name: 'Nemotron 3.5 · Browser ASR (ONNX INT4)', description: 'Experimental local browser transcription · WebGPU or WASM · explicit download; microphone & audio files', modelPath: '', tags: ['audio', 'asr', 'onnx', 'webgpu', 'pipeline'] },
  inputSpecs: [], outputSpecs: [], isPipeline: true,
  prepareInputs: () => ({}), parseOutputs: async () => ({}),
}

const yamNetEntry: ModelAdapter = {
  modelId: 'yamnet-mediapipe',
  metadata: {
    name: 'YAMNet · MediaPipe Audio Classification',
    description: 'Opt-in local 521-class sound recognition; publisher model SHA-256 checked, 4.1 MB',
    modelPath: '',
    tags: ['audio', 'classification', 'mediapipe', 'wasm', 'pipeline'],
  },
  inputSpecs: [], outputSpecs: [], isPipeline: true,
  prepareInputs: () => ({}), parseOutputs: async () => ({}),
}

const parakeetAsrEntry: ModelAdapter = {
  modelId: 'parakeet-tdt-0.6b-mediapipe',
  metadata: {
    name: 'Parakeet TDT · MediaPipe Audio Transcriber',
    description: 'Opt-in local browser speech recognition · audio files and microphone · ~615 MB LiteRT-LM',
    modelPath: '',
    tags: ['audio', 'asr', 'mediapipe', 'wasm', 'pipeline'],
  },
  inputSpecs: [], outputSpecs: [], isPipeline: true,
  prepareInputs: () => ({}), parseOutputs: async () => ({}),
}

const magicTouchEntry: ModelAdapter = {
  modelId: 'magic-touch-v2-mediapipe',
  metadata: {
    name: 'MagicTouch V2 · Interactive Segmentation',
    description: 'One cached image encoding, repeat include/exclude/lasso stroke refinements. Local CPU/WASM, 30.5 MB; opt-in.',
    modelPath: '',
    tags: ['vision','segmentation','interactive','mask','brush','mediapipe','wasm','pipeline'],
  },
  inputSpecs: [], outputSpecs: [], isPipeline:true,
  prepareInputs:()=>({}),parseOutputs:async()=>({}),
}

const mediaPipeVisionEntry: ModelAdapter = {
  modelId: 'mediapipe-vision-local',
  metadata: {
    name: 'Live Vision · Ten Local Processors',
    description: 'Camera and still-image inference · MediaPipe vision, selfie foreground mask and quantized Depth Anything V2 on-device',
    modelPath: '',
    tags: ['vision', 'face', 'gesture', 'pose', 'object', 'detection', 'classification', 'holistic', 'segmentation', 'depth', 'mediapipe', 'onnx', 'webgpu', 'wasm', 'pipeline'],
  },
  inputSpecs: [], outputSpecs: [], isPipeline: true,
  prepareInputs: () => ({}), parseOutputs: async () => ({}),
}

const bonsaiCandidate: ModelAdapter = {
  modelId: 'bonsai2-2b-onnx-webgpu-candidate',
  metadata: {
    name: 'Bonsai 2 · 2B',
    description: 'Disabled: ONNX decoder requires unsupported Scan; native GGUF generation remains unqualified.',
    modelPath: '',
    tags: ['language', 'experimental', 'onnx', 'webgpu', 'qualification'],
  },
  inputSpecs: [],
  outputSpecs: [],
  isPipeline: true,
  disabled: true,
  prepareInputs: () => ({}),
  parseOutputs: async () => ({}),
}

const neuralResonatorEntry:ModelAdapter={
 modelId:'neural-resonator-local',
 metadata:{name:'Neural Resonator · Draw an instrument',description:'Local shape/material-conditioned neural resonators. Import the verified converted ONNX pair, draw a polygon or mask and generate an object strike.',modelPath:'',tags:['audio','music','onnx','wasm','pipeline','local-file']},
 inputSpecs:[],outputSpecs:[],isPipeline:true,prepareInputs:()=>({}),parseOutputs:async()=>({}),
}
const barkNativeEntry:ModelAdapter={
 modelId:'bark-small-native',
 metadata:{name:'Bark Small · Native expressive speech',description:'Optional local Sound/Voxa bridge to quantized native Bark, configured speaker histories and WAV output. Not browser-native.',modelPath:'',tags:['tts','audio','native','pipeline','local']},
 inputSpecs:[],outputSpecs:[],isPipeline:true,prepareInputs:()=>({}),parseOutputs:async()=>({}),
}
const gtcrnEntry:ModelAdapter={
 modelId:'gtcrn-sherpa-wasm',
 metadata:{name:'GTCRN · Speech enhancement',description:'Offline noise reduction in local PCM WAV files. Pinned Sherpa-ONNX browser WASM package; explicit local preparation required.',modelPath:'',tags:['audio','speech-enhancement','wasm','pipeline','local']},
 inputSpecs:[],outputSpecs:[],isPipeline:true,prepareInputs:()=>({}),parseOutputs:async()=>({}),
}
const supertonicEntry:ModelAdapter={
 modelId:'supertonic3-sherpa-wasm',
 metadata:{name:'Supertonic 3 · Local INT8 speech',description:'Optional browser CPU/WASM synthesis, ten preset speakers and multilingual text frontend. Pinned local Sherpa package required.',modelPath:'',tags:['audio','tts','wasm','pipeline','local']},
 inputSpecs:[],outputSpecs:[],isPipeline:true,prepareInputs:()=>({}),parseOutputs:async()=>({}),
}
const pipelineWorkspaces = {
  'supertonic3-sherpa-wasm':{Panel:SupertonicPanel},
  'gtcrn-sherpa-wasm':{Panel:GtcrnPanel},
  'bark-small-native':{Panel:BarkNativePanel},
  'mediapipe-language-detector': {Panel:MediaPipeLanguagePanel},
  'universal-embedding-retrieval-mediapipe': {Panel:MediaPipeRetrievalPanel},
  'magic-touch-v2-mediapipe': {Panel:MediaPipeInteractivePanel},
  'mediapipe-vision-local': {Panel:MediaPipeVisionPanel},
  'yamnet-mediapipe': {Panel:MediaPipeAudioClassifierPanel},
  'parakeet-tdt-0.6b-mediapipe': {Panel:ParakeetAsrPanel},
  'nemotron-3.5-asr-onnx-int4': {Panel:NemotronAsrPanel},
  'qwen3-tts': {Panel:Qwen3TtsPanel},
  'd1-omni-600m-onnx-webgpu': {Panel:D1DecisionPanel},
  'pix2pix-edges2shoes-webgpu': {Panel:Pix2PixPanel},
  'jeveration-onnx-webgpu': {Panel:JeverationPanel},
  'neural-resonator-local': {Panel:NeuralResonatorPanel},
  'gemma-4-webgpu': {Panel:Gemma4Panel},
  'lfm2.5-pipelines': {Panel:LfmPipelinePanel},
} as const

function variants(parent:ModelAdapter,entries:{preset:string;name:string;tasks:ModelTask[];assets?:ModelAdapter['catalogAssets'];downloadManifest?:ModelManifest}[]):ModelAdapter[] {
 return entries.map((entry,index)=>({
  ...parent,modelId:index===0?parent.modelId:parent.modelId+'/'+entry.preset,
  metadata:{...parent.metadata,name:entry.name},
  catalogVariant:{parentId:parent.modelId,preset:entry.preset,tasks:entry.tasks},
  catalogAssets:entry.assets,downloadManifest:entry.downloadManifest,
 }))
}
const hfAssets=(manifest:ModelManifest)=>manifest.assets.map((asset,index)=>({label:index===0?'Model file':asset.id,path:new URL(asset.path,'https://huggingface.co/').href}))
const singleAsset=(path:string)=>[{label:'Model file',path}]
const qwenSource=[{label:'Publisher files',path:'https://huggingface.co/'+QWEN3_TTS_UPSTREAM_REPOSITORY+'/tree/'+QWEN3_TTS_UPSTREAM_REVISION}]
const visionVariants=variants(mediaPipeVisionEntry,[
 {preset:'face',name:'Face Landmarker',tasks:['Track landmarks'],assets:singleAsset(MEDIAPIPE_VISION_MODELS.face.url)},
 {preset:'gesture',name:'Gesture Recognizer',tasks:['Track landmarks'],assets:singleAsset(MEDIAPIPE_VISION_MODELS.gesture.url)},
 {preset:'pose',name:'Pose Landmarker',tasks:['Track landmarks'],assets:singleAsset(MEDIAPIPE_VISION_MODELS.pose.url)},
 {preset:'object',name:'EfficientDet-Lite0',tasks:['Detect objects'],assets:singleAsset(MEDIAPIPE_VISION_MODELS.object.url)},
 {preset:'classifier',name:'EfficientNet-Lite0',tasks:['Classify images'],assets:singleAsset(MEDIAPIPE_VISION_MODELS.classifier.url)},
 {preset:'holistic',name:'Holistic Landmarker',tasks:['Track landmarks'],assets:singleAsset(MEDIAPIPE_VISION_MODELS.holistic.url)},
 {preset:'semantic',name:'DeepLab V3',tasks:['Segment images'],assets:singleAsset(MEDIAPIPE_VISION_MODELS.semantic.url)},
 {preset:'person',name:'Selfie Segmenter',tasks:['Remove backgrounds','Segment images'],assets:singleAsset(MEDIAPIPE_VISION_MODELS.person.url)},
 {preset:'depthV2',name:'Depth Anything V2 Small',tasks:['Estimate depth'],assets:[{label:'Model files',path:'https://huggingface.co/'+DEPTH_ANYTHING_V2.id+'/tree/'+DEPTH_ANYTHING_V2.revision}]},
 {preset:'blazeFace',name:'BlazeFace',tasks:['Detect objects'],assets:singleAsset(MEDIAPIPE_VISION_MODELS.blazeFace.url)},
])
const gemmaVariants=variants(gemmaEntry,[
 {preset:'full',name:'Gemma 4 E2B · Full',tasks:['Chat & generate text','Multimodal chat'],assets:hfAssets(gemma4E2bManifest),downloadManifest:gemma4E2bManifest},
 {preset:'full-e4b',name:'Gemma 4 E4B · Full (experimental)',tasks:['Chat & generate text','Multimodal chat'],assets:hfAssets(gemma4E4bManifest)},
 {preset:'gpu-e4b',name:'Gemma 4 E4B · GPU',tasks:['Chat & generate text','Multimodal chat'],assets:hfAssets(gemma4E4bGpuManifest),downloadManifest:gemma4E4bGpuManifest},
 {preset:'e2b',name:'Gemma 4 E2B · Web',tasks:['Chat & generate text'],assets:hfAssets(gemma4E2bWebManifest),downloadManifest:gemma4E2bWebManifest},
 {preset:'e4b',name:'Gemma 4 E4B · Web',tasks:['Chat & generate text'],assets:hfAssets(gemma4E4bWebManifest),downloadManifest:gemma4E4bWebManifest},
])
const lfmVariants=variants(lfmEntry,[
 {preset:'lfm2.5-1.2b-instruct',name:'LFM2.5 1.2B Instruct',tasks:['Chat & generate text'],assets:hfAssets(lfm2_5InstructManifest),downloadManifest:lfm2_5InstructManifest},
 {preset:'lfm2.5-1.2b-thinking',name:'LFM2.5 1.2B Thinking',tasks:['Chat & generate text'],assets:hfAssets(lfm2_5ThinkingManifest),downloadManifest:lfm2_5ThinkingManifest},
 {preset:'lfm2.5-colbert-350m',name:'LFM2.5 ColBERT 350M',tasks:['Find related content','Rerank results'],assets:hfAssets(colbertManifest),downloadManifest:colbertManifest},
 {preset:'lfm2.5-encoder-230m',name:'LFM2.5 Encoder 230M',tasks:['Create embeddings'],assets:hfAssets(encoder230mManifest),downloadManifest:encoder230mManifest},
 {preset:'lfm2.5-encoder-350m-spellchecker',name:'LFM2.5 Spellchecker 350M',tasks:['Check grammar'],assets:hfAssets(encoderSpellcheckerManifest),downloadManifest:encoderSpellcheckerManifest},
 {preset:'lfm2.5-encoder-350m-policy-linter',name:'LFM2.5 Policy Linter 350M',tasks:['Check content policy'],assets:hfAssets(encoderPolicyLinterManifest),downloadManifest:encoderPolicyLinterManifest},
])
const adapters = [
 ...registeredAdapters,jeverationEntry,neuralResonatorEntry,barkNativeEntry,gtcrnEntry,supertonicEntry,
 ...variants(ttsEntry,[
  {preset:'fp32',name:'Qwen3-TTS FP32',tasks:['Synthesize speech'],assets:qwenSource},
  {preset:'int4',name:'Qwen3-TTS INT4',tasks:['Synthesize speech'],assets:qwenSource},
  {preset:'browserMemory',name:'Qwen3-TTS Browser memory',tasks:['Synthesize speech'],assets:qwenSource},
  {preset:'browserMemoryOmni',name:'Qwen3-TTS Omni MTP',tasks:['Synthesize speech'],assets:qwenSource},
 ]),
 ...gemmaVariants,...lfmVariants,{...d1Entry,catalogAssets:[{label:'Model files',path:'https://huggingface.co/'+D1_MODEL_ID+'/tree/'+D1_MODEL_REVISION}]},
 ...variants(pix2pixEntry,[
  {preset:'fp32',name:'Pix2Pix edges2shoes FP32',tasks:['Translate images'],assets:[{label:'Weight preparation',path:'https://github.com/myrqyry/lil-local/blob/master/packages/pix2pix-webgpu/README.md'}]},
  {preset:'fp16-packed',name:'Pix2Pix edges2shoes FP16-packed',tasks:['Translate images'],assets:[{label:'Weight preparation',path:'https://github.com/myrqyry/lil-local/blob/master/packages/pix2pix-webgpu/README.md'}]},
 ]),
 {...nemotronAsrEntry,catalogAssets:[{label:'Model files',path:NEMOTRON_ROOT.replace('/resolve/','/tree/')}]},
 {...parakeetAsrEntry,catalogAssets:singleAsset(PARAKEET_MODEL_URL)},
 {...yamNetEntry,catalogAssets:singleAsset(YAMNET_MODEL.url)},
 {...universalRetrieverEntry,catalogAssets:singleAsset(EMBEDDING_GEMMA2_TEXT_270M.url)},
 ...visionVariants,
 {...magicTouchEntry,catalogAssets:singleAsset(MEDIAPIPE_VISION_MODELS.interactive.url)},
 {...languageDetectionEntry,catalogAssets:singleAsset(LANGUAGE_DETECTOR_MODEL.url)},
 bonsaiCandidate,
]
export default function App() {
 return <ModelRunner adapters={adapters} renderPipeline={adapter=>{
   const workspace=pipelineWorkspaces[(adapter.catalogVariant?.parentId??adapter.modelId) as keyof typeof pipelineWorkspaces]
   if(!workspace||adapter.disabled)return null
   const {Panel}=workspace
   return <Panel key={adapter.catalogVariant?.parentId==='mediapipe-vision-local'?'mediapipe-vision-local':adapter.modelId} initialPreset={adapter.catalogVariant?.preset}/>
 }}/>
}
