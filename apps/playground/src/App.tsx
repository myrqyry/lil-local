import { useLayoutEffect, useState } from 'react'
import ModelRunner from './components/ModelRunner'
import LabHeader from './components/LabHeader'
import { pipelinePreset,type ModelTask } from './catalogNavigation'
import { Qwen3TtsPanel } from './components/Qwen3TtsPanel'
import { LfmPipelinePanel } from './components/LfmPipelinePanel'
import { Gemma4Panel } from './components/Gemma4Panel'
import { D1DecisionPanel } from './components/D1DecisionPanel'
import { Pix2PixPanel } from './components/Pix2PixPanel'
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

const pipelineWorkspaces = {
  'mediapipe-language-detector': {title:'Local language detection', Panel:MediaPipeLanguagePanel, guide:'Load the detector, choose an example or enter text, then select Detect language.'},
  'universal-embedding-retrieval-mediapipe': {title:'Universal embedder & semantic retrieval', Panel:MediaPipeRetrievalPanel, guide:'Choose a supported model, load it, add content to the index, then enter a search query.'},
  'magic-touch-v2-mediapipe': {title:'MagicTouch V2 · Interactive segmentation', Panel:MediaPipeInteractivePanel, guide:'Pick an image, load the model, then paint include or exclude strokes to refine its mask.'},
  'mediapipe-vision-local': {title:'Live vision', Panel:MediaPipeVisionPanel, guide:'Choose a specific task. Analyze a still image or explicitly start the camera.'},
  'yamnet-mediapipe': {title:'YAMNet · Audio classification', Panel:MediaPipeAudioClassifierPanel, guide:'Load the classifier, choose an audio file, then classify its sound.'},
  'parakeet-tdt-0.6b-mediapipe': {title:'Parakeet TDT · Speech recognition', Panel:ParakeetAsrPanel, guide:'Load the model, then choose an audio file or record from your microphone.'},
  'nemotron-3.5-asr-onnx-int4': {title:'Nemotron 3.5 · Speech recognition', Panel:NemotronAsrPanel, guide:'Choose a backend, load the model, then transcribe a file or record your voice.'},
  'qwen3-tts': {title:'Qwen3-TTS', Panel:Qwen3TtsPanel, guide:'Choose a graph set and language, prepare the pipeline, then enter text and generate speech.'},
  'd1-omni-600m-onnx-webgpu': {title:'D1 Omni · Decisions', Panel:D1DecisionPanel, guide:'Load the model, describe the observed state, choose a question type and run inference.'},
  'pix2pix-edges2shoes-webgpu': {title:'Pix2Pix · Image translation', Panel:Pix2PixPanel, guide:'Import the folded weights if needed, load the installed model, choose an input and run Pix2Pix.'},
  'gemma-4-webgpu': {title:'Gemma 4 · Local inference', Panel:Gemma4Panel, guide:null},
  'lfm2.5-pipelines': {title:'LFM2.5 pipelines', Panel:LfmPipelinePanel, guide:'Choose a model for the task, load it, enter text and select Run.'},
} as const
const adapters = [...registeredAdapters, ttsEntry, gemmaEntry, lfmEntry, d1Entry, pix2pixEntry, nemotronAsrEntry, parakeetAsrEntry, yamNetEntry, universalRetrieverEntry, mediaPipeVisionEntry, magicTouchEntry, languageDetectionEntry, bonsaiCandidate]

export default function App() {
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [selectedTask,setSelectedTask]=useState<ModelTask|undefined>()
  const selectWorkspace=(id:string|null,task?:ModelTask)=>{setSelectedId(id);setSelectedTask(task)}
  useLayoutEffect(()=>{ window.scrollTo({top:0,behavior:'instant'}) },[selectedId])
  const workspace = selectedId && pipelineWorkspaces[selectedId as keyof typeof pipelineWorkspaces]
  if (workspace) {
    const {Panel,title,guide} = workspace
    return <div className="app-shell min-h-screen">
      <LabHeader view="workbench" pipeline onNavigate={()=>setSelectedId(null)}/>
      <main className="pipeline-workspace">
        <button className="lab-back" onClick={()=>setSelectedId(null)}>← Back to model list</button>
        <div className="page-heading"><h1>{title}</h1></div>
        {guide && <div className="next-step"><span className="next-step__label">How to use</span><p>{guide}</p></div>}
        <div className="pipeline-panel"><Panel initialPreset={pipelinePreset(selectedId!,selectedTask)}/></div>
      </main>
    </div>
  }
  return <ModelRunner adapters={adapters} selectedId={selectedId} onSelect={selectWorkspace}/>
}
