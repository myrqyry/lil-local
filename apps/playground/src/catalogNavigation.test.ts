import {describe, expect, it} from 'vitest'
import {modelFamily, readFavorites, toggleFavorite, sortCatalog, modelTasks, nextModelStep, pipelinePreset, modelMatchesSearch, modelFileLinks} from './catalogNavigation'
import type {ModelAdapter} from './adapters/types'
const adapter = (modelId:string,tags:string[],isPipeline=false,disabled=false):ModelAdapter => ({
 modelId,metadata:{name:modelId,description:'',modelPath:'',tags},inputSpecs:[],outputSpecs:[],
 prepareInputs:()=>({}),parseOutputs:async()=>({}),isPipeline:isPipeline?true:undefined,disabled,
})
describe('task-first catalog',()=>{
 it('classifies pipelines by their purpose, not their implementation',()=>{
  expect(modelFamily(adapter('gemma',['llm','vision','audio'],true))).toBe('Language')
  expect(modelFamily(adapter('parakeet',['asr','audio'],true))).toBe('Speech & audio')
  expect(modelFamily(adapter('live-vision',['vision','classification'],true))).toBe('Vision & image')
  expect(modelFamily(adapter('retriever',['retrieval','audio','image'],true))).toBe('Language')
 })
 it('reads saved favorites defensively and toggles without mutating the original',()=>{
  expect(readFavorites('["a","a",3,"b"]')).toEqual(['a','b'])
  expect(readFavorites('{"oops":1}')).toEqual([])
  expect(readFavorites('bad')).toEqual([])
  const initial=['a']; expect(toggleFavorite(initial,'b')).toEqual(['a','b'])
  expect(toggleFavorite(initial,'a')).toEqual([]); expect(initial).toEqual(['a'])
 })
 it('prioritizes loaded models, favorites and downloads without promoting unavailable candidates',()=>{
  const models=[adapter('disabled',[],true,true),adapter('plain',[]),adapter('download',[]),adapter('favorite',[]),adapter('loaded',[])]
  expect(sortCatalog([...models,adapter('workspace',[],true)],'loaded',new Set(['favorite','disabled']),new Set(['download'])).map(a=>a.modelId)).toEqual(['loaded','favorite','download','workspace','plain','disabled'])
 })
})

describe('specific capability labels',()=>{
 it('distinguishes OCR from text generation and segmentation from detection',()=>{
  expect(modelTasks(adapter('ocr',['vision','ocr','text']))).toEqual(['Read text in images'])
  expect(modelTasks(adapter('mask',['vision','segmentation']))).toEqual(['Segment images'])
  expect(modelTasks(adapter('depth',['vision','depth']))).toEqual(['Estimate depth'])
  expect(modelTasks(adapter('asr',['audio','asr']))).toEqual(['Transcribe speech'])
 })
 it('describes what multi-task workspaces actually expose',()=>{
  expect(modelTasks(adapter('gemma-4-webgpu',['llm','vision','audio'],true))).toEqual(['Chat & generate text','Multimodal chat'])
  expect(modelTasks(adapter('mediapipe-vision-local',['vision'],true))).toContain('Track landmarks')
  expect(modelTasks(adapter('magic-touch-v2-mediapipe',['vision','segmentation'],true))).toEqual(['Interactive masks'])
  expect(modelTasks(adapter('sam2-decoder',['vision','segmentation']))).toEqual(['Pipeline components'])
 })
 it('does not classify generic tags or unknowns as supported tasks',()=>{
  expect(modelTasks(adapter('unknown',['vision']))).toEqual(['Other tools'])
 })
})

it('gives an actionable next step instead of narrating a model name',()=>{
  expect(nextModelStep({selected:false,loaded:false,pipeline:false,unavailable:false,busy:false,stored:false,inputKinds:[]})).toBe('Choose a task in the library, then select a model.')
  expect(nextModelStep({selected:true,loaded:false,pipeline:false,unavailable:false,busy:false,stored:true,inputKinds:[]})).toContain('Load model')
  expect(nextModelStep({selected:true,loaded:true,pipeline:false,unavailable:false,busy:false,stored:true,inputKinds:['image']})).toContain('Choose an image')
  expect(nextModelStep({selected:true,loaded:false,pipeline:false,unavailable:true,busy:false,stored:false,inputKinds:[]})).toContain('not available')
})

it('routes a chosen task to the matching pipeline variant without loading it',()=>{
 expect(pipelinePreset('mediapipe-vision-local','Estimate depth')).toBe('depthV2')
 expect(pipelinePreset('mediapipe-vision-local','Detect objects')).toBe('object')
 expect(pipelinePreset('lfm2.5-pipelines','Check grammar')).toBe('lfm2.5-encoder-350m-spellchecker')
 expect(pipelinePreset('gemma-4-webgpu','Multimodal chat')).toBe('full')
 expect(pipelinePreset('gemma-4-webgpu','Estimate depth')).toBeUndefined()
})


it('searches actual catalog variants without inheriting unrelated capabilities from a parent',()=>{
 const face=adapter('mediapipe-vision-local',['vision','depth'],true)
 face.catalogVariant={parentId:'mediapipe-vision-local',preset:'face',tasks:['Track landmarks']}
 face.metadata.name='Face Landmarker'
 face.metadata.description='Includes Depth Anything V2'
 expect(modelMatchesSearch(face,'depth')).toBe(false)
 expect(modelMatchesSearch(face,'landmarks')).toBe(true)
})

it('resolves weight links like the model library without exposing invalid or unsafe paths',()=>{
 const a=adapter('fixture',['vision'])
 a.metadata.modelPath='models/example.tflite'
 a.graphs=[{name:'decoder',modelPath:'https://example.com/decoder.tflite'}]
 expect(modelFileLinks(a,'https://models.example/weights/','https://app.example/')).toEqual([
  {label:'Model file',url:'https://models.example/weights/models/example.tflite'},
  {label:'decoder',url:'https://example.com/decoder.tflite'}
 ])
 a.catalogAssets=[{label:'Invalid',path:'javascript:alert(1)'}]
 expect(modelFileLinks(a,'https://models.example/','https://app.example/')).toEqual([])
})
