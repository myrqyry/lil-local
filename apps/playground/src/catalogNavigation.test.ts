import {describe, expect, it} from 'vitest'
import {modelFamily, readFavorites, toggleFavorite, sortCatalog} from './catalogNavigation'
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
