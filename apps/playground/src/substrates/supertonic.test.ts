import {describe,it,expect} from 'vitest'
import {validateSupertonic,conditionSupertonic} from './supertonic'
import {modelTasks} from '../catalogNavigation'
import type {ModelAdapter} from '../adapters/types'
describe('Supertonic local synthesis contract',()=>{
 const valid={text:'Hello!',speaker:0,language:'en',speed:1,steps:5,seed:42}
 it('bounds text and exact model controls',()=>{
  expect(validateSupertonic({...valid,text:' Hello! '})).toEqual(valid)
  for(const change of [{text:''},{text:'a'.repeat(257)},{speaker:10},{language:'xx'},{speed:NaN},{speed:0},{steps:11},{seed:-2},{seed:2**31}]){
   expect(()=>validateSupertonic({...valid,...change})).toThrow()
  }
 })
 it('retains quiet audio and protects peaks without normalization upward',()=>{
  const samples=new Float32Array(44100).fill(.2)
  expect(conditionSupertonic(samples,44100)[0]).toBeCloseTo(.2)
  samples[0]=2
  const out=conditionSupertonic(samples,44100)
  expect(out[0]).toBeCloseTo(.8912509);expect(out[1]).toBeCloseTo(.08912509)
  samples[0]=NaN;expect(()=>conditionSupertonic(samples,44100)).toThrow()
  expect(()=>conditionSupertonic(new Float32Array(44100),44100)).toThrow()
  expect(()=>conditionSupertonic(new Float32Array(44100).fill(.2),24000)).toThrow()
 })
 it('routes to synthesis',()=>{
  expect(modelTasks({modelId:'supertonic3-sherpa-wasm',metadata:{name:'Supertonic 3',tags:['audio','tts']}} as ModelAdapter)).toEqual(['Synthesize speech'])
 })
})
