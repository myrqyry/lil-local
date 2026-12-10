import {describe,it,expect} from 'vitest'
import {encodeWav} from '../audioUtils'
import {parseSpeechWav,validateEnhancedAudio} from './gtcrn'
import {modelTasks} from '../catalogNavigation'
import type {ModelAdapter} from '../adapters/types'
describe('GTCRN local PCM boundary',()=>{
 it('parses real PCM16 WAV and rejects malformed or oversized data',()=>{
  const input=encodeWav(new Float32Array(16000).fill(.25),16000)
  const parsed=parseSpeechWav(input)
  expect(parsed.sampleRate).toBe(16000);expect(parsed.samples.length).toBe(16000)
  expect(parsed.samples[0]).toBeCloseTo(.25,4)
  expect(()=>parseSpeechWav(input.slice(0,-2))).toThrow()
  expect(()=>parseSpeechWav(encodeWav(new Float32Array(16000*31),16000))).toThrow()
  expect(()=>parseSpeechWav(encodeWav(new Float32Array(2000),16000))).toThrow()
  expect(()=>parseSpeechWav(encodeWav(new Float32Array(96000),96000))).toThrow()
 })
 it('validates bounded finite actual output with expected timebase',()=>{
  expect(()=>validateEnhancedAudio(new Float32Array(16000).fill(.2),16000,1)).not.toThrow()
  expect(()=>validateEnhancedAudio(new Float32Array(16000).fill(NaN),16000,1)).toThrow()
  expect(()=>validateEnhancedAudio(new Float32Array(16000),48000,1)).toThrow()
  expect(()=>validateEnhancedAudio(new Float32Array(32000),16000,1)).toThrow()
 })
 it('routes to speech enhancement rather than speech recognition',()=>{
  const adapter={modelId:'gtcrn-sherpa-wasm',metadata:{name:'GTCRN',tags:['audio','speech-enhancement']}} as ModelAdapter
  expect(modelTasks(adapter)).toEqual(['Enhance speech'])
 })
})
