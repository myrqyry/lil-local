import {describe,it,expect} from 'vitest'
import {rasterize,decodeResonator,renderImpulse,encodeMask,decodeMask} from './neuralResonator'
describe('neural resonator',()=>{
 it('matches the y-up shape raster contract and round trips a PGM',()=>{
  const mask=rasterize([[-.7,-.7],[.7,-.7],[.7,.7],[-.7,.7]])
  expect(mask[32*64+32]).toBe(1);expect(mask[0]).toBe(0)
  const restored=decodeMask(encodeMask(mask))
  expect(Math.max(...restored.map((v,i)=>Math.abs(v-mask[i]!)))).toBeLessThan(.004)
  expect(()=>rasterize([[0,0],[0,0],[0,0]])).toThrow()
 })
 it('decodes stable real-valued pole pairs and rings after an impulse',()=>{
  const raw=new Float32Array(320);for(let i=0;i<64;i++){raw[i*5]=-4;raw[i*5+3]=2}
  const c=decodeResonator(raw);expect(c.length).toBe(384)
  const audio=renderImpulse(c,48000,.2);expect(audio.length).toBe(9600)
  expect(audio.every(Number.isFinite)).toBe(true)
  expect(audio.slice(1).some(v=>Math.abs(v)>1e-6)).toBe(true)
  raw[0]=NaN;expect(()=>decodeResonator(raw)).toThrow()
 })
})
