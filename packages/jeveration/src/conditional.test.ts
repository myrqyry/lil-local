import {describe,it,expect} from 'vitest'
import {editTexts,conditionRgb,patchifyRgb,sourcePositions,sourceIds} from './conditional'
describe('Jeveration conditional contract',()=>{
 it('keeps generator and decoder text distinct',()=>{
  expect(editTexts('hed','puppy')).toEqual({instruction:'Generate an image that follows this soft edge map. puppy',decoderText:'puppy',task:1})
  expect(editTexts('depth','lake').task).toBe(2)
  expect(editTexts('colorize','')).toEqual({instruction:'Colorize this black-and-white photo.',decoderText:'Colorize this black-and-white photo.',task:3})
  expect(editTexts('style','watercolor').task).toBe(4)
  expect(()=>editTexts('hed',' ')).toThrow()
 })
 it('uses grayscale only for colorization and preserves source',()=>{
  const rgb=new Uint8Array(512*512*3);rgb.set([255,0,0,0,255,0,0,0,255])
  expect([...conditionRgb(rgb,'colorize').slice(0,9)]).toEqual([76,76,76,150,150,150,29,29,29])
  expect([...rgb.slice(0,3)]).toEqual([255,0,0])
  expect(()=>conditionRgb(new Uint8Array(2),'style')).toThrow()
 })
 it('orders patches by merged cell, channel, frame and pixel',()=>{
  const rgb=new Uint8Array(512*512*3);rgb[0]=255;rgb[16*3]=128;rgb[16*512*3+1]=255
  const p=patchifyRgb(rgb)
  expect(p.length).toBe(1024*1536)
  expect(p[0]).toBe(1);expect(p[256]).toBe(1)
  expect(p[1536]).toBe(Math.fround(Math.fround(128/127.5)-1))
  expect(p[3072+512]).toBe(1)
 })
 it('uses compressed spatial positions and enforces the sequence budget',()=>{
  const p=sourcePositions(404)
  expect([p[4],p[404+4],p[808+4]]).toEqual([4n,4n,4n])
  expect([p[21],p[404+21],p[808+21]]).toEqual([4n,5n,5n])
  expect(p[260]).toBe(20n)
  expect(sourceIds(Array(114).fill(42)).length).toBe(128)
  expect(()=>sourceIds(Array(115).fill(42))).toThrow()
 })
})
