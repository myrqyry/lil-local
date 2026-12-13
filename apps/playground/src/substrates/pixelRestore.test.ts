import {describe,it,expect} from 'vitest'
import {restorePixels, rgbToRgba} from './pixelRestore'

describe('local pixel restoration',()=>{
 it('reconstructs a known integer-scaled alpha sprite without modifying input',()=>{
  const colors=[[0,0,0,0],[255,40,50,255],[40,200,120,255],[40,80,220,255]]
  const native=new Uint8Array(8*8*4)
  for(let y=0;y<8;y++)for(let x=0;x<8;x++)native.set(colors[(x+y*3)%4],(y*8+x)*4)
  const data=new Uint8Array(48*48*4)
  for(let y=0;y<48;y++)for(let x=0;x<48;x++)data.set(native.subarray((Math.floor(y/6)*8+Math.floor(x/6))*4,(Math.floor(y/6)*8+Math.floor(x/6))*4+4),(y*48+x)*4)
  const before=data.slice(), out=restorePixels({width:48,height:48,data},[8,8])
  expect([out.width,out.height]).toEqual([8,8])
  expect(out.data).toEqual(native)
  expect(data).toEqual(before)
 })
 it('rejects invalid shape, target and oversized input before calling the engine',()=>{
  expect(()=>restorePixels({width:2,height:2,data:new Uint8Array(15)})).toThrow()
  expect(()=>restorePixels({width:2,height:2,data:new Uint8Array(16)},[3,2])).toThrow()
  expect(()=>restorePixels({width:2049,height:1,data:new Uint8Array(8196)})).toThrow()
 })
 it('copies generated RGB to opaque RGBA',()=>{
  expect(rgbToRgba(new Uint8Array([3,4,5]),1,1)).toEqual(new Uint8Array([3,4,5,255]))
  expect(()=>rgbToRgba(new Uint8Array(2),1,1)).toThrow()
 })
})
