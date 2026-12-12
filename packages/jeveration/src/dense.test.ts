import {describe,it,expect} from 'vitest'
import {denseIds,densePositions,densePatches,assembleDense,convertDense} from './dense'
describe('dense prediction math',()=>{
 it('keeps the full spatial query block within the pinned capacity',()=>{
  const ids=denseIds(Array(146).fill(42))
  expect(ids.length).toBe(160);expect(()=>denseIds(Array(147).fill(42))).toThrow()
  const l=892,p=densePositions(28)
  expect(p.length).toBe(3*l)
  expect([p[29],p[l+29],p[2*l+29],p[l-432]]).toEqual([4n,5n,5n,52n])
 })
 it('duplicates temporal frames in merged vision order',()=>{
  const rgb=new Uint8Array(768*576*3);rgb[0]=255;rgb[16*3]=128
  const p=densePatches(rgb,768,576)
  expect(p.length).toBe(1728*1536)
  expect(p[0]).toBe(1);expect(p[256]).toBe(1)
  expect(p[1536]).toBe(Math.fround(Math.fround(128/127.5)-1))
  expect(()=>densePatches(rgb,1,1)).toThrow()
 })
 it('reconstructs and resizes constant raw maps before prediction',()=>{
  const a=assembleDense(new Float32Array(432*256).fill(2),1,7,3)
  expect(a.length).toBe(21);expect([...a].every(v=>Math.abs(v-2)<1e-6)).toBe(true)
  expect(convertDense('depth',a,7,3)[0]).toBeCloseTo(Math.exp(2),5)
  expect([...convertDense('normal',Float32Array.of(3,0,4),1,1)]).toEqual([Math.fround(.6),0,Math.fround(.8)])
  const raw=new Float32Array(13);raw[12]=4
  expect(convertDense('seg',raw,1,1)[0]).toBe(12)
  expect(()=>assembleDense(new Float32Array(1),1,7,3)).toThrow()
 })
})
