import { describe, expect, it, vi } from 'vitest'
import { crepeAdapter } from './audio'
import type { InferenceContext } from './types'
function fake(activation: Float32Array = Float32Array.from({length:360},(_,i)=>i===228?.9:0)) {
  const removed=vi.fn()
  const createTensor=vi.fn((data:Float32Array,shape:number[])=>({data:data.slice(),shape,delete:removed}))
  const predict=vi.fn(async()=>({output:{data:async()=>activation,delete:removed}}))
  return {ctx:{createTensor,predict} as unknown as InferenceContext,createTensor,predict,removed}
}
const tone=(n:number)=>Float32Array.from({length:n},(_,i)=>.2*Math.sin(2*Math.PI*440*i/16000))
describe('CREPE pitch contour',()=>{
  it('uses centered overlapping 10 ms windows and timestamps within the actual recording',async()=>{
    const f=fake(), result=await crepeAdapter.run!({audio:tone(1024)},f.ctx)
    expect(result.contour).toHaveLength(7)
    expect(result.contour.map((p:{time:number})=>p.time)).toEqual([0,.01,.02,.03,.04,.05,.06])
    expect(f.predict).toHaveBeenCalledTimes(7)
    expect(f.createTensor.mock.calls.every(([data,shape])=>data.length===1024&&shape.join(',')==='1,1024')).toBe(true)
    expect(f.removed).toHaveBeenCalledTimes(14)
    expect(result.contour[0].hz).toBeGreaterThan(400)
  })
  it('returns unvoiced silence without inventing a frequency or invoking the model',async()=>{
    const f=fake(),result=await crepeAdapter.run!({audio:new Float32Array(320)},f.ctx)
    expect(f.predict).not.toHaveBeenCalled()
    expect(result.contour).toEqual([{time:0,hz:null,confidence:0},{time:.01,hz:null,confidence:0}])
    expect(result.pitch).toMatch(/No clear pitch/)
  })
  it('handles zero activations and low confidence without NaN or a voiced estimate',async()=>{
    for(const act of [new Float32Array(360),Float32Array.from({length:360},(_,i)=>i===100?.3:0)]){
      const f=fake(act),result=await crepeAdapter.run!({audio:tone(320)},f.ctx)
      expect(result.contour.every((p:{hz:number|null})=>p.hz===null)).toBe(true)
      expect(JSON.stringify(result)).not.toMatch(/NaN|Infinity/)
    }
  })
  it('rejects malformed model outputs and releases tensors on failure',async()=>{
    const f=fake(new Float32Array(359))
    await expect(crepeAdapter.run!({audio:tone(160)},f.ctx)).rejects.toThrow(/360/)
    expect(f.removed).toHaveBeenCalledTimes(2)
  })
  it('does not silently truncate clips beyond the old 16-second limit',async()=>{
    const f=fake(),result=await crepeAdapter.run!({audio:tone(17*16000)},f.ctx)
    expect(result.contour).toHaveLength(1700)
    expect(result.contour.at(-1).time).toBe(16.99)
  })
  it('rejects nonfinite audio and clips above the explicit 60-second limit',async()=>{
    const f=fake()
    await expect(crepeAdapter.run!({audio:new Float32Array([NaN])},f.ctx)).rejects.toThrow(/finite/)
    await expect(crepeAdapter.run!({audio:new Float32Array(60*16000+1)},f.ctx)).rejects.toThrow(/60 seconds/)
    expect(f.predict).not.toHaveBeenCalled()
  })
})
