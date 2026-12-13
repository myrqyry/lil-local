import { describe, expect, it } from 'vitest'
import type { DepthFrame } from '@lil-local/inference-core'
import { buildDepthScene, encodeDepthSceneGlb } from './depthScene'

const rgba = {width: 3, height: 2, data: new Uint8ClampedArray([
  255,0,0,255, 0,255,0,255, 0,0,255,255,
  255,0,0,255, 0,255,0,255, 0,0,255,255,
])}
const frame: DepthFrame = {
  kind:'depth', width:3, height:2, sourceWidth:3, sourceHeight:2,
  data:new Float32Array([1,1,0,1,1,0]), sourceToDepthUv:{scaleX:1,scaleY:1,offsetX:0,offsetY:0},
  timestampMs:123, nearFarConvention:'higher-near', normalization:'frame-minmax',
  rawRange:{min:0,max:1}, modelId:'test-depth', backend:'wasm',
}
describe('visible-surface scene',()=>{
  it('keeps points and rejects triangles across a depth discontinuity',()=>{
    const scene=buildDepthScene(frame,rgba,{edgeThreshold:.2})
    expect(scene.positions.length).toBe(18)
    expect(scene.indices.length).toBe(6)
    expect(scene.positions[2]).toBeGreaterThan(scene.positions[8])
    expect(Array.from(scene.colors.slice(0,3))).toEqual([255,0,0])
    expect(scene.provenance.modelId).toBe('test-depth')
  })
  it('requires an explicit near/far choice for unknown depth',()=>{
    const unknown={...frame,nearFarConvention:'unknown' as const}
    expect(()=>buildDepthScene(unknown,rgba)).toThrow(/ordering/i)
    const reverse=buildDepthScene(unknown,rgba,{ordering:'higher-far'})
    expect(reverse.positions[2]).toBeLessThan(reverse.positions[8])
  })
  it('rejects mismatched source or invalid normalized values',()=>{
    expect(()=>buildDepthScene({...frame,sourceWidth:4},rgba)).toThrow(/source/i)
    expect(()=>buildDepthScene({...frame,data:new Float32Array([1,1,NaN,1,1,0])},rgba)).toThrow(/depth/i)
  })
  it('honors the source-to-depth mapping and rejects invalid coverage',()=>{
    const shifted={...frame,sourceToDepthUv:{scaleX:.5,scaleY:1,offsetX:0,offsetY:0}}
    const scene=buildDepthScene(shifted,rgba)
    expect(scene.indices.length).toBe(12)
    expect(()=>buildDepthScene({...shifted,sourceToDepthUv:{...shifted.sourceToDepthUv,offsetX:1}},rgba)).toThrow(/coverage/i)
  })
  it('encodes a genuine self-contained glTF 2 binary with provenance',()=>{
    const scene=buildDepthScene(frame,rgba)
    const bytes=encodeDepthSceneGlb(scene,'mesh')
    const view=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength)
    expect(view.getUint32(0,true)).toBe(0x46546c67)
    expect(view.getUint32(4,true)).toBe(2)
    expect(view.getUint32(8,true)).toBe(bytes.byteLength)
    const size=view.getUint32(12,true)
    const json=JSON.parse(new TextDecoder().decode(bytes.subarray(20,20+size)))
    expect(json.meshes[0].primitives[0].mode).toBe(4)
    expect(json.accessors[0].count).toBe(6)
    expect(json.extras.geometry).toBe('relative-depth-visible-surface')
    expect(json.extras.modelId).toBe('test-depth')
    expect(view.getUint32(20+size+4,true)).toBe(0x004e4942)
    const points=encodeDepthSceneGlb(scene,'points')
    const pointLen=new DataView(points.buffer).getUint32(12,true)
    expect(JSON.parse(new TextDecoder().decode(points.subarray(20,20+pointLen))).meshes[0].primitives[0].mode).toBe(0)
  })
})
