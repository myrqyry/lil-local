import {it,expect} from 'vitest'
import {densePreview,denseNpy} from './jeverationDenseView'
import type {JeverationDenseResult} from '@lil-local/jeveration'
const map=(task:JeverationDenseResult['task'],values:number[],channels:1|3=1):JeverationDenseResult=>({task,values:Float32Array.from(values),width:2,height:1,channels,elapsedMs:1,modelRevision:'test',requestedBackend:'webgpu'})
it('fits a rectangular map without inventing labels and uses near-white depth',()=>{
 const rgb=densePreview(map('seg',[0,12]))
 expect([...rgb.slice(0,3)]).toEqual([0,0,0])
 expect([...rgb.slice(128*512*3,128*512*3+3)]).toEqual([230,159,0])
 expect([...rgb.slice((128*512+256)*3,(128*512+256)*3+3)]).toEqual([110,200,230])
 const depth=densePreview(map('depth',[1,5]))
 expect(depth[128*512*3]).toBe(255)
 expect(depth[(128*512+256)*3]).toBe(0)
 expect(()=>densePreview(map('seg',[13,0]))).toThrow()
})
it('exports a little-endian NumPy map with dimensions and original values',()=>{
 const bytes=denseNpy(map('normal',[1,0,0,0,1,0],3))
 expect([...bytes.slice(0,8)]).toEqual([147,78,85,77,80,89,1,0])
 const view=new DataView(bytes.buffer),n=view.getUint16(8,true),header=new TextDecoder().decode(bytes.slice(10,10+n))
 expect(header).toContain("'shape': (1, 2, 3)")
 expect((10+n)%64).toBe(0)
 expect(view.getFloat32(10+n,true)).toBe(1)
 expect(view.getFloat32(10+n+16,true)).toBe(1)
})
