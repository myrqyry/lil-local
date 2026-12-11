import {expect,it,vi} from 'vitest'
import {GraphAssetReader,nextBackboneGraph} from './prefetch'

it('only stages one next backbone graph and never the head or decoder',()=>{
 expect(nextBackboneGraph('embed_tokens_q4f16.onnx')).toBe('backbone_int8/chunk_0.onnx')
 expect(nextBackboneGraph('backbone_int8/chunk_6.onnx')).toBe('backbone_int8/chunk_7.onnx')
 expect(nextBackboneGraph('backbone_int8/chunk_7.onnx')).toBeUndefined()
 expect(nextBackboneGraph('decoder_fp16.onnx')).toBeUndefined()
})
it('starts reading the next graph, consumes its bytes exactly once and drains on retirement',async()=>{
 let finish!:()=>void
 const gate=new Promise<void>(r=>{finish=r})
 const read=vi.fn(async(path:string)=>{await gate;return new Uint8Array([path.endsWith('_data')?2:1])})
 const reader=new GraphAssetReader(read,true)
 reader.prefetch('embed_tokens_q4f16.onnx')
 expect(read).toHaveBeenCalledTimes(1)
 const next=reader.read('backbone_int8/chunk_0.onnx')
 let done=false
 const retirement=reader.drain().then(()=>{done=true})
 await Promise.resolve()
 expect(done).toBe(false)
 finish()
 expect(await next).toEqual({graph:new Uint8Array([1]),data:new Uint8Array([2])})
 await retirement
 expect(read).toHaveBeenCalledTimes(2)
})
it('does not lose a staged read error or issue unbounded prefetches',async()=>{
 const read=vi.fn(async()=>{throw Error('bad digest')})
 const reader=new GraphAssetReader(read,true)
 reader.prefetch('embed_tokens_q4f16.onnx')
 reader.prefetch('backbone_int8/chunk_0.onnx')
 await expect(reader.read('backbone_int8/chunk_0.onnx')).rejects.toThrow('bad digest')
 await reader.drain()
 expect(read).toHaveBeenCalledTimes(1)
})
it('sequential mode never stages an extra graph',()=>{
 const read=vi.fn(async()=>new Uint8Array())
 new GraphAssetReader(read,false).prefetch('embed_tokens_q4f16.onnx')
 expect(read).not.toHaveBeenCalled()
})
