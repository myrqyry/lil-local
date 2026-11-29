import { afterEach, describe, expect, it, vi } from 'vitest'
import { createSlimSamSession } from './runtime'

const mock = vi.hoisted(() => {
  const tensor = (data = new Uint8Array([1,1,1,1]), dims = [1,1,2,2]) => ({data,dims,dispose:vi.fn()})
  const encode = vi.fn(async () => ({image_embeddings:tensor(),image_positional_embeddings:tensor()}))
  const model = Object.assign(vi.fn(async () => ({pred_masks:tensor(),iou_scores:tensor(new Uint8Array([1]),[1])})),
    {get_image_embeddings:encode,dispose:vi.fn(async()=>{})})
  const processor = Object.assign(vi.fn(async () => ({pixel_values:tensor(),original_sizes:[[2,2]],reshaped_input_sizes:[[2,2]]})),
    {reshape_input_points:vi.fn(()=>tensor()),post_process_masks:vi.fn(async()=>[tensor()])})
  return {tensor,model,processor,encode,load:vi.fn(async()=>model),decode:vi.fn(async()=>({width:2,height:2})),loadProcessor:vi.fn(async()=>processor)}
})
vi.mock('@huggingface/transformers', () => ({
  env:{}, RawImage:{fromBlob:mock.decode}, SamModel:{from_pretrained:mock.load},
  AutoProcessor:{from_pretrained:mock.loadProcessor},
  Tensor: class { dispose=vi.fn() },
}))
afterEach(()=>{vi.clearAllMocks();vi.unstubAllGlobals()})
const image = () => new Blob(['image'],{type:'image/png'})

describe('bounded SlimSAM session',()=>{
  it('preserves the default WASM Q8 selection and requires explicit hardware FP16 opt-in',async()=>{
    const cpu=createSlimSamSession()
    await cpu.select(image(),{x:0,y:0})
    expect(mock.load).toHaveBeenCalledWith(expect.any(String),expect.objectContaining({device:'wasm',dtype:'q8'}))
    await cpu.dispose()
    vi.stubGlobal('navigator',{gpu:{requestAdapter:vi.fn().mockResolvedValue({info:{isFallbackAdapter:false},features:new Set(['shader-f16'])})}})
    const gpu=createSlimSamSession({backend:'webgpu-fp16'})
    await gpu.select(image(),{x:0,y:0})
    expect(mock.load).toHaveBeenLastCalledWith(expect.any(String),expect.objectContaining({device:'webgpu',dtype:'fp16'}))
    await gpu.dispose()
  })
  it('rejects missing FP16 capability before loading, and does not silently fall back',async()=>{
    vi.stubGlobal('navigator',{gpu:{requestAdapter:vi.fn().mockResolvedValue({info:{isFallbackAdapter:false},features:new Set()})}})
    const gpu=createSlimSamSession({backend:'webgpu-fp16'})
    await expect(gpu.select(image(),{x:0,y:0})).rejects.toThrow(/shader-f16/)
    expect(mock.load).not.toHaveBeenCalled()
    await gpu.dispose()
    vi.stubGlobal('navigator',{gpu:{requestAdapter:vi.fn().mockResolvedValue({info:{isFallbackAdapter:false},features:new Set(['shader-f16'])})}})
    mock.load.mockRejectedValueOnce(new Error('GPU allocation failed'))
    const failed=createSlimSamSession({backend:'webgpu-fp16'})
    await expect(failed.select(image(),{x:0,y:0})).rejects.toThrow('GPU allocation failed')
    expect(mock.load).toHaveBeenCalledTimes(1)
    expect(mock.load).toHaveBeenCalledWith(expect.any(String),expect.objectContaining({device:'webgpu',dtype:'fp16'}))
    await failed.dispose()
  })
  it('reuses one model and exact Blob embeddings, releases on replacement and disposal',async()=>{
    const session=createSlimSamSession()
    const a=image(),b=image()
    await session.select(a,{x:0,y:0})
    const first=await mock.encode.mock.results[0].value
    const inputs=await mock.processor.mock.results[0].value
    const output=await mock.model.mock.results[0].value
    const masks=await mock.processor.post_process_masks.mock.results[0].value
    expect(inputs.pixel_values.dispose).toHaveBeenCalledOnce()
    expect(output.pred_masks.dispose).toHaveBeenCalledOnce()
    expect(output.iou_scores.dispose).toHaveBeenCalledOnce()
    expect(masks[0].dispose).toHaveBeenCalledOnce()
    await session.select(a,{x:1,y:1})
    expect(mock.load).toHaveBeenCalledTimes(1)
    expect(mock.decode).toHaveBeenCalledTimes(1)
    expect(mock.encode).toHaveBeenCalledTimes(1)
    expect(mock.model).toHaveBeenCalledTimes(2)
    expect(first.image_embeddings.dispose).not.toHaveBeenCalled()
    await session.select(b,{x:0,y:0})
    expect(mock.encode).toHaveBeenCalledTimes(2)
    expect(first.image_embeddings.dispose).toHaveBeenCalledOnce()
    expect(first.image_positional_embeddings.dispose).toHaveBeenCalledOnce()
    const second=await mock.encode.mock.results[1].value
    await session.dispose()
    await session.dispose()
    expect(second.image_embeddings.dispose).toHaveBeenCalledOnce()
    expect(mock.model.dispose).toHaveBeenCalledOnce()
    await expect(session.select(b,{x:0,y:0})).rejects.toThrow(/disposed/)
  })
  it('rejects invalid points before loading and overlapping operations while busy',async()=>{
    const session=createSlimSamSession(),a=image()
    await expect(session.select(a,{x:9,y:0})).rejects.toThrow(/outside/)
    expect(mock.load).not.toHaveBeenCalled()
    const pending=session.select(a,{x:1,y:1})
    await expect(session.select(a,{x:0,y:0})).rejects.toThrow(/busy/)
    await expect(session.dispose()).rejects.toThrow(/busy/)
    await pending
    await session.dispose()
  })
  it('releases a model when processor initialization fails and allows retry',async()=>{
    const session=createSlimSamSession(),a=image()
    mock.loadProcessor.mockRejectedValueOnce(new Error('processor failed'))
    await expect(session.select(a,{x:0,y:0})).rejects.toThrow('processor failed')
    expect(mock.model.dispose).toHaveBeenCalledOnce()
    await session.select(a,{x:0,y:0})
    expect(mock.load).toHaveBeenCalledTimes(2)
    await session.dispose()
  })
})
