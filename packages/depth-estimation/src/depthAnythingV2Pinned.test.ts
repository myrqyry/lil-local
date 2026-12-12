import {afterEach,beforeEach,describe,expect,it,vi} from 'vitest'
import {BrowserSubstrateRunner} from '@lil-local/inference-core'
import {createDepthAnythingV2Substrate,DEPTH_ANYTHING_V2} from './index'

const f=vi.hoisted(()=>({
  pipeline:vi.fn(async()=>({dispose:vi.fn()})),
  processor:vi.fn(),
  model:vi.fn(),
  dispose:vi.fn(),
  construct:vi.fn(),
  env:{backends:{onnx:{wasm:{wasmPaths:{}}}},useWasmCache:true},
}))
vi.mock('@huggingface/transformers',()=>({
  pipeline:f.pipeline,env:f.env,RawImage:class{},
  AutoProcessor:{from_pretrained:f.processor},
  AutoModelForDepthEstimation:{from_pretrained:f.model},
  DepthEstimationPipeline:class {
    constructor(options:unknown){f.construct(options)}
    dispose(){return f.dispose()}
  },
}))
describe('pinned DA2 component loading',()=>{
  beforeEach(()=>{
    vi.clearAllMocks()
    vi.stubGlobal('location',{origin:'http://localhost:3000'})
    f.processor.mockResolvedValue({processor:true})
    f.model.mockResolvedValue({model:true,dispose:f.dispose})
    f.dispose.mockResolvedValue(undefined)
  })
  afterEach(()=>vi.unstubAllGlobals())
  it.each(['wasm','webgpu'] as const)('uses exact revision for each component on %s without generic discovery',async backend=>{
    const runner=new BrowserSubstrateRunner(createDepthAnythingV2Substrate({backend,wasmBase:'/ort/'}))
    await runner.load()
    expect(f.pipeline).not.toHaveBeenCalled()
    const options={revision:DEPTH_ANYTHING_V2.revision,device:backend,dtype:backend==='wasm'?'q8':'fp16'}
    expect(f.processor).toHaveBeenCalledWith(DEPTH_ANYTHING_V2.id,options)
    expect(f.model).toHaveBeenCalledWith(DEPTH_ANYTHING_V2.id,options)
    expect(f.construct).toHaveBeenCalledWith({task:'depth-estimation',model:{model:true,dispose:f.dispose},processor:{processor:true}})
    await runner.dispose()
    expect(f.dispose).toHaveBeenCalledOnce()
  })
  it('does not allocate a model after processor load fails or is aborted',async()=>{
    const r=()=>new BrowserSubstrateRunner(createDepthAnythingV2Substrate({wasmBase:'/ort/'}))
    f.processor.mockRejectedValueOnce(new Error('processor failed'))
    await expect(r().load()).rejects.toThrow('processor failed')
    expect(f.model).not.toHaveBeenCalled()
    const abort=new AbortController()
    f.processor.mockImplementationOnce(async()=>{abort.abort();return {processor:true}})
    await expect(r().load(undefined,abort.signal)).rejects.toMatchObject({name:'AbortError'})
    expect(f.model).not.toHaveBeenCalled()
  })
  it('disposes the loaded model if aborted before pipeline creation',async()=>{
    const abort=new AbortController()
    f.model.mockImplementationOnce(async()=>{abort.abort();return {model:true,dispose:f.dispose}})
    const runner=new BrowserSubstrateRunner(createDepthAnythingV2Substrate({wasmBase:'/ort/'}))
    await expect(runner.load(undefined,abort.signal)).rejects.toMatchObject({name:'AbortError'})
    expect(f.dispose).toHaveBeenCalledOnce()
    expect(f.construct).not.toHaveBeenCalled()
  })
})
