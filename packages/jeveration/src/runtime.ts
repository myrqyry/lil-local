// Graph orchestration adapted from Apache-2.0 linoyts/Jeveration-WebGPU,
// revision 58726ce39396d4ea1f3d516c62319e6c441cb7e3.
import type * as Ort from 'onnxruntime-web'
import { Tokenizer } from '@huggingface/tokenizers'
import { verifiedAsset, JEVERATION_MODEL_REVISION, type JeverationAssets } from './assets'
import { checkAbort, ExclusiveGeneration } from './lifecycle'
import { editTexts,conditionRgb,patchifyRgb,sourceIds,sourcePositions,type JeverationEdit } from './conditional'
import {denseSpec,densePatches,denseIds,densePositions,assembleDense,convertDense,type JeverationDenseRequest,type JeverationDenseResult} from './dense'
import { GraphAssetReader } from './prefetch'
import { Rng, randomState, gumbel, sampleCodes, N_CODES, CODE_DIM, HIDDEN, CLIP_LEN } from './sampling'

export interface JeverationOptions {
  assets: JeverationAssets
  /** Explicit local ONNX WASM configuration; caller owns global ORT setup. */
  ort?: typeof Ort
  /** Opt-in one-backbone-graph host read-ahead; never retains GPU sessions. */
  prefetchBackbone?: boolean
}
export interface JeverationProgress { graph: string; phase: 'loading'|'running'|'released' }
export interface JeverationResult {
  rgb: Uint8Array
  codes: BigInt64Array
  width: 512; height: 512
  seed: number; elapsedMs: number
  modelRevision: string
  requestedBackend: 'webgpu'
}
function float(t: Ort.Tensor, length: number): Float32Array<ArrayBuffer> {
  const data=t.data
  if(!(data instanceof Float32Array)||data.length!==length||!data.every(Number.isFinite))
    throw new Error('Unexpected or nonfinite Jeveration FP32 output')
  return data.slice()
}
function floats(bytes: Uint8Array<ArrayBuffer>): Float32Array {
  if(bytes.length%4)throw new Error('Invalid FP32 asset')
  // All pinned asset floats are little-endian.
  const view=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength)
  return Float32Array.from({length:bytes.length/4},(_,i)=>view.getFloat32(i*4,true))
}

export class JeverationSession {
  private lifecycle=new ExclusiveGeneration()
  private cleanupFailure?: unknown
  constructor(private readonly options: JeverationOptions) {}

  generate(prompt: string, seed=42, options: {signal?:AbortSignal;progress?:(p:JeverationProgress)=>void;edit?:JeverationEdit}={}): Promise<JeverationResult> {
    return this.lifecycle.run(async signal=>{
      if(this.cleanupFailure)throw new Error('Previous Jeveration graph release failed; retire runtime')
      if(typeof prompt!=='string'||(!prompt.trim()&&options.edit?.mode!=='colorize')||prompt.length>8192)throw new Error('Prompt must contain 1–8192 characters')
      const edit=options.edit, texts=edit?editTexts(edit.mode,prompt):undefined
      const rgbSource=edit?conditionRgb(edit.rgb,edit.mode):undefined
      const rng=new Rng(seed)
      const started=performance.now()
      const adapter=await navigator.gpu?.requestAdapter({powerPreference:'high-performance'})
      if(!adapter||adapter.info.isFallbackAdapter||!adapter.features.has('shader-f16'))throw new Error('Hardware WebGPU shader-f16 required')
      checkAbort(signal)
      const ort=this.options.ort??await import('onnxruntime-web/webgpu')
      const bytes=(path:string)=>verifiedAsset(this.options.assets,path,signal)
      const graphReader=new GraphAssetReader(bytes,!edit&&this.options.prefetchBackbone===true)
      try {
        const json=async(path:string)=>JSON.parse(new TextDecoder().decode(await bytes(path)))
        const {T,I,run}=this.graphRuntime(ort,bytes,graphReader,signal,options.progress)
        const tpl=await json('assets/prompt_template.json'),sampling=await json('assets/sampling.json')
        const codebook=floats(await bytes('assets/codebook_std.bin')),mask=floats(await bytes('assets/mask_emb.bin'))
        const qwen=new Tokenizer(await json('tokenizer/qwen/tokenizer.json'),await json('tokenizer/qwen/tokenizer_config.json'))
        const clip=new Tokenizer(await json('tokenizer/clip/tokenizer.json'),await json('tokenizer/clip/tokenizer_config.json'))
        const ids:number[]=texts?sourceIds(qwen.encode(texts.instruction,{add_special_tokens:false}).ids):[...tpl.head_ids,...qwen.encode(prompt,{add_special_tokens:false}).ids.slice(0,tpl.max_prompt_tokens),...tpl.tail_ids]
        const vision=rgbSource?await run('conditional/vision/vision_encoder_q4.onnx',{pixel_values:T(patchifyRgb(rgbSource),[1024,1536]),image_grid_thw:I(BigInt64Array.of(1n,32n,32n),[1,3])},'image_features',256*HIDDEN):undefined
        const {state,t}=randomState(rng,codebook,mask,sampling.mask_prob,sampling.state_noise)
        const noise=gumbel(rng)
        const tail=await run('decision_embed_fp16.onnx',{state:T(state,[1,N_CODES,CODE_DIM]),t:T(t,[1])},'tail',N_CODES*HIDDEN)
        const emb=await run('embed_tokens_q4f16.onnx',{input_ids:I(BigInt64Array.from(ids.map(BigInt)),[1,ids.length])},'inputs_embeds',ids.length*HIDDEN)
        const length=ids.length+N_CODES+(vision?256:0)
        let hidden=new Float32Array(length*HIDDEN)
        if(vision){hidden.set(emb.subarray(0,4*HIDDEN));hidden.set(vision,4*HIDDEN);hidden.set(emb.subarray(4*HIDDEN),260*HIDDEN)}else hidden.set(emb)
        hidden.set(tail,(length-N_CODES)*HIDDEN)
        const pos=vision?sourcePositions(length):BigInt64Array.from({length:3*length},(_,i)=>BigInt(i%length))
        for(let i=0;i<8;i++){
          hidden=await run((edit?'conditional/backbone/':'')+'backbone_int8/chunk_'+i+'.onnx',{hidden_in:T(hidden,[1,length,HIDDEN]),position_ids:I(pos,[3,1,length])},'hidden_out',(i===7?N_CODES:length)*HIDDEN)
        }
        const logits=await run('head_fp16.onnx',{hidden:T(hidden,[1,N_CODES,HIDDEN]),state:T(state,[1,N_CODES,CODE_DIM]),t:T(t,[1])},'logits',128*8192)
        const codes=sampleCodes(logits,noise)
        const clipIds=clip.encode((texts?.decoderText??prompt).toLowerCase().trim().replace(/\s+/g,' ')).ids
        const body=clipIds.slice(0,CLIP_LEN)
        if(body.length===CLIP_LEN)body[CLIP_LEN-1]=clipIds[clipIds.length-1]
        const padded=new BigInt64Array(CLIP_LEN);body.forEach((v,i)=>{padded[i]=BigInt(v)})
        // The CLIP output ABI is fixed in the pinned graph.
        const guidance=await run('clip_text_fp16.onnx',{clip_ids:I(padded,[1,CLIP_LEN])},'text_guidance',CLIP_LEN*768)
        const source=new Float32Array(rgbSource?.length??0)
        if(rgbSource)for(let c=0;c<3;c++)for(let i=0;i<512*512;i++)source[c*512*512+i]=rgbSource[3*i+c]/255
        const image=rgbSource&&texts?await run('conditional/decoder/source_decoder_fp16.onnx',{codes:I(codes,[1,N_CODES]),text_guidance:T(guidance,[1,CLIP_LEN,768]),source:T(source,[1,3,512,512]),task:I(BigInt64Array.of(BigInt(texts.task)),[1])},'image',512*512*3):await run('decoder_fp16.onnx' ,{codes:I(codes,[1,N_CODES]),text_guidance:T(guidance,[1,CLIP_LEN,768])},'image',512*512*3)
        const rgb=new Uint8Array(image.length),hw=512*512
        for(let c=0;c<3;c++)for(let i=0;i<hw;i++)rgb[i*3+c]=Math.round(Math.min(1,Math.max(0,image[c*hw+i]))*255)
        return {rgb,codes,width:512,height:512,seed,elapsedMs:performance.now()-started,modelRevision:JEVERATION_MODEL_REVISION,requestedBackend:'webgpu'}
      } finally { await graphReader.drain() }
    },options.signal)
  }

  private graphRuntime(ort:typeof Ort,bytes:(path:string)=>Promise<Uint8Array<ArrayBuffer>>,graphReader:GraphAssetReader,signal:AbortSignal,progress?: (p:JeverationProgress)=>void){
        const T=(data:Float32Array,dims:number[])=>new ort.Tensor('float32',data,dims)
        const I=(data:BigInt64Array,dims:number[])=>new ort.Tensor('int64',data,dims)
        const run=async(name:string,inputs:Record<string,Ort.Tensor>,output:string,length:number)=>{
          let session:Ort.InferenceSession|undefined,outputs:Ort.InferenceSession.ReturnType|undefined
          try {
            checkAbort(signal);progress?.({graph:name,phase:'loading'})
            const inline=name==='conditional/decoder/source_decoder_fp16.onnx'||name.startsWith('dense/heads/')
            const {graph,data}=inline?{graph:await bytes(name),data:undefined}:await graphReader.read(name)
            checkAbort(signal)
            graphReader.prefetch(name)
            session=await ort.InferenceSession.create(graph,{executionProviders:['webgpu'],graphOptimizationLevel:'all',
              ...(data?{externalData:[{path:name.split('/').pop()+'_data',data}]}:{})})
            checkAbort(signal);progress?.({graph:name,phase:'running'})
            outputs=await session.run(inputs)
            checkAbort(signal)
            const tensor=outputs[output]??(output==='hidden_out'?outputs.hidden:undefined)
            if(!tensor)throw new Error('Missing Jeveration output: '+output)
            return float(tensor,length)
          } finally {
            // No concurrent run or next graph until native release settles.
            try {
              for(const t of Object.values(outputs??{}))t.dispose()
              for(const t of Object.values(inputs))t.dispose()
            } finally {
              if(session){
                try { await session.release() }
                catch(error){this.cleanupFailure=error;throw error}
                progress?.({graph:name,phase:'released'})
              }
            }
          }
        }
    return {T,I,run}
  }

  predictDense(request:JeverationDenseRequest, options:{signal?:AbortSignal;progress?:(p:JeverationProgress)=>void}={}):Promise<JeverationDenseResult>{
    return this.lifecycle.run(async signal=>{
      if(this.cleanupFailure)throw Error('Previous Jeveration graph release failed; retire runtime')
      const {task,width,height}=request,spec=denseSpec(task),started=performance.now()
      const patches=densePatches(request.rgb,width,height)
      const adapter=await navigator.gpu?.requestAdapter({powerPreference:'high-performance'})
      if(!adapter||adapter.info.isFallbackAdapter||!adapter.features.has('shader-f16'))throw Error('Hardware WebGPU shader-f16 required')
      checkAbort(signal)
      const ort=this.options.ort??await import('onnxruntime-web/webgpu')
      const bytes=(path:string)=>verifiedAsset(this.options.assets,path,signal)
      const reader=new GraphAssetReader(bytes,false)
      const {T,I,run}=this.graphRuntime(ort,bytes,reader,signal,options.progress)
      try{
        const json=async(path:string)=>JSON.parse(new TextDecoder().decode(await bytes(path)))
        const qwen=new Tokenizer(await json('tokenizer/qwen/tokenizer.json'),await json('tokenizer/qwen/tokenizer_config.json'))
        const ids=denseIds(qwen.encode(spec.instruction,{add_special_tokens:false}).ids)
        const vision=await run('conditional/vision/vision_encoder_q4.onnx',{pixel_values:T(patches,[1728,1536]),image_grid_thw:I(BigInt64Array.of(1n,36n,48n),[1,3])},'image_features',432*HIDDEN)
        const q=await run('dense/heads/queries.onnx',{vision:T(vision,[1,432,HIDDEN])},'queries',432*HIDDEN)
        const emb=await run('embed_tokens_q4f16.onnx',{input_ids:I(BigInt64Array.from(ids.map(BigInt)),[1,ids.length])},'inputs_embeds',ids.length*HIDDEN)
        const length=ids.length+864,pos=densePositions(ids.length)
        let hidden=new Float32Array(length*HIDDEN)
        hidden.set(emb.subarray(0,4*HIDDEN));hidden.set(vision,4*HIDDEN);hidden.set(emb.subarray(4*HIDDEN),436*HIDDEN);hidden.set(q,(length-432)*HIDDEN)
        for(let i=0;i<8;i++)hidden=await run('dense/backbone/backbone_int8/chunk_'+i+'.onnx',{hidden_in:T(hidden,[1,length,HIDDEN]),position_ids:I(pos,[3,1,length])},'hidden_out',(i===7?432:length)*HIDDEN)
        const windows=await run('dense/heads/'+task+'.onnx',{hidden:T(hidden,[1,432,HIDDEN])},'windows',432*256*spec.channels)
        const values=convertDense(task,assembleDense(windows,spec.channels,width,height),width,height)
        checkAbort(signal)
        return {task,values,width,height,channels:task==='normal'?3:1,elapsedMs:performance.now()-started,modelRevision:JEVERATION_MODEL_REVISION,requestedBackend:'webgpu'}
      }finally{await reader.drain()}
    },options.signal)
  }

  async dispose():Promise<void>{
    await this.lifecycle.dispose()
    if(this.cleanupFailure)throw this.cleanupFailure
  }
}
