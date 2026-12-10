import {copyFloatTensor} from '../numericTensor'
import {withTensorScope} from '../hooks/tensorScope'
import {createLiteRtRuntime,type BackendPreference,type ManagedLiteRtRuntimeContext} from '@lil-local/runtime-litert'
import type {Tensor} from '@litertjs/core'
import type {InferenceContext,ModelAdapter,TensorSpec} from '../adapters/types'
import {createModelLibraryAssetResolver,registerModelAssets} from '../modelStorage'
import {createSha256Hasher} from '@lil-local/browser-cache/verified'
import type {SessionAssetProvenance} from '../runtimePathReceipt'
import {telemetryWindowSince} from '../runtimePathProof'
import type {Progress,RunnerState,RawTensor,RunResult,PreflightResult} from './litertProtocol'
type Accelerator=BackendPreference
const SESSION_TELEMETRY_LIMIT=256
function normalizeOutputs(
  result: Tensor[] | Record<string, Tensor>,
  specs: TensorSpec[],
): Record<string, Tensor> {
  if (!Array.isArray(result)) return result
  return Object.fromEntries(
    result
      .map((tensor, index) => [specs[index]?.name ?? `output_${index}`, tensor] as const),
  )
}

function typedInput(value: unknown): Float32Array | Int32Array | Int8Array | Uint8Array | null {
  if (value instanceof Float32Array) return value
  if (value instanceof Int32Array) return value
  if (value instanceof Int8Array) return value
  if (value instanceof Uint8Array) return value
  return null
}

export function errorMessage(error: unknown): string {
  if (!(error instanceof Error)) return String(error)
  const cause = (error as Error & { cause?: unknown }).cause
  return cause ? `${error.message}: ${cause instanceof Error ? cause.message : String(cause)}` : error.message
}

function graphAccelerator(adapter: ModelAdapter, graph: string, requested: Accelerator): Accelerator {
  if (graph === 'main') return adapter.requiredBackend ?? requested
  return adapter.graphs?.find((entry) => entry.name === graph)?.requiredBackend ?? requested
}

function webNNOptionsFor(target: Accelerator) {
  return target === 'webnn' || target === 'auto'
    ? { devicePreference: 'npu' as const, powerPreference: 'high-performance' as const }
    : undefined
}


export class DirectLiteRtSession {
 constructor(private readonly runtimeAssetBase?:string){}
 private runtime:ManagedLiteRtRuntimeContext|undefined
 private adapter:ModelAdapter|undefined
 private target:Accelerator='auto'
 private evidence=new Map<string,SessionAssetProvenance>()
 async load(base:string,adapter:ModelAdapter,target:Accelerator,onProgress?:(value:Progress)=>void,signal?:AbortSignal):Promise<RunnerState>{
  if(this.runtime)throw new Error('Runtime already initialized')
  this.target=target
  this.adapter=adapter
  const graphEntries=[{name:'main',modelPath:adapter.metadata.modelPath},...(adapter.graphs??[])]
  const graphPaths=new Set(graphEntries.map(graph=>graph.modelPath))
  registerModelAssets(adapter.modelId,[...graphPaths])
  const assets=createModelLibraryAssetResolver(base)
  const evidence=this.evidence
  const runtime=await createLiteRtRuntime({
   backend:'auto',
   assetBase:this.runtimeAssetBase,
   reuseInitializedRuntime:true,
   assets:{
    ...assets,
          async resolve(asset, options) {
            const bytes = await assets.resolve(asset, options)
            if (!graphPaths.has(asset.path)) return bytes
            // The digest describes the actual bytes returned to this runtime;
            // without a publisher pin it is not a verification verdict.
            const observation: SessionAssetProvenance = {path:asset.path,bytes:bytes.byteLength,evidence:'observed-bytes'}
            try {
              const hash = createSha256Hasher()
              // Keep large diagnostic hashes cooperative and avoid copying the
              // checkpoint. This is load-time work, never repeated per inference.
              const view = new Uint8Array(bytes)
              const chunkBytes = 8 * 1024 * 1024
              for (let offset = 0; offset < view.length; offset += chunkBytes) {
                options?.signal?.throwIfAborted()
                hash.update(view.subarray(offset, offset + chunkBytes))
                if (offset + chunkBytes < view.length) await new Promise<void>(resolve => setTimeout(resolve, 0))
              }
              observation.sha256 = hash.digestHex()
              observation.evidence = 'observed-digest'
            } catch { /* evidence collection must not prevent loading */ }
            evidence.set(asset.path, observation)
            return bytes
          },

   },
   telemetryLimit:SESSION_TELEMETRY_LIMIT,
  })
  this.runtime=runtime
  signal?.throwIfAborted()
      for (const graph of graphEntries) {
        const effectiveTarget = graphAccelerator(adapter, graph.name, target)
        await runtime.liteRt.loadModel(graph.modelPath, {
          accelerator: effectiveTarget,
          signal: signal,
          webNNOptions: webNNOptionsFor(effectiveTarget),
          onProgress,
        })
      }


  return this.state()
 }
 private requireRuntime(){
  if(!this.runtime||!this.adapter)throw new Error('No model loaded')
  return {runtime:this.runtime,adapter:this.adapter,accelerator:this.target}
 }
 private state():RunnerState{
  const {runtime,adapter,accelerator}=this.requireRuntime()
  const effectiveTarget=graphAccelerator(adapter,'main',accelerator)
  const info=runtime.liteRt.getModelInfo(adapter.metadata.modelPath,{accelerator:effectiveTarget})??null
  return {info,backend:info?.resolvedBackend??runtime.backend,telemetry:runtime.liteRt.getTelemetry(),
   assetProvenance:[adapter.metadata.modelPath,...(adapter.graphs??[]).map(graph=>graph.modelPath)]
    .map(path=>this.evidence.get(path)??{path,evidence:'unknown' as const})}
 }
 async run(values:Record<string,unknown>):Promise<RunResult>{
  const {runtime,adapter,accelerator}=this.requireRuntime()
  const telemetryBefore=runtime.liteRt.getTelemetry()
      const { parsed, raw } = await withTensorScope(async scope => {
        if (adapter.run) {
          const ctx: InferenceContext = {
            predict: async (graph, inputs, signature) => {
              const graphPath = graph === 'main'
                ? adapter.metadata.modelPath
                : adapter.graphs?.find((entry) => entry.name === graph)?.modelPath
              if (!graphPath) throw new Error(`Unknown graph '${graph}' for ${adapter.modelId}`)
              const effectiveTarget = graphAccelerator(adapter, graph, accelerator)
              const options = {
                accelerator: effectiveTarget,
                label: `playground:${adapter.modelId}:${graph}`,
                webNNOptions: webNNOptionsFor(effectiveTarget),
              }
              scope.trackRecord(inputs)
              const result = signature
                ? await runtime.liteRt.predictWithSignature(graphPath, signature, inputs, options)
                : await runtime.liteRt.predict(graphPath, inputs, options)
              return scope.trackRecord(normalizeOutputs(result, []))
            },
            createTensor: (data, shape) => scope.track(runtime.liteRt.createTensor(data, shape)),
            releaseTensor: tensor => scope.release(tensor),
          }
          return { parsed: await adapter.run(values, ctx), raw: null }
        } else {
          let inputs = adapter.prepareInputs(values)
          if (!Object.keys(inputs).length && Object.keys(values).length) {
            inputs = {}
            for (const spec of adapter.inputSpecs) {
              const data = typedInput(values[spec.name])
              if (data) inputs[spec.name] = scope.track(runtime.liteRt.createTensor(data, spec.shape))
            }
          }

          // A caller-supplied tensor is borrowed; only adapter-created inputs are owned.
          const borrowed = new Set(Object.values(values))
          for (const tensor of Object.values(inputs)) if (!borrowed.has(tensor)) scope.track(tensor)
          const effectiveTarget = graphAccelerator(adapter, 'main', accelerator)
          const result = await runtime.liteRt.predict(adapter.metadata.modelPath, inputs, {
            accelerator: effectiveTarget,
            label: `playground:${adapter.modelId}`,
            webNNOptions: webNNOptionsFor(effectiveTarget),
          })
          const outputRecord = normalizeOutputs(result, adapter.outputSpecs)
          for (const tensor of Object.values(outputRecord)) if (!borrowed.has(tensor)) scope.track(tensor)
          const parsed = await adapter.parseOutputs(outputRecord)

          const raw: Record<string, RawTensor> = {}
          for (const spec of adapter.outputSpecs) {
            const tensor = outputRecord[spec.name]
            if (!tensor) continue
            const data = await tensor.data()
            raw[spec.name] = { data: copyFloatTensor(data), shape: spec.shape }
          }
          return { parsed, raw }
        }
      })

  const state=this.state()
  const window=telemetryWindowSince(telemetryBefore,state.telemetry,SESSION_TELEMETRY_LIMIT)
  return {...state,parsed,raw,telemetryStart:window.start,telemetryPossiblyTruncated:window.possiblyTruncated}
 }
 async preflight():Promise<PreflightResult>{
  const {runtime,adapter,accelerator}=this.requireRuntime()
  const effectiveTarget=graphAccelerator(adapter,'main',accelerator)
  const preflight=await runtime.liteRt.preflight(adapter.metadata.modelPath,{accelerator:effectiveTarget,webNNOptions:webNNOptionsFor(effectiveTarget)})
  return {...this.state(),preflight}
 }
 async dispose(){
  await this.runtime?.liteRt.disposeAsync()
  this.runtime=undefined
  this.adapter=undefined
 }
}
