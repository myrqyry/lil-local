import {workspaceAdmission,type WorkspaceLease} from '../workspaceAdmission'
import { copyFloatTensor } from '../numericTensor'
import { withTensorScope } from './tensorScope'
import { useCallback, useEffect, useRef, useState } from 'react'
import {
  createLiteRtRuntime,
  type BackendPreference,
  type LiteRtModelInfo,
  type LiteRtPreflightResult,
  type LiteRtTelemetryRecord,
  type ManagedLiteRtRuntimeContext,
} from '@lil-local/runtime-litert'
import type { Tensor } from '@litertjs/core'
import type { InferenceContext, ModelAdapter, TensorSpec } from '../adapters/types'
import { createModelLibraryAssetResolver, registerModelAssets } from '../modelStorage'
import { createSha256Hasher } from '@lil-local/browser-cache/verified'
import { getSessionEnvironment, type SessionAssetProvenance } from '../runtimePathReceipt'
import {
  createRuntimePathProof,
  telemetryWindowSince,
  type RuntimeOperation,
  type RuntimePathProof,
} from '../runtimePathProof'

const SESSION_TELEMETRY_LIMIT = 256

export type Accelerator = BackendPreference

export interface RawTensor {
  data: Float32Array
  shape: number[]
}

interface UseModelRunnerReturn {
  loadModel: (adapter: ModelAdapter, accelerator?: Accelerator) => Promise<void>
  unloadModel: () => Promise<void>
  runInference: (values: Record<string, unknown>) => Promise<void>
  preflightModel: () => Promise<void>
  outputs: Record<string, unknown> | null
  outputTensors: Record<string, RawTensor> | null
  outputSpecs: TensorSpec[]
  accelerator: Accelerator
  setAccelerator: (accelerator: Accelerator) => void
  resolvedAccelerator: string | null
  modelInfo: LiteRtModelInfo | null
  preflight: LiteRtPreflightResult | null
  telemetry: readonly LiteRtTelemetryRecord[]
  error: string | null
  operation: RuntimeOperation
  runtimePathProof: RuntimePathProof | null
  loading: boolean
  loaded: boolean
  downloadProgress: { loadedBytes: number; totalBytes?: number } | null
  modelBase: string
  setModelBase: (base: string) => void
}

function pageBase(): string {
  if (typeof document !== 'undefined' && document.baseURI) return document.baseURI
  if (typeof location !== 'undefined') return location.href
  return 'http://localhost/'
}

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

function errorMessage(error: unknown): string {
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

export function useModelRunner(): UseModelRunnerReturn {
  const [outputs, setOutputs] = useState<Record<string, unknown> | null>(null)
  const [outputTensors, setOutputTensors] = useState<Record<string, RawTensor> | null>(null)
  const [outputSpecs, setOutputSpecs] = useState<TensorSpec[]>([])
  const [error, setError] = useState<string | null>(null)
  const [operation, setOperation] = useState<RuntimeOperation>('idle')
  const [runtimePathProof, setRuntimePathProof] = useState<RuntimePathProof | null>(null)
  const [loaded, setLoaded] = useState(false)
  const [accelerator, setAccelerator] = useState<Accelerator>('auto')
  const [resolvedAccelerator, setResolvedAccelerator] = useState<string | null>(null)
  const [modelInfo, setModelInfo] = useState<LiteRtModelInfo | null>(null)
  const [preflight, setPreflight] = useState<LiteRtPreflightResult | null>(null)
  const [telemetry, setTelemetry] = useState<readonly LiteRtTelemetryRecord[]>([])
  const [downloadProgress, setDownloadProgress] = useState<{ loadedBytes: number; totalBytes?: number } | null>(null)
  const [modelBase, setModelBase] = useState(pageBase())
  const loading = operation !== 'idle'

  const runtimePromiseRef = useRef<Promise<ManagedLiteRtRuntimeContext> | null>(null)
  const adapterRef = useRef<ModelAdapter | null>(null)
  const loadControllerRef = useRef<AbortController | null>(null)
  const requestIdRef = useRef(0)
  const admissionRef = useRef<Promise<WorkspaceLease>|null>(null)
  const activeOperationRef = useRef<Promise<void>|null>(null)
  const retirementRef = useRef<Promise<void>>(Promise.resolve())

  const beginOperation = useCallback(() => {
    let finish!:()=>void
    const completion=new Promise<void>(resolve=>{finish=resolve})
    activeOperationRef.current=completion
    return ()=>{
      finish()
      if(activeOperationRef.current===completion)activeOperationRef.current=null
    }
  },[])

  const retireRuntime = useCallback(() => {
    loadControllerRef.current?.abort()
    loadControllerRef.current=null
    const admission=admissionRef.current
    const runtime=runtimePromiseRef.current
    const operation=activeOperationRef.current
    activeOperationRef.current=null
    admissionRef.current=null
    runtimePromiseRef.current=null
    adapterRef.current=null
    if(!admission&&!runtime&&!operation)return retirementRef.current
    const completion=(async()=>{
      await operation
      // Runtime creation itself may have failed before an instance existed.
      const context=await runtime?.catch(()=>undefined)
      await context?.liteRt.disposeAsync()
    })()
    const retirement=admission ? admission.then(
      lease=>lease.releaseAfter(completion),
      async()=>{await completion},
    ) : completion
    retirementRef.current=retirement
    return retirement
  },[])
  const assetEvidenceRef = useRef(new Map<string, SessionAssetProvenance>())
  const graphEvidencePaths = useRef(new Set<string>())

  const ensureRuntime = useCallback(() => {
    if (!runtimePromiseRef.current) {
      const assets = createModelLibraryAssetResolver(modelBase)
      const evidence = new Map<string, SessionAssetProvenance>()
      assetEvidenceRef.current = evidence
      runtimePromiseRef.current = createLiteRtRuntime({
        backend: 'auto',
        assets: {
          ...assets,
          async resolve(asset, options) {
            const bytes = await assets.resolve(asset, options)
            if (!graphEvidencePaths.current.has(asset.path)) return bytes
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
        telemetryLimit: SESSION_TELEMETRY_LIMIT,
      }).catch((cause) => {
        runtimePromiseRef.current = null
        throw cause
      })
    }
    return runtimePromiseRef.current
  }, [modelBase])

  const refreshRuntimeState = useCallback((runtime: ManagedLiteRtRuntimeContext, adapter: ModelAdapter, target: Accelerator) => {
    const effectiveTarget = graphAccelerator(adapter, 'main', target)
    const info = runtime.liteRt.getModelInfo(adapter.metadata.modelPath, { accelerator: effectiveTarget }) ?? null
    const nextTelemetry = runtime.liteRt.getTelemetry()
    setModelInfo(info)
    setResolvedAccelerator(info?.resolvedBackend ?? runtime.backend)
    setTelemetry(nextTelemetry)
    return { info, telemetry: nextTelemetry }
  }, [])

  const loadModel = useCallback(async (adapter: ModelAdapter, acc?: Accelerator) => {
    const target = acc ?? accelerator
    const requestId = ++requestIdRef.current
    const previousRetirement = retireRuntime()
    let finish: (()=>void)|undefined
    const controller = new AbortController()

    setOperation('model-load')
    setError(null)
    setRuntimePathProof(null)
    setLoaded(false)
    setPreflight(null)
    setOutputs(null)
    setOutputTensors(null)
    setDownloadProgress(null)

    try {
      await previousRetirement
      if (requestId !== requestIdRef.current) return
      loadControllerRef.current = controller
      finish=beginOperation()
      const admission=workspaceAdmission.acquire('LiteRT:'+adapter.modelId,controller.signal)
      admissionRef.current=admission
      await admission
      if(requestId!==requestIdRef.current || controller.signal.aborted)return
      const graphEntries = [
        { name: 'main', modelPath: adapter.metadata.modelPath },
        ...(adapter.graphs ?? []),
      ]
      const graphPaths = graphEntries.map((graph) => graph.modelPath)
      graphEvidencePaths.current = new Set(graphPaths)
      registerModelAssets(adapter.modelId, graphPaths)
      const runtime = await ensureRuntime()
      if (requestId !== requestIdRef.current || controller.signal.aborted) return

      for (const graph of graphEntries) {
        const effectiveTarget = graphAccelerator(adapter, graph.name, target)
        await runtime.liteRt.loadModel(graph.modelPath, {
          accelerator: effectiveTarget,
          signal: controller.signal,
          webNNOptions: webNNOptionsFor(effectiveTarget),
          onProgress: (progress) => setDownloadProgress(progress),
        })
      }

      if (requestId !== requestIdRef.current || controller.signal.aborted) return
      adapterRef.current = adapter
      setAccelerator(target)
      setLoaded(true)
      void getSessionEnvironment()
      refreshRuntimeState(runtime, adapter, target)
    } catch (cause) {
      if (requestId !== requestIdRef.current) return
      if (controller.signal.aborted) return
      adapterRef.current = null
      setModelInfo(null)
      setResolvedAccelerator(null)
      setError(errorMessage(cause))
    } finally {
      finish?.()
      if (requestId === requestIdRef.current) {
        if(adapterRef.current!==adapter){
          try{await retireRuntime()}catch(error){setError(errorMessage(error))}
        }
        if(requestId===requestIdRef.current)setOperation('idle')
      }
    }
  }, [accelerator, ensureRuntime, refreshRuntimeState, retireRuntime, beginOperation])

  const unloadModel = useCallback(async () => {
    const requestId=++requestIdRef.current
    const retirement=retireRuntime()

    setOperation('idle')
    setRuntimePathProof(null)
    setLoaded(false)
    setModelInfo(null)
    setResolvedAccelerator(null)
    setPreflight(null)
    setOutputs(null)
    setOutputTensors(null)
    setOutputSpecs([])
    setError(null)
    setDownloadProgress(null)

    try {
      await retirement
      if(requestId===requestIdRef.current)setTelemetry([])
    } catch (cause) {
      if(requestId===requestIdRef.current)setError(errorMessage(cause))
    }
  }, [retireRuntime])

  const runInference = useCallback(async (values: Record<string, unknown>) => {
    if(activeOperationRef.current)return
    const adapter = adapterRef.current
    if (!adapter) {
      setError('No model loaded')
      return
    }

    const finish=beginOperation()
    const requestId = requestIdRef.current
    setOperation('inference')
    setRuntimePathProof(null)
    setError(null)
    try {
      const runtime = await ensureRuntime()
      const telemetryBefore = runtime.liteRt.getTelemetry()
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
      if (requestId !== requestIdRef.current || adapterRef.current !== adapter) return
      setOutputTensors(raw)
      setOutputSpecs(raw ? adapter.outputSpecs : [])
      setOutputs(parsed)
      const runtimeState = refreshRuntimeState(runtime, adapter, accelerator)
      const window = telemetryWindowSince(telemetryBefore, runtimeState.telemetry, SESSION_TELEMETRY_LIMIT)
      const environment = await getSessionEnvironment()
      if (adapterRef.current !== adapter || requestId !== requestIdRef.current) return
      setRuntimePathProof(createRuntimePathProof({
        adapter,
        selectedBackend: accelerator,
        modelInfo: runtimeState.info,
        telemetry: runtimeState.telemetry,
        telemetryStart: window.start,
        telemetryPossiblyTruncated: window.possiblyTruncated,
        outputCount: Object.keys(parsed).length,
        environment,
        assetProvenance: [adapter.metadata.modelPath, ...(adapter.graphs ?? []).map(graph => graph.modelPath)]
          .map(path => assetEvidenceRef.current.get(path) ?? {path,evidence:'unknown' as const}),
      }))
    } catch (cause) {
      if (requestId === requestIdRef.current) setError(errorMessage(cause))
    } finally {
      finish()
      if (requestId === requestIdRef.current) setOperation('idle')
    }
  }, [accelerator, ensureRuntime, refreshRuntimeState, beginOperation])

  const preflightModel = useCallback(async () => {
    if(activeOperationRef.current)return
    const adapter = adapterRef.current
    if (!adapter) {
      setError('No model loaded')
      return
    }

    const finish=beginOperation()
    const requestId=requestIdRef.current
    setOperation('preflight')
    setError(null)
    try {
      const runtime = await ensureRuntime()
      const effectiveTarget = graphAccelerator(adapter, 'main', accelerator)
      const result = await runtime.liteRt.preflight(adapter.metadata.modelPath, {
        accelerator: effectiveTarget,
        webNNOptions: webNNOptionsFor(effectiveTarget),
      })
      if(requestId!==requestIdRef.current)return
      setPreflight(result)
      refreshRuntimeState(runtime, adapter, accelerator)
    } catch (cause) {
      if(requestId===requestIdRef.current)setError(errorMessage(cause))
    } finally {
      finish()
      if(requestId===requestIdRef.current)setOperation('idle')
    }
  }, [accelerator, ensureRuntime, refreshRuntimeState, beginOperation])

  useEffect(() => {
    return () => {
      requestIdRef.current += 1
      const retirement=retireRuntime()
      setOperation('idle')
      setRuntimePathProof(null)
      setLoaded(false)
      setModelInfo(null)
      setPreflight(null)
      setOutputs(null)
      setOutputTensors(null)
      setError(null)
      setDownloadProgress(null)
      void retirement.catch(error=>console.error('LiteRT retirement failed',error))
    }
  }, [modelBase,retireRuntime])

  return {
    loadModel,
    unloadModel,
    runInference,
    preflightModel,
    outputs,
    outputTensors,
    outputSpecs,
    accelerator,
    setAccelerator,
    resolvedAccelerator,
    modelInfo,
    preflight,
    telemetry,
    error,
    operation,
    runtimePathProof,
    loading,
    loaded,
    downloadProgress,
    modelBase,
    setModelBase,
  }
}
