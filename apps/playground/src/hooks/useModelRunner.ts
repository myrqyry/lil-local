import {workspaceAdmission,type WorkspaceLease} from '../workspaceAdmission'
import { useCallback, useEffect, useRef, useState } from 'react'
import {
  type BackendPreference,
  type LiteRtModelInfo,
  type LiteRtPreflightResult,
  type LiteRtTelemetryRecord,
} from '@lil-local/runtime-litert'
import type { ModelAdapter, TensorSpec } from '../adapters/types'
import {registerModelAssets} from '../modelStorage'
import {createRunnerSession,type RunnerSession} from '../workers/litertSession'
import {errorMessage} from '../workers/litertEngine'
import type {RunnerState} from '../workers/litertProtocol'
import { getSessionEnvironment } from '../runtimePathReceipt'
import {
  createRuntimePathProof,
  type RuntimeOperation,
  type RuntimePathProof,
} from '../runtimePathProof'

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

  const runtimePromiseRef = useRef<RunnerSession | null>(null)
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
      await runtime?.dispose()
    })()
    const retirement=admission ? admission.then(
      lease=>lease.releaseAfter(completion),
      async()=>{await completion},
    ) : completion
    retirementRef.current=retirement
    return retirement
  },[])
  const refreshRuntimeState=useCallback((state:RunnerState)=>{
    setModelInfo(state.info)
    setResolvedAccelerator(state.backend)
    setTelemetry(state.telemetry)
  },[])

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
      registerModelAssets(adapter.modelId,[adapter.metadata.modelPath,...(adapter.graphs??[]).map(graph=>graph.modelPath)])
      const runtime=createRunnerSession(adapter,target)
      runtimePromiseRef.current=runtime
      const state=await runtime.load(new URL(modelBase,pageBase()).href,adapter,target,progress=>{
        if(requestId===requestIdRef.current)setDownloadProgress(progress)
      },controller.signal)
      if (requestId !== requestIdRef.current || controller.signal.aborted) return
      adapterRef.current = adapter
      setAccelerator(target)
      setLoaded(true)
      void getSessionEnvironment()
      refreshRuntimeState(state)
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
  }, [accelerator, modelBase, refreshRuntimeState, retireRuntime, beginOperation])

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
      const runtime=runtimePromiseRef.current
      if(!runtime)throw new Error('No runtime loaded')
      const result=await runtime.run(values)
      const {parsed,raw}=result
      if (requestId !== requestIdRef.current || adapterRef.current !== adapter) return
      setOutputTensors(raw)
      setOutputSpecs(raw ? adapter.outputSpecs : [])
      setOutputs(parsed)
      refreshRuntimeState(result)
      const environment = await getSessionEnvironment()
      if (adapterRef.current !== adapter || requestId !== requestIdRef.current) return
      setRuntimePathProof(createRuntimePathProof({
        adapter,
        selectedBackend: accelerator,
        modelInfo: result.info,
        telemetry: result.telemetry,
        telemetryStart: result.telemetryStart,
        telemetryPossiblyTruncated: result.telemetryPossiblyTruncated,
        outputCount: Object.keys(parsed).length,
        environment,
        assetProvenance: result.assetProvenance,
        executionContext:runtime.executionContext,
      }))
    } catch (cause) {
      if (requestId === requestIdRef.current) setError(errorMessage(cause))
    } finally {
      finish()
      if (requestId === requestIdRef.current) setOperation('idle')
    }
  }, [accelerator, refreshRuntimeState, beginOperation])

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
      const runtime=runtimePromiseRef.current
      if(!runtime)throw new Error('No runtime loaded')
      const result=await runtime.preflight()
      if(requestId!==requestIdRef.current)return
      setPreflight(result.preflight)
      refreshRuntimeState(result)
    } catch (cause) {
      if(requestId===requestIdRef.current)setError(errorMessage(cause))
    } finally {
      finish()
      if(requestId===requestIdRef.current)setOperation('idle')
    }
  }, [accelerator, refreshRuntimeState, beginOperation])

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
