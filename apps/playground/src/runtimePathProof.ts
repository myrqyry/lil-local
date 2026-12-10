import type { SessionEnvironment, SessionAssetProvenance } from './runtimePathReceipt'
import type { LiteRtModelInfo, LiteRtTelemetryRecord } from '@lil-local/runtime-litert'
import type { ModelAdapter, ModelVerification } from './adapters/types'

export type RuntimeOperation = 'idle' | 'model-load' | 'preflight' | 'inference'

export interface RuntimePathInferenceEvent {
  graph: string
  modelPath: string
  requestedBackend: string
  resolvedBackend: string
  inferenceDurationMs: number
  outputCount?: number
  fallbackCount: number
  timestamp: string
}

export interface RuntimePathGraphBackend {
  graph: string
  modelPath: string
  requestedBackend: string
  resolvedBackend: string
  fallbackCount: number
}

export interface RuntimePathProof {
  modelId: string
  modelName: string
  modelPath: string
  selectedBackend: string
  mainGraphRequestedBackend: string
  mainGraphResolvedBackend: string
  compileDurationMs: number
  compileTimingObserved?: boolean
  telemetryPossiblyTruncated?: boolean
  fallbackCount: number
  outputCount: number
  graphBackends: readonly RuntimePathGraphBackend[]
  inferenceEvents: readonly RuntimePathInferenceEvent[]
  durableVerification: ModelVerification | null
  capturedAt: string
  environment?: SessionEnvironment
  executionContext?: 'worker'|'direct'
  assetProvenance?: readonly SessionAssetProvenance[]
}

interface CreateRuntimePathProofOptions {
  adapter: Pick<ModelAdapter, 'modelId' | 'metadata' | 'verification' | 'graphs'>
  selectedBackend: string
  modelInfo: LiteRtModelInfo | null
  telemetry: readonly LiteRtTelemetryRecord[]
  telemetryStart: number
  telemetryPossiblyTruncated?: boolean
  outputCount: number
  capturedAt?: string
  environment?: SessionEnvironment
  executionContext?: 'worker'|'direct'
  assetProvenance?: readonly SessionAssetProvenance[]
}

function copyVerification(verification: ModelVerification | undefined): ModelVerification | null {
  if (!verification) return null
  return {
    ...verification,
    backends: verification.backends ? [...verification.backends] : undefined,
  }
}

function graphName(adapter: CreateRuntimePathProofOptions['adapter'], modelPath: string): string {
  if (modelPath === adapter.metadata.modelPath) return 'main'
  return adapter.graphs?.find((graph) => graph.modelPath === modelPath)?.name ?? modelPath
}

/** The runtime exposes a bounded ring of record references. Find its last
 * pre-run entry rather than slicing at a length that stops growing at capacity.
 * If the boundary was evicted, retain the observed suffix but flag uncertainty. */
export function telemetryWindowSince(
  before: readonly LiteRtTelemetryRecord[],
  after: readonly LiteRtTelemetryRecord[],
  capacity: number,
): {start:number; possiblyTruncated:boolean} {
  if (!before.length) return {start:0,possiblyTruncated:after.length >= capacity}
  const boundary = after.indexOf(before[before.length - 1])
  return boundary >= 0
    ? {start:boundary+1,possiblyTruncated:false}
    : {start:0,possiblyTruncated:true}
}

/**
 * Build a session proof only from inference telemetry emitted by this run.
 *
 * This is deliberately separate from durable adapter verification. A successful
 * browser session can produce a recipe input without silently promoting the
 * adapter's persisted evidence level.
 */
export function createRuntimePathProof(options: CreateRuntimePathProofOptions): RuntimePathProof | null {
  const inferenceEvents = options.telemetry
    .slice(options.telemetryStart)
    .filter((entry) => entry.event === 'inference' && entry.inferenceDurationMs !== undefined)
    .map((entry): RuntimePathInferenceEvent => ({
      graph: graphName(options.adapter, entry.modelPath),
      modelPath: entry.modelPath,
      requestedBackend: entry.requestedBackend,
      resolvedBackend: entry.resolvedBackend,
      inferenceDurationMs: entry.inferenceDurationMs!,
      outputCount: entry.outputCount,
      fallbackCount: entry.fallbackCount,
      timestamp: entry.timestamp,
    }))

  if (inferenceEvents.length === 0) return null

  const graphBackendMap = new Map<string, RuntimePathGraphBackend>()
  for (const event of inferenceEvents) {
    graphBackendMap.set(event.graph, {
      graph: event.graph,
      modelPath: event.modelPath,
      requestedBackend: event.requestedBackend,
      resolvedBackend: event.resolvedBackend,
      fallbackCount: event.fallbackCount,
    })
  }
  const graphBackends = [...graphBackendMap.values()]
  const fallbackCount = graphBackends.reduce((total, graph) => total + graph.fallbackCount, 0)

  const mainTelemetry = options.telemetry.slice(options.telemetryStart).filter(entry => entry.event === 'inference' && entry.modelPath === options.adapter.metadata.modelPath).pop()
  const mainEvent = [...inferenceEvents]
    .reverse()
    .find((entry) => entry.modelPath === options.adapter.metadata.modelPath)
  return {
    modelId: options.adapter.modelId,
    modelName: options.adapter.metadata.name,
    modelPath: options.adapter.metadata.modelPath,
    selectedBackend: options.selectedBackend,
    mainGraphRequestedBackend: options.modelInfo?.requestedBackend ?? mainEvent?.requestedBackend ?? 'unknown',
    mainGraphResolvedBackend: options.modelInfo?.resolvedBackend ?? mainEvent?.resolvedBackend ?? 'unknown',
    compileDurationMs: options.modelInfo?.compileDurationMs ?? mainTelemetry?.compileDurationMs ?? 0,
    compileTimingObserved: options.modelInfo !== null || mainTelemetry !== undefined,
    telemetryPossiblyTruncated: options.telemetryPossiblyTruncated,
    fallbackCount,
    outputCount: options.outputCount,
    graphBackends,
    inferenceEvents,
    durableVerification: copyVerification(options.adapter.verification),
    capturedAt: options.capturedAt ?? new Date().toISOString(),
    environment: options.environment,
    assetProvenance: options.assetProvenance,
    executionContext: options.executionContext,
  }
}
