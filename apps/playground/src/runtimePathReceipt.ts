import type { RuntimePathProof } from './runtimePathProof'
import { probeWasmCapabilities } from '@lil-local/runtime-litert'
import type { RuntimeCapabilities } from '@lil-local/inference-core'

export interface SessionEnvironment {
  userAgent?: string
  webgpu: {
    adapterAvailable?: boolean
    vendor?: string
    architecture?: string
    device?: string
    shaderF16?: boolean
  }
  wasm: RuntimeCapabilities['wasm']
}

/** Adapter availability is not evidence that inference ran on that adapter.
 * No device allocation or model download. Invoke only after explicit load/run. */
export async function captureSessionEnvironment(): Promise<SessionEnvironment> {
  const nav = globalThis.navigator as (Navigator & {gpu?: {
    requestAdapter(): Promise<{
      info?: {vendor?: string; architecture?: string; device?: string}
      features?: {has(name: string): boolean}
    } | null>
  }}) | undefined
  const webgpu: SessionEnvironment['webgpu'] = {}
  let timeout: ReturnType<typeof setTimeout> | undefined
  try {
    const adapter = nav?.gpu ? await Promise.race([
      nav.gpu.requestAdapter(),
      new Promise<never>((_,reject)=>{timeout=setTimeout(()=>reject(new Error('Adapter probe timed out')),1500)}),
    ]) : null
    webgpu.adapterAvailable = !!adapter
    if (adapter) {
      const info = adapter.info
      if (info?.vendor) webgpu.vendor = info.vendor
      if (info?.architecture) webgpu.architecture = info.architecture
      if (info?.device) webgpu.device = info.device
      if (adapter.features) webgpu.shaderF16 = adapter.features.has('shader-f16')
    }
  } catch {
    // A failed or redacted capability query does not establish absence.
  } finally {
    if (timeout !== undefined) clearTimeout(timeout)
  }
  return { userAgent: nav?.userAgent, webgpu, wasm: probeWasmCapabilities() }
}

// Lazily shared by explicit inference sessions in the current page. No query
// occurs merely from importing this module or browsing the catalog.
let environmentPromise: Promise<SessionEnvironment> | undefined
export function getSessionEnvironment(): Promise<SessionEnvironment> {
  return environmentPromise ??= captureSessionEnvironment()
}

export interface SessionAssetProvenance {
  path: string
  bytes?: number
  sha256?: string
  evidence: 'observed-bytes' | 'observed-digest' | 'manifest-declared' | 'sha256-verified' | 'unknown'
}

export interface SessionEvidenceReceipt {
  substrateId: string
  modelId: string
  modelRevision?: string
  requestedBackend?: string
  resolvedBackend?: string
  timings: {loadMs?: number; compileMs?: number; inferenceMs?: number}
  warnings: readonly string[]
  durableQualification?: unknown
  capturedAt: string
  environment?: SessionEnvironment
  assetProvenance?: readonly SessionAssetProvenance[]
  litertProof?: RuntimePathProof
}

export function createLiteRtSessionReceipt(proof: RuntimePathProof): SessionEvidenceReceipt {
  const events = proof.inferenceEvents
  return {
    substrateId: 'litertjs',
    modelId: proof.modelId,
    requestedBackend: proof.mainGraphRequestedBackend === 'unknown' ? undefined : proof.mainGraphRequestedBackend,
    resolvedBackend: proof.mainGraphResolvedBackend === 'unknown' ? undefined : proof.mainGraphResolvedBackend,
    timings: { compileMs: proof.compileTimingObserved === false ? undefined : proof.compileDurationMs,
      inferenceMs: events.length && !proof.telemetryPossiblyTruncated ? events.reduce((sum, event) => sum + event.inferenceDurationMs, 0) : undefined },
    warnings: ['Inference timing sums observed graph calls; it is not end-to-end wall time.',
      ...(proof.telemetryPossiblyTruncated ? ['Bounded runtime telemetry may be truncated; graph paths and event counts may be incomplete. Total inference timing is omitted.'] : [])],
    durableQualification: proof.durableVerification,
    capturedAt: proof.capturedAt,
    environment: proof.environment,
    assetProvenance: proof.assetProvenance,
    litertProof: proof,
  }
}

export function serializeSessionEvidenceReceipt(receipt: SessionEvidenceReceipt): string {
  return JSON.stringify({
    ...receipt,
    schemaVersion: 2,
    evidenceKind: 'current-session-runtime-path',
    interpretation: 'This receipt records one browser session. It does not promote durable model verification. Adapter capabilities are not execution-placement evidence.',
  }, null, 2) + '\n'
}

export interface RuntimePathReceipt {
  schemaVersion: 1
  evidenceKind: 'current-session-runtime-path'
  proof: RuntimePathProof
  interpretation: string
}

/** Serialize observed session telemetry without implying durable qualification. */
export function serializeRuntimePathReceipt(proof: RuntimePathProof): string {
  const receipt: RuntimePathReceipt = {
    schemaVersion: 1,
    evidenceKind: 'current-session-runtime-path',
    proof,
    interpretation: 'This receipt records one browser session. It does not promote durable model verification.',
  }
  return `${JSON.stringify(receipt, null, 2)}\n`
}

/** Download only the user-requested session evidence, not a qualification record. */
export function downloadRuntimePathReceipt(proof: RuntimePathProof): void {
  downloadReceiptJson(proof.modelId, serializeRuntimePathReceipt(proof))
}

export function downloadSessionEvidenceReceipt(receipt: SessionEvidenceReceipt): void {
  downloadReceiptJson(receipt.modelId, serializeSessionEvidenceReceipt(receipt))
}

function downloadReceiptJson(modelId: string, json: string): void {
  const blob = new Blob([json], { type: 'application/json' })
  const url = URL.createObjectURL(blob)
  const anchor = document.createElement('a')
  const safeModelId = modelId
    .replace(/[^a-zA-Z0-9._-]+/g, '-')
    .replace(/^\.+/, '')
    .slice(0, 96) || 'model'

  anchor.href = url
  anchor.download = `${safeModelId}-runtime-session.json`
  try {
    document.body.appendChild(anchor)
    anchor.click()
  } finally {
    anchor.remove()
    // A zero-delay revoke can invalidate downloads before slower browsers begin them.
    window.setTimeout(() => URL.revokeObjectURL(url), 60_000)
  }
}
