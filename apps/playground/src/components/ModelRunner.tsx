import { useCallback, useEffect, useMemo, useState } from 'react'
import { Delete2Regular, StorageRegular } from '@mingcute/react/core-regular'
import { useModelRunner } from '../hooks/useModelRunner'
import type { Accelerator } from '../hooks/useModelRunner'
import type { ModelAdapter, TensorSpec } from '../adapters/types'
import { getTartGuideMessage } from '../tartGuide'
import { downloadRuntimePathReceipt } from '../runtimePathReceipt'
import {
  clearStoredModels,
  listOrphanedModels,
  listStoredModels,
  removeOrphanedModel,
  removeStoredModel,
  type StoredModelInfo,
} from '../modelStorage'
import ModelList from './ModelList'
import CommunityBrowser from './CommunityBrowser'
import InputEditor from './InputEditor'
import ImageInput from './ImageInput'
import AudioInput from './AudioInput'
import OutputViewer from './OutputViewer'
import TartGuide from './TartGuide'
import LabHeader, {type LabView} from './LabHeader'
import { FAVORITES_KEY, readFavorites, toggleFavorite } from '../catalogNavigation'

function isVisionSpec(spec: TensorSpec): boolean {
  const s = spec.shape
  if (s.length !== 4) return false
  if (s[2] > 4 && s[3] > 4) return true
  if (s[1] > 4 && s[2] > 4 && s[3] >= 1 && s[3] <= 4) return true
  return false
}

function isAudioSpec(spec: TensorSpec): boolean {
  const s = spec.shape
  return s.length === 2 && s[0] === 1 && s[1] > 256
}

interface ModelRunnerProps {
  adapters: ModelAdapter[]
  selectedId?: string | null
  onSelect?: (id: string | null) => void
}

const ACCEL_OPTIONS: { value: Accelerator; label: string }[] = [
  { value: 'auto', label: 'Auto (GPU → NPU → CPU)' },
  { value: 'webgpu', label: 'WebGPU' },
  { value: 'webnn', label: 'WebNN' },
  { value: 'wasm', label: 'WASM (CPU)' },
]

function formatBytes(bytes: number): string {
  if (bytes === 0) return '0 B'
  const k = 1024
  const sizes = ['B', 'KB', 'MB', 'GB']
  const i = Math.floor(Math.log(bytes) / Math.log(k))
  return `${parseFloat((bytes / Math.pow(k, i)).toFixed(1))} ${sizes[i]}`
}

function progressPercent(progress: { loadedBytes: number; totalBytes?: number } | null): number {
  if (!progress || !progress.totalBytes) return 0
  return Math.min(100, Math.round((progress.loadedBytes / progress.totalBytes) * 100))
}

function metric(value: number | undefined): string {
  return value === undefined ? '—' : `${Math.round(value)} ms`
}

export default function ModelRunner({ adapters, onSelect }: ModelRunnerProps) {
  const {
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
  } = useModelRunner()
  const [selectedAdapter, setSelectedAdapter] = useState<ModelAdapter | null>(null)
  const [inputValues, setInputValues] = useState<Record<string, unknown>>({})
  const [search, setSearch] = useState('')
  const [view, setView] = useState<LabView>('library')
  const [favoriteIds,setFavoriteIds] = useState<string[]>(()=> {
    try { return readFavorites(localStorage.getItem(FAVORITES_KEY)) } catch { return [] }
  })
  const favorites = useMemo(()=>new Set(favoriteIds),[favoriteIds])
  useEffect(()=>{try { localStorage.setItem(FAVORITES_KEY, JSON.stringify(favoriteIds)) } catch { /* storage unavailable */ }},[favoriteIds])
  const [pendingRemoval,setPendingRemoval] = useState<{kind:'all'|'stored'|'orphan',id?:string}|null>(null)
  const navigate = (next:LabView) => {setView(next);setPendingRemoval(null);window.scrollTo({top:0,behavior:'instant'})}

  const [downloadingId, setDownloadingId] = useState<string | null>(null)
  const [loadedModelId, setLoadedModelId] = useState<string | null>(null)
  const [storedModels, setStoredModels] = useState<StoredModelInfo[]>([])
  const [orphanedModels, setOrphanedModels] = useState<StoredModelInfo[]>([])
  const [storageBusy, setStorageBusy] = useState(false)
  const [modelBaseInput, setModelBaseInput] = useState(modelBase)

  // ponytail: merge so image + text + scalar widgets can coexist on one adapter (e.g. CLIPSeg).
  const mergeInput = useCallback((values: Record<string, unknown>) => {
    setInputValues(prev => ({ ...prev, ...values }))
  }, [])

  const refreshStoredModels = useCallback(async () => {
    setStoredModels(await listStoredModels(modelBase))
    setOrphanedModels(await listOrphanedModels(modelBase))
  }, [modelBase])

  useEffect(() => {
    void refreshStoredModels()
  }, [refreshStoredModels])

  const handleSelect = (adapter: ModelAdapter) => {
    if (selectedAdapter?.modelId !== adapter.modelId) {
      setSelectedAdapter(adapter)
      setInputValues({})
    }
    navigate('workbench')
  }

  const handleLoad = async (adapter: ModelAdapter) => {
    if (adapter.isPipeline || adapter.disabled || loading || storageBusy) return
    navigate('workbench')
    setSelectedAdapter(adapter)
    setInputValues({})
    setDownloadingId(adapter.modelId)
    setLoadedModelId(adapter.modelId)
    try {
      await loadModel(adapter)
      await refreshStoredModels()
    } finally {
      setDownloadingId(null)
    }
  }

  const handleUnload = async (adapter?: ModelAdapter) => {
    if (adapter && loadedModelId !== adapter.modelId) return
    await unloadModel()
    setLoadedModelId(null)
  }

  const handleRemoveStored = async (modelId: string) => {
    setStorageBusy(true)
    try {
      if (loadedModelId === modelId) await handleUnload()
      await removeStoredModel(modelId, modelBase)
      await refreshStoredModels()
    } finally {
      setStorageBusy(false)
    }
  }

  // Reclaims only the bytes written under a previous base. The live copy is a
  // different cache entry and must survive, so this does not unload the model.
  const handleRemoveOrphaned = async (modelId: string) => {
    setStorageBusy(true)
    try {
      await removeOrphanedModel(modelId, modelBase)
      await refreshStoredModels()
    } finally {
      setStorageBusy(false)
    }
  }

  const handleClearStored = async () => {
    setStorageBusy(true)
    try {
      if (loadedModelId) await handleUnload()
      await clearStoredModels()
      await refreshStoredModels()
    } finally {
      setStorageBusy(false)
    }
  }

  const handleAcceleratorChange = (next: Accelerator) => {
    if (loadedModelId) void handleUnload()
    setAccelerator(next)
  }

  const commitModelBase = () => {
    if (loadedModelId) void handleUnload()
    setModelBase(modelBaseInput)
  }

  const filtered = search
    ? adapters.filter(a =>
        a.metadata.name.toLowerCase().includes(search.toLowerCase()) ||
        a.metadata.description.toLowerCase().includes(search.toLowerCase()) ||
        a.metadata.tags.some(t => t.toLowerCase().includes(search.toLowerCase())) ||
        a.modelId.toLowerCase().includes(search.toLowerCase())
      )
    : adapters

  const storedModelMap = useMemo(
    () => new Map(storedModels.map((model) => [model.modelId, model])),
    [storedModels],
  )
  const selectedLoaded = !!selectedAdapter && !selectedAdapter.isPipeline && loaded && loadedModelId === selectedAdapter.modelId
  const backendConstraints = selectedAdapter && !selectedAdapter.isPipeline
    ? [
        ...(selectedAdapter.requiredBackend ? [{ graph: 'main', backend: selectedAdapter.requiredBackend }] : []),
        ...(selectedAdapter.graphs ?? [])
          .filter((graph) => graph.requiredBackend)
          .map((graph) => ({ graph: graph.name, backend: graph.requiredBackend! })),
      ]
    : []
  const activeBackendOverrides = accelerator === 'auto'
    ? []
    : backendConstraints.filter((constraint) => constraint.backend !== accelerator)
  const mainExecutionBackend = selectedLoaded
    ? modelInfo?.requestedBackend ?? resolvedAccelerator
    : accelerator === 'auto'
      ? null
      : accelerator
  const mixedBackendConstraints = backendConstraints.filter((constraint) =>
    mainExecutionBackend ? constraint.backend !== mainExecutionBackend : accelerator === 'auto'
  )
  const runtimeFallbackCount = selectedLoaded
    ? runtimePathProof?.fallbackCount ?? modelInfo?.fallbackCount ?? 0
    : 0
  const storedBytes = storedModels.reduce((total, model) => total + model.bytes, 0)
  const orphanedBytes = orphanedModels.reduce((total, model) => total + model.bytes, 0)
  const recentTelemetry = telemetry.slice(-4).reverse()
  const tartGuide = getTartGuideMessage({
    selectedModelName: selectedAdapter?.metadata.name ?? null,
    operation,
    loaded: selectedLoaded,
    progressPercent: downloadProgress?.totalBytes ? progressPercent(downloadProgress) : null,
    error,
    requestedBackend: accelerator,
    resolvedBackend: selectedLoaded ? resolvedAccelerator : null,
    backendOverrides: activeBackendOverrides,
    runtimeGraphBackends: runtimePathProof?.graphBackends ?? [],
    fallbackCount: runtimeFallbackCount,
    preflightComplete: selectedLoaded && preflight !== null,
    pathProofAvailable: selectedLoaded && runtimePathProof !== null,
  })


  const activeName = loaded && loadedModelId ? adapters.find(a=>a.modelId===loadedModelId)?.metadata.name : undefined
  const sessionLabel = loading ? (operation==='model-load'?'Loading model…':operation==='inference'?'Running inference…':'Checking runtime…') : activeName
  return (
    <div className="app-shell min-h-screen">
      <LabHeader view={view} onNavigate={navigate} sessionLabel={sessionLabel} busy={loading}/>
      <div className="lab-content">
        <main hidden={view!=='workbench'} className="workbench-page">
          <div className="page-heading">
            <div><p className="page-kicker">Workbench</p><h1>{selectedAdapter?.metadata.name ?? 'Choose a model'}</h1>
            <p>Inspect, run and verify the actual execution path.</p></div>
            <button className="neo-button px-4 py-2" onClick={()=>navigate('library')}>← Model library</button>
          </div>
          <TartGuide
            guide={tartGuide}
            onRunPreflight={selectedLoaded && !loading ? () => void preflightModel() : undefined}
          />

          <section className="neo-pod inference-pod mt-3">
            <div className="pod-header px-4 py-3">
              <p className="text-xs font-medium text-on-surface-muted">Model session</p>
              <div className="mt-0.5 flex items-center justify-between gap-2">
                <h2 className="text-[15px] font-semibold text-on-surface">
                  {selectedAdapter ? selectedAdapter.metadata.name : 'No model selected'}
                </h2>
                {selectedLoaded && (
                  <span className="rounded-full bg-tertiary-container px-2 py-0.5 text-[11px] font-semibold text-on-tertiary-container">
                    loaded
                  </span>
                )}
                {selectedLoaded && <button className="neo-button px-3 py-2 text-xs" disabled={loading || storageBusy} onClick={()=>void handleUnload()}>Unload model</button>}
              </div>
            </div>

            <div className="workbench-sections space-y-4 p-4 sm:p-5">
              {selectedAdapter ? (
                <>
                  <section>
                    <p className="text-[13px] leading-relaxed text-on-surface-variant">
                      {selectedAdapter.metadata.description}
                    </p>
                    <div className="mt-2 flex flex-wrap gap-1">
                      {selectedAdapter.metadata.tags.map((tag) => (
                        <span key={tag} className="tag-chip px-2 py-1 text-[11px] text-on-surface-variant">
                          {tag}
                        </span>
                      ))}
                      {selectedAdapter.verification?.status && (
                        <span className="tag-chip tag-chip--verified px-2 py-1 text-[11px] text-on-tertiary-container">
                          {selectedAdapter.verification.status.replace(/-/g, ' ')}
                        </span>
                      )}
                    </div>

                    {selectedAdapter.verification && (
                      <details className="neo-well mt-2 px-3 py-2.5 text-xs text-on-surface-variant">
                        <summary className="cursor-pointer select-none font-medium text-on-surface">Recorded model evidence</summary>
                        <div className="mt-2 space-y-2">
                          <p>Status: {selectedAdapter.verification.status.replace(/-/g, ' ')}</p>
                          {selectedAdapter.verification.backends && selectedAdapter.verification.backends.length > 0 && (
                            <p>Recorded backends: {selectedAdapter.verification.backends.map((backend) => backend.toUpperCase()).join(', ')}</p>
                          )}
                          {selectedAdapter.verification.verifiedAt && <p>Verified: {selectedAdapter.verification.verifiedAt}</p>}
                          {selectedAdapter.verification.note && <p>{selectedAdapter.verification.note}</p>}
                          {selectedAdapter.verification.evidence && (
                            <p className="break-all">
                              Evidence: {/^https?:\/\//i.test(selectedAdapter.verification.evidence) ? (
                                <a className="text-primary underline" href={selectedAdapter.verification.evidence} target="_blank" rel="noreferrer">
                                  {selectedAdapter.verification.evidence}
                                </a>
                              ) : selectedAdapter.verification.evidence}
                            </p>
                          )}
                        </div>
                      </details>
                    )}

                    <details className="neo-well mt-2 px-3 py-2.5 text-xs text-on-surface-variant">
                      <summary className="cursor-pointer select-none font-medium text-on-surface">Model details</summary>
                      <div className="mt-2 space-y-2">
                        <div>
                          <p className="uppercase tracking-wide text-on-surface-muted">Model id</p>
                          <p className="mt-0.5 break-all font-mono">{selectedAdapter.modelId}</p>
                        </div>
                        <div>
                          <p className="uppercase tracking-wide text-on-surface-muted">Asset</p>
                          <p className="mt-0.5 break-all font-mono">{selectedAdapter.metadata.modelPath}</p>
                        </div>
                      </div>
                    </details>
                  </section>

                  {!selectedAdapter.isPipeline && !selectedAdapter.disabled && <section className="border-t border-outline-variant/60 pt-3">
                    <div className="flex items-center justify-between gap-2">
                      <div>
                        <p className="text-xs font-semibold text-on-surface-muted">Test backend</p>
                        <p className="mt-0.5 text-[11px] text-on-surface-variant">Selection stays yours; verified graph pins stay visible.</p>
                      </div>
                    </div>
                    <select
                      aria-label="Test backend" disabled={loading || storageBusy}
                      value={accelerator}
                      onChange={e => handleAcceleratorChange(e.target.value as Accelerator)}
                      className="neo-select mt-2 w-full px-3 py-2.5 text-sm text-on-surface"
                    >
                      {ACCEL_OPTIONS.map(o => (
                        <option key={o.value} value={o.value}>{o.label}</option>
                      ))}
                    </select>

                    {activeBackendOverrides.length > 0 && (
                      <div className="neo-alert mt-2 p-2.5 text-xs text-on-tertiary-container">
                        <p className="font-semibold">Correctness override</p>
                        <p className="mt-1 leading-snug">
                          {activeBackendOverrides
                            .map(({ graph, backend }) => graph + ' → ' + backend.toUpperCase())
                            .join(', ')}
                        </p>
                      </div>
                    )}
                  </section>}

                  {activeName && !selectedLoaded && <div className="neo-well p-3 text-sm flex items-center justify-between gap-3">
                    <span>{activeName} is still loaded.</span>
                    <button className="neo-button px-3 py-2" onClick={()=>{const active=adapters.find(a=>a.modelId===loadedModelId);if(active)handleSelect(active)}}>Open loaded model</button>
                  </div>}
                  {error && (
                    <div className="rounded-lg bg-error-container p-2.5 text-xs leading-relaxed text-on-error-container">
                      {error}
                    </div>
                  )}

                  {selectedLoaded ? (
                    <>
                      <section className="border-t border-outline-variant/60 pt-3">
                        <div className="mb-2 flex items-center justify-between gap-2">
                          <div>
                            <p className="text-xs font-semibold text-on-surface-muted">Inference workspace</p>
                            <p className="mt-0.5 text-[11px] text-on-surface-variant">
                              Real inputs and outputs live here in the inference panel.
                            </p>
                          </div>
                          <span className="rounded-full bg-surface-container-high px-2 py-0.5 text-[10px] font-medium text-on-surface-variant">
                            {mixedBackendConstraints.length > 0 ? 'mixed' : (resolvedAccelerator ?? accelerator).toUpperCase()}
                          </span>
                        </div>

                        <div className="inference-io">
                        <div className="neo-well space-y-3 p-3">
                          {selectedAdapter.inputSpecs.some(isVisionSpec) && (
                            <ImageInput specs={selectedAdapter.inputSpecs} onChange={mergeInput} />
                          )}
                          {selectedAdapter.inputSpecs.some(isAudioSpec) && (
                            <AudioInput specs={selectedAdapter.inputSpecs} onChange={mergeInput} />
                          )}
                          {selectedAdapter.inputSpecs.some(spec => !isVisionSpec(spec) && !isAudioSpec(spec)) && (
                            <InputEditor
                              specs={selectedAdapter.inputSpecs.filter(spec => !isVisionSpec(spec) && !isAudioSpec(spec))}
                              onChange={mergeInput}
                            />
                          )}

                          <button
                            onClick={() => void runInference(inputValues)}
                            disabled={loading}
                            className="expressive-primary-button inline-flex w-full items-center justify-center px-4 py-3 text-sm font-semibold text-on-primary disabled:opacity-50"
                            style={{ transitionTimingFunction: 'var(--ease-spring)' }}
                          >
                            {operation === 'inference'
                              ? 'Running inference…'
                              : mixedBackendConstraints.length > 0
                                ? 'Run Inference · mixed backends'
                                : 'Run Inference · ' + (resolvedAccelerator ?? accelerator).toUpperCase()}
                          </button>
                        </div>

                        <div className="neo-well min-w-0 p-3">
                          <OutputViewer outputs={outputs} outputTensors={outputTensors} outputSpecs={outputSpecs} />
                        </div>
                        </div>
                      </section>

                    <section className="border-t border-outline-variant/60 pt-3">
                      <div className="flex items-center justify-between gap-2">
                        <div>
                          <p className="text-xs font-semibold text-on-surface-muted">Runtime test</p>
                          <p className="mt-0.5 text-[11px] text-on-surface-variant">
                            Main graph first; complete graph paths appear after real inference.
                          </p>
                        </div>
                        <button
                          type="button"
                          onClick={() => void preflightModel()}
                          disabled={loading}
                          className="expressive-secondary-button px-3 py-2 text-xs font-semibold text-on-surface disabled:opacity-50"
                        >
                          {operation === 'preflight' ? 'Checking…' : 'Preflight'}
                        </button>
                      </div>

                      <div className="neo-well mt-2 p-3">
                        <p className="text-[11px] text-on-surface-muted">Main graph</p>
                        <p className="mt-1 text-[13px] font-semibold text-on-surface">
                          {(modelInfo?.requestedBackend ?? accelerator).toUpperCase()} → {(resolvedAccelerator ?? 'unknown').toUpperCase()}
                        </p>
                        <div className="mt-2 grid grid-cols-2 gap-2 text-xs">
                          <div>
                            <p className="text-on-surface-muted">Compile</p>
                            <p className="font-medium text-on-surface">{metric(modelInfo?.compileDurationMs)}</p>
                          </div>
                          <div>
                            <p className="text-on-surface-muted">{runtimePathProof ? 'Session fallbacks' : 'Main fallbacks'}</p>
                            <p className="font-medium text-on-surface">{runtimeFallbackCount}</p>
                          </div>
                          <div>
                            <p className="text-on-surface-muted">Preflight</p>
                            <p className="font-medium text-on-surface">{metric(preflight?.inferenceDurationMs)}</p>
                          </div>
                          <div>
                            <p className="text-on-surface-muted">Outputs</p>
                            <p className="font-medium text-on-surface">{preflight?.outputCount ?? '—'}</p>
                          </div>
                        </div>
                      </div>

                      {runtimePathProof && (
                        <div className="neo-proof mt-2 p-3">
                          <div className="flex items-center justify-between gap-2">
                            <div>
                              <p className="text-xs font-semibold text-on-surface">Session proof</p>
                              <p className="mt-0.5 text-[11px] text-on-surface-variant">
                                selected {runtimePathProof.selectedBackend.toUpperCase()} · {runtimePathProof.graphBackends.length} graph {runtimePathProof.graphBackends.length === 1 ? 'path' : 'paths'}
                              </p>
                            </div>
                            <span className="rounded-md bg-primary/10 px-1.5 py-0.5 text-[10px] font-medium text-primary">
                              {runtimePathProof.inferenceEvents.length} events
                            </span>
                          </div>
                          <button
                            type="button"
                            onClick={() => downloadRuntimePathReceipt(runtimePathProof)}
                            className="expressive-secondary-button mt-2 px-2.5 py-1.5 text-[11px] font-semibold text-on-surface"
                          >
                            Download session proof JSON
                          </button>
                          <div className="mt-2 space-y-1.5 font-mono text-[11px] text-on-surface-variant">
                            {runtimePathProof.graphBackends.map((graph) => (
                              <div key={graph.graph} className="rounded-md bg-surface/45 px-2 py-1.5">
                                <div className="flex items-center justify-between gap-2">
                                  <span className="font-semibold text-on-surface">{graph.graph}</span>
                                  <span>{graph.requestedBackend.toUpperCase()} → {graph.resolvedBackend.toUpperCase()}</span>
                                </div>
                                {graph.fallbackCount > 0 && (
                                  <p className="mt-0.5 text-error">{graph.fallbackCount} runtime fallback{graph.fallbackCount === 1 ? '' : 's'}</p>
                                )}
                              </div>
                            ))}
                          </div>
                          <p className="mt-2 border-t border-outline-variant/50 pt-2 text-[10px] text-on-surface-muted">
                            {runtimePathProof.outputCount} parsed {runtimePathProof.outputCount === 1 ? 'output' : 'outputs'} · {runtimePathProof.fallbackCount} {runtimePathProof.fallbackCount === 1 ? 'fallback' : 'fallbacks'} · durable evidence: {runtimePathProof.durableVerification?.status ?? 'none recorded'}
                          </p>
                        </div>
                      )}

                      {recentTelemetry.length > 0 && (
                        <details className="neo-well mt-2 px-3 py-2.5 text-xs">
                          <summary className="cursor-pointer select-none font-medium text-on-surface">Recent runtime events</summary>
                          <div className="mt-2 space-y-1 font-mono text-[10px] text-on-surface-variant">
                            {recentTelemetry.map((entry, index) => (
                              <div key={[entry.timestamp, entry.event, index].join('-')}>
                                {entry.event} · {entry.requestedBackend} → {entry.resolvedBackend}
                                {' · ' + metric(entry.inferenceDurationMs ?? entry.compileDurationMs)}
                                {entry.fallbackCount > 0 ? ' · ' + entry.fallbackCount + ' fallback' : ''}
                              </div>
                            ))}
                          </div>
                        </details>
                      )}
                    </section>
                    </>
                  ) : selectedAdapter.disabled ? (
                    <div className="rounded-lg border border-dashed border-outline-variant p-3 text-xs leading-relaxed text-on-surface-variant">
                      Unavailable for execution. This model has not met the required runtime qualification.
                    </div>
                  ) : selectedAdapter.isPipeline ? (
                    <div className="space-y-2 rounded-lg border border-dashed border-outline-variant p-3 text-xs leading-relaxed text-on-surface-variant">
                      <p>This entry opens its own workspace. Select Open to inspect its actual capability and verification status.</p>
                      <button type="button"
                        disabled={loading || storageBusy}
                        onClick={() => onSelect?.(selectedAdapter.modelId)}
                        className="expressive-secondary-button px-3 py-2 font-semibold text-on-surface"
                      >Open {selectedAdapter.metadata.name}</button>
                    </div>
                  ) : (
                    <div className="neo-well p-4 text-sm text-on-surface-variant">
                      <p>{loading && downloadingId===selectedAdapter.modelId?'Preparing your model…':'Load this model to unlock inference and runtime evidence.'}</p>
                      <button type="button" disabled={loading || storageBusy} onClick={()=>void handleLoad(selectedAdapter)}
                        className="expressive-primary-button mt-3 px-4 py-2.5 text-on-primary">
                        {storedModelMap.has(selectedAdapter.modelId)?'Load model':'Download & load'}
                      </button>
                      {loading && downloadingId===selectedAdapter.modelId && downloadProgress && <p className="mt-2" role="status">
                        {formatBytes(downloadProgress.loadedBytes)}{downloadProgress.totalBytes?' / '+formatBytes(downloadProgress.totalBytes):''}
                      </p>}
                    </div>
                  )}

                </>
              ) : (
                <div className="neo-empty-state p-5 text-center">
                  <p className="text-sm font-semibold text-on-surface">Pick a model from the library.</p>
                  <p className="mt-1 text-xs leading-relaxed text-on-surface-variant">
                    Its description, backend constraints, preflight tools, and runtime proof will live here.
                  </p>
                </div>
              )}

            </div>
          </section>
        </main>

        <main hidden={view!=='library'} className="library-page">
          <div className="page-heading library-heading">
            <div><p className="page-kicker">Model library</p><h1>What will you run today?</h1>
              <p>Discover a model, open its workspace, and see what works on your device.</p></div>
            <div className="library-stats"><span><strong>{adapters.length}</strong> catalog models</span><span><strong>{favorites.size}</strong> favorites</span></div>
          </div>
          <div className="library-search"><input type="search" aria-label="Search models" placeholder="Search name, task, or model id…" value={search}
            onChange={e=>setSearch(e.target.value)} className="neo-search w-full px-4 py-3"/>
            {search && <button className="neo-button px-3 py-2" onClick={()=>setSearch('')}>Clear</button>}
          </div>
          <ModelList adapters={filtered} onSelect={handleSelect} onLoad={adapter=>void handleLoad(adapter)}
            onUnload={adapter=>void handleUnload(adapter)} onOpenPipeline={modelId=>onSelect?.(modelId)}
            onRemoveStored={id=>{navigate('storage');setPendingRemoval({kind:'stored',id})}}
            disabled={loading || storageBusy} storageBusy={storageBusy} loadingModelId={downloadingId}
            downloadProgress={downloadingId?downloadProgress:null} selectedModelId={selectedAdapter?.modelId??null}
            loadedModelId={loaded?loadedModelId:null} storedModels={storedModelMap} searching={search.trim().length>0}
            favorites={favorites} onToggleFavorite={id=>setFavoriteIds(ids=>toggleFavorite(ids,id))}/>
        </main>

        {view==='community' && <main>
          <div className="page-heading"><div><p className="page-kicker">Discovery</p><h1>Explore community</h1><p>Find local models without downloading weights.</p></div></div>
          <CommunityBrowser adapters={adapters} onInspect={adapter=>{setSearch('');handleSelect(adapter)}}/>
        </main>}

        {view==='storage' && <main>
          <div className="page-heading"><div><p className="page-kicker">Device library</p><h1>Local storage</h1><p>Manage downloaded assets and the model source.</p></div></div>
          <section className="storage-overview neo-pod p-4 sm:p-5">
            <div className="storage-metrics">
              <div><StorageRegular className="h-5 w-5 text-secondary"/><strong>{formatBytes(storedBytes)}</strong><span>Current model source</span></div>
              <div><strong>{storedModels.length}</strong><span>Stored models</span></div>
              <div><strong>{formatBytes(orphanedBytes)}</strong><span>Previous-source or unverified files</span></div>
            </div>
            <p className="my-4 text-xs text-on-surface-variant">This inventory covers the model-library cache. Other pipelines may keep their own files.</p>
            {storedModels.length===0 && <p className="text-sm text-on-surface-muted">No downloads recorded for this model source.</p>}
            {storedModels.map(model=><div className="storage-row" key={model.modelId}>
              <span>{adapters.find(a=>a.modelId===model.modelId)?.metadata.name??model.modelId}<small>{formatBytes(model.bytes)} · {model.assets} assets</small></span>
              <button className="neo-button p-2 text-error" disabled={storageBusy || loading} aria-label={'Remove '+model.modelId} onClick={()=>setPendingRemoval({kind:'stored',id:model.modelId})}><Delete2Regular className="h-4 w-4"/></button>
            </div>)}
            {orphanedModels.length > 0 && <div className="mt-4">
              <h2 className="text-base font-semibold">Previous-source downloads</h2>
              {orphanedModels.map(model=><div className="storage-row" key={model.modelId}>
                <span>{model.modelId}<small>{formatBytes(model.bytes)}{model.unverified?' · Unverified':''}</small></span>
                <button className="neo-button px-3 py-2 text-error" disabled={storageBusy || loading || model.unverified} onClick={()=>setPendingRemoval({kind:'orphan',id:model.modelId})}>Remove</button>
              </div>)}
            </div>}
            {(storedModels.length>0 || orphanedModels.length>0) && <button className="neo-button mt-4 px-3 py-2 text-error" disabled={loading || storageBusy} onClick={()=>setPendingRemoval({kind:'all'})}>Clear downloaded models</button>}
            {pendingRemoval && <div className="neo-alert mt-4 p-4" role="alert">
              <p className="font-semibold">Remove {pendingRemoval.kind==='all'?'all model-library downloads':pendingRemoval.id}?</p>
              <p className="mt-1 text-sm">You will need to download these files again to use them.</p>
              <div className="mt-3 flex flex-wrap gap-2"><button className="neo-button px-4 py-2" onClick={()=>setPendingRemoval(null)}>Cancel</button>
                <button className="neo-button px-4 py-2 text-error" disabled={storageBusy || loading} onClick={()=>{
                  const request=pendingRemoval;setPendingRemoval(null)
                  if(request.kind==='all') void handleClearStored()
                  else if(request.kind==='orphan' && request.id) void handleRemoveOrphaned(request.id)
                  else if(request.id) void handleRemoveStored(request.id)
                }}>Confirm removal</button></div>
            </div>}
              <details className="border-t border-outline-variant/60 pt-3">
                <summary className="cursor-pointer select-none text-xs font-semibold text-on-surface-muted">
                  Runtime settings
                </summary>
                <div className="mt-2">
                  <label className="block text-[11px] font-medium text-on-surface-muted">Model server base URL</label>
                  <input
                    aria-label="Model server base URL" disabled={loading || storageBusy}
                    type="url"
                    placeholder="https://your-model-server.com/"
                    value={modelBaseInput}
                    onChange={e => setModelBaseInput(e.target.value)}

                    onKeyDown={e => { if (e.key === 'Enter' && !loading && !storageBusy) commitModelBase() }}
                    className="neo-input mt-1 w-full px-3 py-2 text-xs text-on-surface focus:outline-none"
                  />
                  <button type="button" className="neo-button mt-2 px-3 py-2" disabled={loading || storageBusy || modelBaseInput===modelBase} onClick={commitModelBase}>Apply server URL</button>
                </div>
              </details>
          </section>
        </main>}
      </div>
    </div>
  )
}
