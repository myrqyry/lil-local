import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type CSSProperties, type ReactNode } from 'react'
import { Delete2Regular, StorageRegular } from '@mingcute/react/core-regular'
import { useModelRunner } from '../hooks/useModelRunner'
import type { Accelerator } from '../hooks/useModelRunner'
import type { ModelAdapter, TensorSpec } from '../adapters/types'
import { getTartGuideMessage } from '../tartGuide'
import { downloadRuntimePathReceipt, createLiteRtSessionReceipt } from '../runtimePathReceipt'
import { SessionReceiptBar } from './SessionReceiptBar'
import {listOpfsEntries,removeOpfsEntry,type OpfsInventoryEntry} from '@lil-local/browser-cache'
import {listHuggingFaceEntries,removeHuggingFaceEntry,type HuggingFaceInventoryEntry} from '@lil-local/browser-cache/verified'
import {
  clearStoredModels,
  listOrphanedModels,
  listStoredModels,
  removeOrphanedModel,
  removeStoredModel,
  type StoredModelInfo,
} from '../modelStorage'
import ModelList from './ModelList'
import {catalogDownloadPlan} from '../catalogDownload'
import {catalogDownloadStatus,downloadCatalogPlan} from '../modelStorage'
import {readAppearance,saveAppearance,measureWorkspaceInk,DENSITIES,TEXT_SIZES,type Density,type TextSize} from '../workspaceAppearance'
import CommunityBrowser from './CommunityBrowser'
import InputEditor from './InputEditor'
import ImageInput from './ImageInput'
import AudioInput from './AudioInput'
import OutputViewer from './OutputViewer'
import TartGuide from './TartGuide'
import { FAVORITES_KEY, readFavorites, toggleFavorite, nextModelStep, modelTasks, catalogTitle, modelMatchesSearch, modelFamily, type ModelTask } from '../catalogNavigation'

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
  renderPipeline: (adapter:ModelAdapter)=>ReactNode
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

export default function ModelRunner({ adapters, renderPipeline }: ModelRunnerProps) {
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
  const [appearance,setAppearance]=useState(readAppearance)
  const [ink,setInk]=useState<ReturnType<typeof measureWorkspaceInk>|null>(null)
  const shellRef=useRef<HTMLDivElement>(null),headerRef=useRef<HTMLElement>(null)
  useLayoutEffect(()=>{
    const root=shellRef.current,header=headerRef.current
    if(!root||!header)return
    try{setInk(measureWorkspaceInk(root))}catch(error){console.warn('Workspace ink fitting unavailable',error)}
    const sync=()=>root.style.setProperty('--lil-header-height',`${header.getBoundingClientRect().height}px`)
    sync();const observer=new ResizeObserver(sync);observer.observe(header)
    return ()=>observer.disconnect()
  },[])
  useEffect(()=>saveAppearance(appearance.density,appearance.textSize),[appearance])
  const [selectedAdapter, setSelectedAdapter] = useState<ModelAdapter | null>(null)
  const [inputValues, setInputValues] = useState<Record<string, unknown>>({})
  const [search, setSearch] = useState('')
  const [communityOpen,setCommunityOpen]=useState(false)
  const [storageOpen,setStorageOpen]=useState(false)
  const [favoriteIds,setFavoriteIds] = useState<string[]>(()=> {
    try { return readFavorites(localStorage.getItem(FAVORITES_KEY)) } catch { return [] }
  })
  const favorites = useMemo(()=>new Set(favoriteIds),[favoriteIds])
  useEffect(()=>{try { localStorage.setItem(FAVORITES_KEY, JSON.stringify(favoriteIds)) } catch { /* storage unavailable */ }},[favoriteIds])
  const [pendingRemoval,setPendingRemoval] = useState<{kind:'all'|'stored'|'orphan'|'opfs'|'hf',id?:string,label?:string}|null>(null)
  const focusTool = () => { if(window.matchMedia('(max-width: 760px)').matches) requestAnimationFrame(()=>document.getElementById('model-tool')?.scrollIntoView({block:'start'})) }

  const [downloadingId, setDownloadingId] = useState<string | null>(null)
  const [catalogStates,setCatalogStates]=useState<Record<string,{complete:boolean;files:number;bytes:number}>>({})
  const [catalogJob,setCatalogJob]=useState<{id:string;loadedBytes:number;totalBytes?:number;files:number;totalFiles:number}|null>(null)
  const [catalogError,setCatalogError]=useState('')
  const catalogAbort=useRef<AbortController|null>(null)
  useEffect(()=>()=>catalogAbort.current?.abort(),[])

  const [loadedModelId, setLoadedModelId] = useState<string | null>(null)
  const [storedModels, setStoredModels] = useState<StoredModelInfo[]>([])
  const [orphanedModels, setOrphanedModels] = useState<StoredModelInfo[]>([])
  const [storageBusy, setStorageBusy] = useState(false)
  const [opfsEntries,setOpfsEntries]=useState<OpfsInventoryEntry[]>([])
  const [hfEntries,setHfEntries]=useState<HuggingFaceInventoryEntry[]>([])
  const [quota,setQuota]=useState<StorageEstimate|null>(null)
  const [inventoryBusy,setInventoryBusy]=useState(false)
  const [inventoryErrors,setInventoryErrors]=useState<string[]>([])
  const [removalError,setRemovalError]=useState('')
  const inventoryGeneration=useRef(0)

  const refreshInventory=useCallback(async()=>{
    const generation=++inventoryGeneration.current
    setInventoryBusy(true)
    const results=await Promise.allSettled([
      listStoredModels(modelBase,true),listOrphanedModels(modelBase,true),
      listOpfsEntries(),listHuggingFaceEntries(),
      Promise.resolve().then(()=>navigator.storage?.estimate?.()),
    ] as const)
    if(generation!==inventoryGeneration.current)return
    const [current,previous,opfs,hf,estimate]=results
    setStoredModels(current.status==='fulfilled'?current.value:[])
    setOrphanedModels(previous.status==='fulfilled'?previous.value:[])
    setOpfsEntries(opfs.status==='fulfilled'?opfs.value:[])
    setHfEntries(hf.status==='fulfilled'?hf.value:[])
    setQuota(estimate.status==='fulfilled'?estimate.value??null:null)
    const names=['Model library','Previous-source downloads','OPFS','Transformers cache','Browser quota']
    setInventoryErrors(results.flatMap((result,i)=>result.status==='rejected'?[names[i]+': unavailable ('+String(result.reason)+')']:[]))
    setInventoryBusy(false)
  },[modelBase])
  useEffect(()=>{
    if(storageOpen)void refreshInventory()
    else {inventoryGeneration.current++;setInventoryBusy(false)}
    return ()=>{inventoryGeneration.current++}
  },[storageOpen,refreshInventory])
  const switchingRef=useRef(false)
  const [switching,setSwitching]=useState(false)
  const [modelBaseInput, setModelBaseInput] = useState(modelBase)

  // ponytail: merge so image + text + scalar widgets can coexist on one adapter (e.g. CLIPSeg).
  const mergeInput = useCallback((values: Record<string, unknown>) => {
    setInputValues(prev => ({ ...prev, ...values }))
  }, [])

  const catalogGeneration=useRef(0)
  const refreshCatalog=useCallback(async()=>{
    const generation=++catalogGeneration.current
    const entries=await Promise.all(adapters.map(async a=>{
      const plan=catalogDownloadPlan(a,modelBase)
      if(!plan)return null
      try{return [a.modelId,await catalogDownloadStatus(plan)] as const}catch{return null}
    }))
    if(generation!==catalogGeneration.current)return
    setCatalogStates(Object.fromEntries(entries.filter(e=>e!==null)))
    window.dispatchEvent(new Event('lil-catalog-storage-change'))
  },[adapters,modelBase])
  useEffect(()=>{void refreshCatalog()},[refreshCatalog,storedModels])
  const startCatalogDownload=async(adapter:ModelAdapter)=>{
    if(catalogAbort.current||loading||storageBusy||switchingRef.current)return
    const plan=catalogDownloadPlan(adapter,modelBase);if(!plan)return
    const totalBytes=plan.assets.every(a=>a.bytes!==undefined)?plan.assets.reduce((n,a)=>n+a.bytes!,0):undefined
    // An explicit click is the acquisition request; confirm large known downloads.
    if(totalBytes!==undefined&&totalBytes>500_000_000&&!window.confirm(`Download ${(totalBytes/1e9).toFixed(2)} GB of model files to browser storage? Completed files are reused.`))return
    const controller=new AbortController();catalogAbort.current=controller;setCatalogError('');setStorageBusy(true)
    setCatalogJob({id:adapter.modelId,loadedBytes:0,totalBytes,files:0,totalFiles:plan.assets.length})
    try{
      const existing=await catalogDownloadStatus(plan)
      const estimate=await navigator.storage?.estimate?.().catch(()=>undefined)
      if(totalBytes!==undefined&&estimate?.quota!==undefined&&estimate.usage!==undefined&&totalBytes-existing.bytes>estimate.quota-estimate.usage)throw Error('Not enough browser storage quota for the remaining files')
      await downloadCatalogPlan(plan,{signal:controller.signal,progress:p=>setCatalogJob({id:adapter.modelId,...p})})
    }
    catch(error){setCatalogError(controller.signal.aborted?'Download cancelled. Completed files retained.':`Download failed: ${String(error)}`)}
    finally{try{await refreshStoredModels();await refreshCatalog()}finally{catalogAbort.current=null;setCatalogJob(null);setStorageBusy(false)}}
  }
  const refreshStoredModels = useCallback(async () => {
    setStoredModels(await listStoredModels(modelBase))
    setOrphanedModels(await listOrphanedModels(modelBase))
  }, [modelBase])

  useEffect(() => {
    void refreshStoredModels()
  }, [refreshStoredModels])

  const handleSelect = (adapter: ModelAdapter,_task?:ModelTask) => {
    if (loading || storageBusy || switchingRef.current) return
    if (selectedAdapter?.modelId !== adapter.modelId) {
      // One active inference tool. Release generic residency before mounting a pipeline.
      if (adapter.isPipeline && loadedModelId) {
        switchingRef.current=true;setSwitching(true)
        void handleUnload().then(()=>{setSelectedAdapter(adapter);setInputValues({});focusTool()}).finally(()=>{switchingRef.current=false;setSwitching(false)})
        return
      }
      setSelectedAdapter(adapter)
      setInputValues({})
    }
    focusTool()
  }

  const handleLoad = async (adapter: ModelAdapter) => {
    if (adapter.isPipeline || adapter.disabled || loading || storageBusy || switchingRef.current) return
    focusTool()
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

  const handleRemoveOther = async (kind:'opfs'|'hf',id:string) => {
    if(selectedAdapter?.isPipeline || loading || storageBusy)return
    setStorageBusy(true)
    setRemovalError('')
    try {
      const removed=kind==='opfs'?await removeOpfsEntry(id):await removeHuggingFaceEntry(id)
      if(!removed)setRemovalError('The selected entry was no longer present.')
    }catch(error){setRemovalError(String(error))}
    finally{await refreshInventory();setStorageBusy(false)}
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

  const filtered = adapters.filter(a=>modelMatchesSearch(a,search))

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
  const opfsBytes=opfsEntries.reduce((sum,entry)=>sum+entry.bytes,0)
  const hfBytes=hfEntries.reduce((sum,entry)=>sum+(entry.bytes??0),0)
  const hfUnknown=hfEntries.filter(entry=>entry.bytes===null).length
  const libraryUnknown=[...storedModels,...orphanedModels].reduce((sum,model)=>sum+(model.unknownSizeAssets??0),0)
  const inventoryTotal=storedBytes+orphanedBytes+opfsBytes+hfBytes
  const hfGroups=useMemo(()=>{
    const groups=new Map<string,HuggingFaceInventoryEntry[]>()
    for(const entry of hfEntries){
      const key=entry.repo??'Unrecognized cache entries'
      const group=groups.get(key)??[]
      group.push(entry);groups.set(key,group)
    }
    return [...groups]
  },[hfEntries])
  const otherRemovalDisabled=loading||storageBusy||inventoryBusy||!!selectedAdapter?.isPipeline
  const quotaPercent=quota?.quota && quota.usage!==undefined ? Math.min(100,100*quota.usage/quota.quota) : null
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


  const nextStep = nextModelStep({
    selected:!!selectedAdapter, loaded:selectedLoaded, pipeline:!!selectedAdapter?.isPipeline,
    unavailable:!!selectedAdapter?.disabled, busy:loading, stored:!!selectedAdapter && storedModelMap.has(selectedAdapter.modelId),
    inputKinds: selectedAdapter ? [
      ...(selectedAdapter.inputSpecs.some(isVisionSpec)?['image']:[]),
      ...(selectedAdapter.inputSpecs.some(isAudioSpec)?['audio']:[]),
      ...(selectedAdapter.inputSpecs.some(spec=>!isVisionSpec(spec)&&!isAudioSpec(spec))?['fields']:[]),
    ] : [],
  })
  const activeName = loaded && loadedModelId ? adapters.find(a=>a.modelId===loadedModelId)?.metadata.name : undefined
  const sessionLabel = loading ? (operation==='model-load'?'Loading model…':operation==='inference'?'Running inference…':'Checking runtime…') : activeName
  return (
    <div ref={shellRef} className="app-shell integrated-lab" data-eui-workspace="quiet" data-eui-density={appearance.density} data-eui-ink-status={ink?'ready':'fallback'} style={{...ink?.base,'--eui-font-scale':appearance.textSize} as CSSProperties}>
      <header ref={headerRef} className="integrated-header">
        <div className="integrated-brand"><img src="./favicon.svg" alt=""/><strong>Lil Local</strong></div>
        <span className="integrated-session" aria-live="polite">{sessionLabel ?? 'On-device inference'}</span>
        <div className="workspace-appearance" aria-label="Workspace appearance">
          <select aria-label="Workspace density" className="neo-select" value={appearance.density} onChange={e=>setAppearance(a=>({...a,density:e.target.value as Density}))}>
            {DENSITIES.map(value=><option key={value} value={value}>{value.charAt(0).toUpperCase()+value.slice(1)}</option>)}
          </select>
          <select aria-label="Workspace text size" className="neo-select" value={appearance.textSize} onChange={e=>setAppearance(a=>({...a,textSize:e.target.value as TextSize}))}>
            {TEXT_SIZES.map(value=><option key={value} value={value}>{Math.round(Number(value)*100)}% text</option>)}
          </select>
        </div>
        <button type="button" className="neo-button compact-control" aria-expanded={storageOpen} onClick={()=>setStorageOpen(v=>!v)}>Storage · {storageOpen && !inventoryBusy && !inventoryErrors.length ? formatBytes(inventoryTotal)+(hfUnknown+libraryUnknown?'+':'') : 'inspect'}</button>
      </header>
      <div className={`integrated-layout ${selectedAdapter?'has-selection':''}`}>
        {storageOpen && <section className="integrated-storage" aria-label="Local storage"><div className="tool-heading"><h2>Local storage</h2><button className="neo-button compact-control" onClick={()=>{setStorageOpen(false);setPendingRemoval(null)}}>Close</button></div>
          <section className="storage-overview">
            <div className="storage-metrics">
              <div><StorageRegular className="h-5 w-5 text-secondary"/><strong>{formatBytes(storedBytes)}</strong><span>Current model source</span></div>
              <div><strong>{storedModels.length}</strong><span>Stored models</span></div>
              <div><strong>{formatBytes(orphanedBytes)}</strong><span>Previous-source or unverified files</span></div>
            </div>
            <div className="my-3 flex flex-wrap items-center gap-2">
              <strong>{formatBytes(inventoryTotal)}{hfUnknown+libraryUnknown?'+':''} listed</strong>
              <button type="button" className="neo-button compact-control" disabled={inventoryBusy||storageBusy} onClick={()=>void refreshInventory()}>Refresh inventory</button>
              {inventoryBusy&&<span role="status">Inspecting storage…</span>}
            </div>
            {quotaPercent!==null&&<div className="my-3 text-xs text-on-surface-variant">
              <p>Origin storage estimate: {formatBytes(quota!.usage!)} / {formatBytes(quota!.quota!)} ({quotaPercent.toFixed(1)}%)</p>
              <progress aria-label="Browser origin storage usage" className="w-full" max={100} value={quotaPercent}/>
            </div>}
            <p className="my-2 text-xs text-on-surface-variant">Cache sizes use recorded headers; OPFS uses file sizes. {hfUnknown+libraryUnknown} entries have unknown size. Browser quota includes other origin data and overhead. In-memory models and other caches are not included.</p>
            {inventoryErrors.map(message=><p key={message} role="status" className="text-xs text-error">{message}</p>)}
            {removalError&&<p role="alert" className="text-xs text-error">{removalError}</p>}
            <h2 className="mt-3 text-base font-semibold">Model library · {formatBytes(storedBytes+orphanedBytes)}{libraryUnknown?'+':''}</h2>
            {storedModels.length===0 && <p className="text-sm text-on-surface-muted">No downloads recorded for this model source.</p>}
            {storedModels.map(model=><div className="storage-row" key={model.modelId}>
              <span>{adapters.find(a=>a.modelId===model.modelId)?.metadata.name??model.modelId}<small>{formatBytes(model.bytes)}{model.unknownSizeAssets?'+':''} · {model.assets} assets</small></span>
              <button className="neo-button p-2 text-error" disabled={storageBusy || loading} aria-label={'Remove '+model.modelId} onClick={()=>setPendingRemoval({kind:'stored',id:model.modelId})}><Delete2Regular className="h-4 w-4"/></button>
            </div>)}
            {orphanedModels.length > 0 && <div className="mt-4">
              <h2 className="text-base font-semibold">Previous-source downloads</h2>
              {orphanedModels.map(model=><div className="storage-row" key={model.modelId}>
                <span>{model.modelId}<small>{formatBytes(model.bytes)}{model.unknownSizeAssets?'+':''}{model.unverified?' · Unverified':''}</small></span>
                <button className="neo-button px-3 py-2 text-error" disabled={storageBusy || loading || model.unverified} onClick={()=>setPendingRemoval({kind:'orphan',id:model.modelId})}>Remove</button>
              </div>)}
            </div>}
            {(storedModels.length>0 || orphanedModels.length>0) && <button className="neo-button mt-4 px-3 py-2 text-error" disabled={loading || storageBusy} onClick={()=>setPendingRemoval({kind:'all'})}>Clear downloaded models</button>}
            <h2 className="mt-4 text-base font-semibold">OPFS model files · {formatBytes(opfsBytes)}</h2>
            {!opfsEntries.length&&!inventoryBusy&&<p className="text-xs text-on-surface-muted">No listed OPFS files.</p>}
            {opfsEntries.map(entry=><div className="storage-row" key={entry.fileName}>
              <span>{entry.key}<small>{formatBytes(entry.bytes)}</small></span>
              <button type="button" className="neo-button px-3 py-2 text-error" disabled={otherRemovalDisabled} aria-label={'Remove OPFS '+entry.key} onClick={()=>setPendingRemoval({kind:'opfs',id:entry.fileName,label:entry.key})}>Remove</button>
            </div>)}
            <h2 className="mt-4 text-base font-semibold">Transformers cache · {formatBytes(hfBytes)}{hfUnknown?'+':''}</h2>
            {!hfEntries.length&&!inventoryBusy&&<p className="text-xs text-on-surface-muted">No listed Transformers files.</p>}
            {hfGroups.map(([repo,entries])=><details key={repo} className="mt-2">
              <summary className="cursor-pointer text-sm">{repo} · {entries.length} files · {formatBytes(entries.reduce((sum,entry)=>sum+(entry.bytes??0),0))}{entries.some(entry=>entry.bytes===null)?'+':''}</summary>
              {entries.map((entry,index)=><div className="storage-row" key={entry.url+index}>
                <span>{entry.path}<small>{entry.revision??'Unknown origin'} · {entry.bytes===null?'Size unknown':formatBytes(entry.bytes)}</small></span>
                {entry.repo&&<button type="button" className="neo-button px-3 py-2 text-error" disabled={otherRemovalDisabled} aria-label={'Remove Transformers '+entry.repo+'/'+entry.revision+'/'+entry.path} onClick={()=>setPendingRemoval({kind:'hf',id:entry.url,label:entry.repo+'/'+entry.revision+'/'+entry.path})}>Remove</button>}
              </div>)}
            </details>)}
            {selectedAdapter?.isPipeline&&<p className="mt-2 text-xs text-on-surface-muted">Select a generic model first to close the dedicated workspace before removing OPFS or Transformers files.</p>}
            {pendingRemoval && <div className="neo-alert mt-4 p-4" role="alert">
              <p className="font-semibold">Remove {pendingRemoval.kind==='all'?'all model-library downloads':pendingRemoval.label??pendingRemoval.id}?</p>
              <p className="mt-1 text-sm">{pendingRemoval.kind==='opfs'?'You may need to re-import this local file to use it again.':'You will need to download these files again to use them.'}</p>
              <div className="mt-3 flex flex-wrap gap-2"><button className="neo-button px-4 py-2" onClick={()=>setPendingRemoval(null)}>Cancel</button>
                <button className="neo-button px-4 py-2 text-error" disabled={storageBusy || loading || ((pendingRemoval.kind==='opfs'||pendingRemoval.kind==='hf')&&otherRemovalDisabled)} onClick={()=>{
                  const request=pendingRemoval;setPendingRemoval(null)
                  if((request.kind==='opfs'||request.kind==='hf')&&request.id)void handleRemoveOther(request.kind,request.id)
                  else if(request.kind==='all') void handleClearStored()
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
        </section>}
        <aside className="integrated-catalog eui-context-scroll" aria-label="Model library">
          <div className="catalog-toolbar">
            <div className="library-search"><input type="search" aria-label="Search models" placeholder="Search models…" value={search}
              onChange={e=>setSearch(e.target.value)} className="neo-search w-full"/>
              {search && <button className="neo-button compact-control" onClick={()=>setSearch('')}>Clear</button>}
            </div>
          </div>
          <button type="button" className="neo-button compact-control community-toggle" aria-expanded={communityOpen} onClick={()=>setCommunityOpen(v=>!v)}>Search Hugging Face community</button>
          {communityOpen && <CommunityBrowser adapters={adapters} onInspect={handleSelect}/>}
          {catalogJob&&<div className="catalog-download-status" role="status"><span>{adapters.find(a=>a.modelId===catalogJob.id)?.metadata.name} · {catalogJob.files}/{catalogJob.totalFiles} files · {formatBytes(catalogJob.loadedBytes)}{catalogJob.totalBytes?` / ${formatBytes(catalogJob.totalBytes)}`:''}</span><button type="button" className="neo-button compact-control" onClick={()=>catalogAbort.current?.abort()}>Cancel download</button></div>}
          {catalogError&&<p className="text-xs text-error" role="status">{catalogError}</p>}
          <ModelList adapters={filtered} onSelect={handleSelect} onLoad={adapter=>void handleLoad(adapter)}
            onUnload={adapter=>void handleUnload(adapter)} onOpenPipeline={(id,task)=>{const adapter=adapters.find(a=>a.modelId===id);if(adapter)handleSelect(adapter,task)}}
            onDownload={a=>void startCatalogDownload(a)} catalogStates={catalogStates} catalogJob={catalogJob} onCancelDownload={()=>catalogAbort.current?.abort()}
            onRemoveStored={id=>{setStorageOpen(true);setPendingRemoval({kind:'stored',id})}}
            disabled={loading || storageBusy || switching} storageBusy={storageBusy} loadingModelId={downloadingId}
            downloadProgress={downloadingId?downloadProgress:null} selectedModelId={selectedAdapter?.modelId??null}
            loadedModelId={loaded?loadedModelId:null} storedModels={storedModelMap}
            contextInk={ink?.families} favorites={favorites} onToggleFavorite={id=>setFavoriteIds(ids=>toggleFavorite(ids,id))} modelBase={modelBase}/>
        </aside>
        <main id="model-tool" hidden={!selectedAdapter} className="integrated-tool" data-eui-context="" data-model-family={selectedAdapter ? modelFamily(selectedAdapter) : undefined} style={selectedAdapter?ink?.families[modelFamily(selectedAdapter)]:undefined} aria-label="Model tool">
          {selectedAdapter ? <>
            <div className="tool-heading">
              <h1>{catalogTitle(selectedAdapter)}</h1>
              {selectedLoaded && <button className="neo-button compact-control" disabled={loading || storageBusy} onClick={()=>void handleUnload()}>Unload model</button>}
            </div>
            {selectedAdapter.isPipeline && !selectedAdapter.disabled ? <div className="integrated-pipeline">{renderPipeline(selectedAdapter)}</div> : <>
          <p className="inline-guide">{nextStep}</p>
          {(loading || error || selectedLoaded && (runtimeFallbackCount>0 || activeBackendOverrides.length>0)) && <TartGuide guide={tartGuide}/>}
          <div className="workbench-sections space-y-2">
              <>
                  {!selectedAdapter.isPipeline && !selectedAdapter.disabled && <section className="border-t border-outline-variant/60 pt-3">
                    <label htmlFor="generic-backend" className="text-xs text-on-surface-variant">Backend</label>
                    <select
                      id="generic-backend" aria-label="Test backend" disabled={loading || storageBusy}
                      value={accelerator}
                      onChange={e => handleAcceleratorChange(e.target.value as Accelerator)}
                      className="neo-select ml-2 px-2 py-1 text-xs text-on-surface"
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


                  {selectedLoaded ? (
                    <>
                      <section className="border-t border-outline-variant/60 pt-3">
                        <div className="mb-2 flex items-center justify-between gap-2">
                          <div>
                            <p className="text-xs font-semibold text-on-surface-muted">Inference workspace</p>
                            <p className="mt-0.5 text-[11px] text-on-surface-variant">

                            </p>
                          </div>
                          <span className="rounded-full bg-surface-container-high px-2 py-0.5 text-[10px] font-medium text-on-surface-variant">
                            {mixedBackendConstraints.length > 0 ? 'mixed' : (resolvedAccelerator ?? accelerator).toUpperCase()}
                          </span>
                        </div>

                        <div className={outputs?"inference-io":"inference-input"}>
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

                        {outputs && <div className="neo-well min-w-0 p-2">
                          <OutputViewer outputs={outputs} outputTensors={outputTensors} outputSpecs={outputSpecs} />
                        </div>}
                        </div>
                      </section>

                    <section className="border-t border-outline-variant/60 pt-3">
                      <div className="flex items-center justify-between gap-2">
                        <div>
                          <p className="text-xs font-semibold text-on-surface-muted">Runtime test</p>
                          <p className="mt-0.5 text-[11px] text-on-surface-variant">
                            Quick synthetic test of the main graph, not a full input test.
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
                                selected {runtimePathProof.selectedBackend.toUpperCase()} · {runtimePathProof.executionContext==='worker'?'worker thread':'direct runtime'} · {runtimePathProof.graphBackends.length} graph {runtimePathProof.graphBackends.length === 1 ? 'path' : 'paths'}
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
                          <SessionReceiptBar receipt={createLiteRtSessionReceipt(runtimePathProof)} />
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
                  ) : selectedAdapter.disabled ? null : selectedAdapter.isPipeline ? null : (
                    <div className="flex flex-wrap items-center gap-2">

                      <button type="button" disabled={loading || storageBusy} onClick={()=>void handleLoad(selectedAdapter)}
                        className="expressive-primary-button compact-control text-on-primary">
                        {storedModelMap.has(selectedAdapter.modelId)?'Load model':'Download & load'}
                      </button>
                      {loading && downloadingId===selectedAdapter.modelId && downloadProgress && <p className="mt-2" role="status">
                        {formatBytes(downloadProgress.loadedBytes)}{downloadProgress.totalBytes?' / '+formatBytes(downloadProgress.totalBytes):''}
                      </p>}
                    </div>
                  )}

                  <details className="neo-well p-3 text-sm"><summary className="cursor-pointer font-medium">About this model</summary>
                    <p className="text-[13px] leading-relaxed text-on-surface-variant">
                      {selectedAdapter.metadata.description}
                    </p>
                    <div className="mt-2 flex flex-wrap gap-1">
                      {modelTasks(selectedAdapter).map((tag) => (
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
                  </details>

                </>
          </div></>}
          </> : null}
        </main>
      </div>
    </div>
  )
}
