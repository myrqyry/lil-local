import { useMemo, useState, type CSSProperties } from 'react'
import {
  ArrowRightUpRegular,
  Camera2Regular,
  Delete2Regular,
  Download2Regular,
  Eye2Regular,
  Grid2Regular,
  Loading3Regular,
  AudioTapeRegular,
  HeadphoneRegular,
  Message1Regular,
  MicRegular,
  Music2Regular,
  PlayRegular,
  PowerRegular,
  RouteRegular,
  SoundLineRegular,
  SpeakerRegular,
  SubtitleRegular,
} from '@mingcute/react/core-regular'
import type { ModelAdapter } from '../adapters/types'
import {catalogDownloadPlan} from '../catalogDownload'
import { modelFamily, modelTasks, catalogTitle, modelFileLinks, TASK_GROUPS, sortCatalog, type ModelFamily, type ModelTask } from '../catalogNavigation'

interface StoredModelSummary {
  bytes: number
  assets: number
}

interface ModelListProps {
  adapters: ModelAdapter[]
  onSelect: (adapter: ModelAdapter,task?:ModelTask) => void
  onLoad: (adapter: ModelAdapter) => void
  onDownload?: (adapter: ModelAdapter)=>void
  catalogStates?: Record<string,{complete:boolean;files:number;bytes:number}>
  catalogJob?: {id:string;loadedBytes:number;totalBytes?:number;files:number;totalFiles:number}|null
  onCancelDownload?: ()=>void
  onUnload: (adapter: ModelAdapter) => void
  onOpenPipeline?: (modelId: string,task?:ModelTask) => void
  onRemoveStored: (modelId: string) => void
  disabled?: boolean
  storageBusy?: boolean
  loadingModelId?: string | null
  downloadProgress?: { loadedBytes: number; totalBytes?: number } | null
  selectedModelId?: string | null
  loadedModelId?: string | null
  storedModels?: ReadonlyMap<string, StoredModelSummary>
  searching?: boolean
  modelBase?:string
  contextInk?: Partial<Record<ModelFamily,CSSProperties>>
  favorites: ReadonlySet<string>
  onToggleFavorite: (id: string) => void
}

type ModelFilter = 'All' | 'Favorites' | 'Downloaded'
const FILTER_ORDER: ModelFilter[] = ['All','Favorites','Downloaded']
const FILTER_LABELS = {All:'All models', Favorites:'Favorites', Downloaded:'Downloaded'} as const
const FAMILY_CLASS: Record<ModelFamily,string> = {
  Language:'model-card--language', 'Speech & audio':'model-card--audio', 'Vision & image':'model-card--vision', Other:'model-card--other',
}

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

function hasAny(tags: Set<string>, values: readonly string[]): boolean {
  return values.some((value) => tags.has(value))
}

function producesImage(adapter: ModelAdapter): boolean {
  const tags = new Set(adapter.metadata.tags.map((tag) => tag.toLowerCase()))
  const searchable = `${adapter.metadata.name} ${adapter.metadata.description}`.toLowerCase()

  return (
    hasAny(tags, [
      'generative',
      'generation',
      'image-generation',
      'creative',
      'restoration',
      'inpainting',
      'denoising',
      'super-resolution',
      'style-transfer',
      'stylization',
    ]) ||
    /generat|restor|inpaint|denois|super[- ]?resolution|style transfer|styliz|esrgan|gfpgan|nafnet|swinir/.test(searchable)
  )
}

function AudioGlyph({ adapter, className = '' }: { adapter?: ModelAdapter; className?: string }) {
  if (!adapter) return <HeadphoneRegular className={className} />

  const tags = new Set(adapter.metadata.tags.map((tag) => tag.toLowerCase()))
  const searchable = `${adapter.metadata.name} ${adapter.metadata.description}`.toLowerCase()

  if (tags.has('music') || /music transcription|music generation|musiccoca/.test(searchable)) {
    return <Music2Regular className={className} />
  }
  if (tags.has('tts') || /text[- ]?to[- ]?speech|speech synthesis|synthesized audio/.test(searchable)) {
    return <SpeakerRegular className={className} />
  }
  if (tags.has('codec') || /codec|mimi/.test(searchable)) {
    return <AudioTapeRegular className={className} />
  }
  if (tags.has('asr') || /speech recognition|speech[- ]?to[- ]?text|whisper|moonshine|parakeet|granite speech/.test(searchable)) {
    return <SubtitleRegular className={className} />
  }
  if (tags.has('keyword-spotting') || /keyword spotting|voice activity/.test(searchable)) {
    return <MicRegular className={className} />
  }
  if (tags.has('pitch') || tags.has('tuner') || tags.has('tagging') || /pitch|audioset|audio tagging|audio classification/.test(searchable)) {
    return <SoundLineRegular className={className} />
  }
  return <HeadphoneRegular className={className} />
}

function FamilyGlyph({
  adapter,
  family,
  className = '',
}: {
  adapter?: ModelAdapter
  family: ModelFamily
  className?: string
}) {
  if (family === 'Language') return <Message1Regular className={className} />
  if (family === 'Speech & audio') return <AudioGlyph adapter={adapter} className={className} />
  if (family === 'Vision & image') {
    return adapter && producesImage(adapter)
      ? <Camera2Regular className={className} />
      : <Eye2Regular className={className} />
  }
  return <Grid2Regular className={className} />
}

function FilterGlyph({ filter, className = '' }: { filter: ModelFilter; className?: string }) {
  if (filter === 'All') return <Grid2Regular className={className} />
  if (filter === 'Downloaded') return <Download2Regular className={className} />
  return <span aria-hidden className={className}>★</span>
}

export default function ModelList({
  adapters,
  onSelect,
  onLoad, onDownload, catalogStates={}, catalogJob, onCancelDownload,
  onUnload,
  onOpenPipeline,
  onRemoveStored,
  disabled,
  storageBusy,
  loadingModelId,
  downloadProgress,
  selectedModelId,
  loadedModelId,
  storedModels = new Map(),
  contextInk, favorites, onToggleFavorite, modelBase='./',
}: ModelListProps) {
  const [activeFilter, setActiveFilter] = useState<ModelFilter>('All')
  const [task,setTask] = useState<ModelTask | ''>('')
  const tasksById = useMemo(()=>new Map(adapters.map(a=>[a.modelId,modelTasks(a)])),[adapters])
  const availableTasks = useMemo(()=>new Set([...tasksById.values()].flat()),[tasksById])


  const families = useMemo(
    () => new Map(adapters.map((adapter) => [adapter.modelId, modelFamily(adapter)])),
    [adapters],
  )

  const visibleItems = useMemo(() => {
    const source = adapters.filter(a=>
      (activeFilter==='All' || (activeFilter==='Downloaded'?(catalogStates[a.modelId]?.complete??storedModels.has(a.modelId)):favorites.has(a.modelId))) &&
      (!task || tasksById.get(a.modelId)?.includes(task)))
    return sortCatalog(source,loadedModelId,favorites,new Set(storedModels.keys()))
  }, [activeFilter, adapters, task, tasksById, loadedModelId, favorites, storedModels, catalogStates])

  return (
    <div>
      <div className="catalog-task-row"><label htmlFor="catalog-task">Task</label>
        <select id="catalog-task" aria-label="What do you want to do?" value={task} onChange={e=>setTask(e.target.value as ModelTask|'')} className="neo-select">
          <option value="">All tasks</option>
          {TASK_GROUPS.map(group=><optgroup key={group.label} label={group.label}>
            {group.tasks.filter(t=>availableTasks.has(t)||task===t).map(t=><option key={t} value={t}>{t}</option>)}
          </optgroup>)}
        </select>
      </div>
      <div className="catalog-filters" aria-label="Filter models">
        {FILTER_ORDER.map(filter=>(
          <button key={filter} type="button" aria-label={FILTER_LABELS[filter]}
            aria-pressed={activeFilter===filter} onClick={()=>setActiveFilter(filter)}
            className="filter-chip">
            <FilterGlyph filter={filter} className="h-4 w-4"/>
            <span>{FILTER_LABELS[filter]}</span>
          </button>
        ))}
        <span className="catalog-result-count">{visibleItems.length} {visibleItems.length===1?'model':'models'}</span>
      </div>
      {visibleItems.length===0 && <div className="neo-empty-state p-6 text-center text-on-surface-variant">
        <p>{activeFilter==='Favorites'?'No favorites match. Star a model to save it.':activeFilter==='Downloaded'?'No downloaded models match.':'No models match this view.'}</p>
        <button type="button" className="neo-button mt-3 px-3 py-2" onClick={()=>{setActiveFilter('All');setTask('')}}>View all models</button>
      </div>}
      <div className="model-grid">
        {visibleItems.map((adapter) => {
          const family = families.get(adapter.modelId) ?? 'Other'
          const isLoading = loadingModelId === adapter.modelId
          const isSelected = selectedModelId === adapter.modelId
          const isLoaded = loadedModelId === adapter.modelId
          const stored = storedModels.get(adapter.modelId)
          const isUnavailable = !!adapter.disabled
          const plan=catalogDownloadPlan(adapter,modelBase), acquired=catalogStates[adapter.modelId]
          const managed=!!plan&&!!onDownload, complete=acquired?.complete??false
          const acquiring=catalogJob?.id===adapter.modelId

          const verificationStatus = (adapter.verification?.status.replace(/-/g, ' ') ?? 'registered')

          const handleCornerAction = () => {
            if(acquiring){onCancelDownload?.();return}
            if (isUnavailable || isLoading || disabled) return
            if(managed&&!complete&&!isLoaded){onDownload?.(adapter);return}
            if (adapter.isPipeline) {
              onOpenPipeline?.(adapter.modelId,task||undefined)
              return
            }
            if (isLoaded) onUnload(adapter)
            else onLoad(adapter)
          }

          const cornerActionLabel = acquiring ? `Cancel download ${adapter.metadata.name}` : managed&&!complete&&!isLoaded ? `${acquired?.files?'Resume download':'Download'} ${adapter.metadata.name}` : adapter.isPipeline
            ? `Open ${adapter.metadata.name}`
            : isLoading
              ? `Downloading ${adapter.metadata.name}`
              : isLoaded
                ? `Unload ${adapter.metadata.name}`
                : !stored&&!complete
                  ? `Download ${adapter.metadata.name}`
                  : `Load ${adapter.metadata.name}`

          const status = isUnavailable
            ? null
            : isLoaded
              ? 'Loaded'
              : managed&&acquired?.files ? `${acquired.files}/${plan?.assets.length} files · ${complete?'downloaded':'partial'}`
              : stored ? `${formatBytes(stored.bytes)} local` : null

          const files=modelFileLinks(adapter,modelBase,typeof window==='undefined'?'http://localhost/':window.location.href)
          return (
            <article key={adapter.modelId} data-eui-context="" style={contextInk?.[family]} className={`model-card compact-model ${FAMILY_CLASS[family]} ${isSelected?'model-card--selected':''}`}>
              <div className="compact-model__main eui-context-row">
                <span className="compact-model__icon" aria-hidden="true"><FamilyGlyph adapter={adapter} family={family} className="h-4 w-4"/></span>
                <button type="button" className="compact-model__name" title={adapter.metadata.name} onClick={()=>onSelect(adapter,task||undefined)} aria-pressed={isSelected} disabled={disabled}
                  aria-label={`${adapter.metadata.name}. ${isUnavailable?'Unavailable for execution; ':''}Select to inspect details.`}>
                  <span>{catalogTitle(adapter)}</span>
                  <span className="compact-model__tags">{(tasksById.get(adapter.modelId)??[]).join(' · ')}</span>
                </button>
                <div className="eui-context-actions"><button type="button" className="compact-favorite" aria-pressed={favorites.has(adapter.modelId)}
                  aria-label={`${favorites.has(adapter.modelId)?'Unfavorite':'Favorite'} ${adapter.metadata.name}`}
                  onClick={()=>onToggleFavorite(adapter.modelId)}>{favorites.has(adapter.modelId)?'★':'☆'}</button></div>
                <button type="button" className="neo-button compact-control compact-action" onClick={handleCornerAction}
                  aria-label={cornerActionLabel} disabled={!acquiring&&(isUnavailable||isLoading||!!disabled)}>
                  {acquiring?'Cancel':isLoading?'Loading':isUnavailable?'Unavailable':isLoaded?'Unload':managed&&!complete?(acquired?.files?'Resume':'Download'):adapter.isPipeline?'Open':stored||complete?'Load':'Download'}
                </button>
              </div>
              {(files.length>0||status||verificationStatus||stored&&!isLoaded||managed&&!complete)&&<div className="compact-model__meta">
                {managed&&!complete&&<button type="button" className="asset-link catalog-open-action" aria-label={`Open ${adapter.metadata.name}`} disabled={disabled} onClick={()=>onSelect(adapter,task||undefined)}>Open</button>}
                {files.map(file=><a key={file.url} href={file.url} target="_blank" rel="noreferrer" className="asset-link">{file.label}</a>)}
                {status&&<span>{status}</span>}
                {verificationStatus&&!isUnavailable&&<span>{verificationStatus}</span>}
                {stored&&!isLoaded&&!isLoading&&<button className="text-error" disabled={storageBusy||disabled} aria-label={`Remove downloaded files for ${adapter.metadata.name}`} onClick={()=>onRemoveStored(adapter.modelId)}>Remove</button>}
              </div>}
              {isLoading && downloadProgress && (
                <div className="compact-progress">
                  <div className="mb-1 flex items-center justify-between gap-2 text-[10px] text-on-surface-muted">
                    <span>{progressPercent(downloadProgress)}%</span>
                    <span>
                      {formatBytes(downloadProgress.loadedBytes)}
                      {downloadProgress.totalBytes ? ' / ' + formatBytes(downloadProgress.totalBytes) : ''}
                    </span>
                  </div>
                  <div className="h-1 overflow-hidden rounded-full bg-outline-variant">
                    <div
                      className="h-full rounded-full bg-primary transition-all duration-300"
                      style={{ width: `${progressPercent(downloadProgress)}%` }}
                    />
                  </div>
                </div>
              )}
            </article>
          )
        })}
      </div>
    </div>
  )
}
