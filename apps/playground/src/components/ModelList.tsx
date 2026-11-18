import { useMemo, useState } from 'react'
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
import { MODEL_FAMILIES, modelFamily, sortCatalog, type ModelFamily } from '../catalogNavigation'

interface StoredModelSummary {
  bytes: number
  assets: number
}

interface ModelListProps {
  adapters: ModelAdapter[]
  onSelect: (adapter: ModelAdapter) => void
  onLoad: (adapter: ModelAdapter) => void
  onUnload: (adapter: ModelAdapter) => void
  onOpenPipeline?: (modelId: string) => void
  onRemoveStored: (modelId: string) => void
  disabled?: boolean
  storageBusy?: boolean
  loadingModelId?: string | null
  downloadProgress?: { loadedBytes: number; totalBytes?: number } | null
  selectedModelId?: string | null
  loadedModelId?: string | null
  storedModels?: ReadonlyMap<string, StoredModelSummary>
  searching?: boolean
  favorites: ReadonlySet<string>
  onToggleFavorite: (id: string) => void
}

const FAMILY_ORDER = MODEL_FAMILIES
type ModelFilter = 'All' | 'Favorites' | 'Downloaded' | 'Pipelines' | ModelFamily
const FILTER_ORDER: ModelFilter[] = ['All','Favorites','Downloaded', ...FAMILY_ORDER, 'Pipelines']
const FILTER_LABELS: Record<ModelFilter,string> = {
  All:'All models', Favorites:'Favorites', Downloaded:'Downloaded', Pipelines:'Pipelines',
  Language:'Language', 'Speech & audio':'Audio', 'Vision & image':'Vision', Other:'Other',
}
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
  if (filter === 'Favorites') return <span aria-hidden className={className}>★</span>
  if (filter === 'Pipelines') return <RouteRegular className={className} />
  return <FamilyGlyph family={filter as ModelFamily} className={className} />
}

export default function ModelList({
  adapters,
  onSelect,
  onLoad,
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
  searching = false,
  favorites, onToggleFavorite,
}: ModelListProps) {
  const [activeFilter, setActiveFilter] = useState<ModelFilter>('All')

  const families = useMemo(
    () => new Map(adapters.map((adapter) => [adapter.modelId, modelFamily(adapter)])),
    [adapters],
  )

  const counts = useMemo(() => {
    const next = new Map<ModelFilter, number>()
    next.set('All', adapters.length)
    next.set('Favorites', adapters.filter(adapter=>favorites.has(adapter.modelId)).length)
    next.set('Pipelines', adapters.filter(adapter=>adapter.isPipeline).length)
    next.set('Downloaded', adapters.filter((adapter) => storedModels.has(adapter.modelId)).length)
    for (const family of FAMILY_ORDER) {
      next.set(family, adapters.filter((adapter) => families.get(adapter.modelId) === family).length)
    }
    return next
  }, [adapters, families, storedModels, favorites])

  const visibleItems = useMemo(() => {
    const source = activeFilter === 'All' ? adapters
      : activeFilter === 'Downloaded' ? adapters.filter(a=>storedModels.has(a.modelId))
      : activeFilter === 'Favorites' ? adapters.filter(a=>favorites.has(a.modelId))
      : activeFilter === 'Pipelines' ? adapters.filter(a=>a.isPipeline)
      : adapters.filter(a=>families.get(a.modelId)===activeFilter)
    return sortCatalog(source,loadedModelId,favorites,new Set(storedModels.keys()))
  }, [activeFilter, adapters, families, loadedModelId, favorites, storedModels])

  return (
    <div>
      <div className="catalog-filters" aria-label="Filter models">
        {FILTER_ORDER.map(filter=>(
          <button key={filter} type="button" aria-label={FILTER_LABELS[filter]}
            aria-pressed={activeFilter===filter} onClick={()=>setActiveFilter(filter)}
            className="filter-chip">
            <FilterGlyph filter={filter} className="h-4 w-4"/>
            <span>{FILTER_LABELS[filter]}</span><small>{counts.get(filter)??0}</small>
          </button>
        ))}
      </div>
      <div className="catalog-count"><span>{visibleItems.length} {visibleItems.length===1?'model':'models'}{searching?' matching search':''}</span><span>Loaded and favorites first</span></div>
      {visibleItems.length===0 && <div className="neo-empty-state p-8 text-center text-on-surface-variant">
        <p>{activeFilter==='Favorites'?'Star models to keep them close.':activeFilter==='Downloaded'?'No catalog downloads match this view.':'No models match this view.'}</p>
        <button type="button" className="neo-button mt-3 px-3 py-2" onClick={()=>setActiveFilter('All')}>View all models</button>
      </div>}
      <div className="model-grid">
        {visibleItems.map((adapter) => {
          const family = families.get(adapter.modelId) ?? 'Other'
          const isLoading = loadingModelId === adapter.modelId
          const isSelected = selectedModelId === adapter.modelId
          const isLoaded = loadedModelId === adapter.modelId
          const stored = storedModels.get(adapter.modelId)
          const isUnavailable = !!adapter.disabled
          const verificationStatus = adapter.verification?.status?.replace(/-/g, ' ')

          const handleCornerAction = () => {
            if (isUnavailable || isLoading || disabled) return
            if (adapter.isPipeline) {
              onOpenPipeline?.(adapter.modelId)
              return
            }
            if (isLoaded) onUnload(adapter)
            else onLoad(adapter)
          }

          const cornerActionLabel = adapter.isPipeline
            ? `Open ${adapter.metadata.name}`
            : isLoading
              ? `Downloading ${adapter.metadata.name}`
              : isLoaded
                ? `Unload ${adapter.metadata.name}`
                : !stored
                  ? `Download ${adapter.metadata.name}`
                  : `Load ${adapter.metadata.name}`

          const status = isUnavailable
            ? 'Unavailable'
            : isLoaded
              ? 'Loaded'
              : stored
                ? `${formatBytes(stored.bytes)} local`
                : isSelected
                  ? 'Selected'
                  : adapter.isPipeline ? 'Open workspace' : 'Not downloaded'

          return (
            <article
              key={adapter.modelId}
              className={`model-card ${FAMILY_CLASS[family]} ${isSelected ? 'model-card--selected' : ''}`}
            >
              <button type="button" className="model-card__favorite" aria-pressed={favorites.has(adapter.modelId)}
                aria-label={`${favorites.has(adapter.modelId)?'Unfavorite':'Favorite'} ${adapter.metadata.name}`}
                onClick={()=>onToggleFavorite(adapter.modelId)} title="Favorite model">{favorites.has(adapter.modelId)?'★':'☆'}</button>

              <span
                className="model-card__notch model-card__notch--type"
                title={FILTER_LABELS[family]}
                aria-label={FILTER_LABELS[family]}
              >
                <FamilyGlyph adapter={adapter} family={family} className="h-3.5 w-3.5" />
              </span>

              <button
                type="button"
                onClick={handleCornerAction}
                disabled={isUnavailable || isLoading || !!disabled}
                aria-label={cornerActionLabel}
                title={cornerActionLabel}
                className="model-card__notch model-card__notch--action"
              >
                {isLoading ? (
                  <Loading3Regular className="h-3.5 w-3.5 animate-spin" />
                ) : adapter.isPipeline ? (
                  <ArrowRightUpRegular className="h-3.5 w-3.5" />
                ) : isLoaded ? (
                  <PowerRegular className="h-3.5 w-3.5" />
                ) : !stored ? (
                  <Download2Regular className="h-3.5 w-3.5" />
                ) : (
                  <PlayRegular className="h-3.5 w-3.5" />
                )}
              </button>

              <button
                type="button"
                onClick={() => onSelect(adapter)}
                aria-label={`${adapter.metadata.name}. ${isUnavailable ? 'Unavailable for execution; ' : ''}${verificationStatus ? 'Verification: ' + verificationStatus + '. ' : ''}Select to inspect details.`}
                title={`${isUnavailable ? 'Unavailable for execution · ' : ''}${verificationStatus ? 'Verification: ' + verificationStatus : 'Inspect model details'}`}
                className={`model-card__body block w-full flex-1 text-left ${isLoading ? 'pb-10' : 'pb-2.5'}`}
              >
                <span className="model-card__eyebrow">{FILTER_LABELS[family]}{adapter.isPipeline ? ' · Workspace' : ''}</span>
                <p className="model-card__title break-words text-[15px] font-semibold leading-[1.2] text-on-surface">
                  {adapter.metadata.name}
                </p>
                <p className="model-card__description mt-1 text-[13px] leading-[1.28] text-on-surface-variant">
                  {adapter.metadata.description}
                </p>
                <div className="mt-2 flex min-h-4 items-center gap-1.5 pr-7 text-[11px]">
                  {status && (
                    <span className={isLoaded ? 'font-medium text-tertiary' : isUnavailable ? 'text-on-surface-muted' : 'text-on-surface-variant'}>
                      {status}
                    </span>
                  )}
                  {verificationStatus && (
                    <span className="truncate text-[10px] text-on-surface-muted">· {verificationStatus}</span>
                  )}
                </div>
              </button>

              {stored && !isLoaded && !isLoading && (
                <button
                  type="button"
                  onClick={() => onRemoveStored(adapter.modelId)}
                  disabled={storageBusy || disabled}
                  aria-label={`Remove downloaded files for ${adapter.metadata.name}`}
                  title="Remove downloaded files"
                  className="absolute bottom-2 right-2 z-10 inline-flex h-6 w-6 items-center justify-center rounded-full text-on-surface-muted transition-transform hover:scale-110 hover:bg-error-container/25 hover:text-error active:scale-90 disabled:opacity-40"
                >
                  <Delete2Regular className="h-3.5 w-3.5" />
                </button>
              )}

              {isLoading && downloadProgress && (
                <div className="absolute inset-x-2.5 bottom-1.5">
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
