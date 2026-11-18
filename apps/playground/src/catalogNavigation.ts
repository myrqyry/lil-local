import type { ModelAdapter } from './adapters/types'
export const MODEL_FAMILIES = ['Language', 'Speech & audio', 'Vision & image', 'Other'] as const
export type ModelFamily = typeof MODEL_FAMILIES[number]
export const FAVORITES_KEY = 'lil-local-favorites-v1'

export function modelFamily(adapter: ModelAdapter): ModelFamily {
  const tags = new Set(adapter.metadata.tags.map(tag=>tag.toLowerCase()))
  const has = (values: string[]) => values.some(value=>tags.has(value))
  // Explicit intent wins over multimodal inputs. Pipeline is an implementation, not a task.
  if(has(['llm','retrieval','reranker','decisions','language','text','encoder'])) return 'Language'
  if(has(['tts','asr','speech','audio','music','codec','voice'])) return 'Speech & audio'
  if(has(['vision','image','ocr','segmentation','detection','depth','pose','restoration'])) return 'Vision & image'
  const name = adapter.metadata.name.toLowerCase()
  if(/wav2vec|whisper|speech|audio|music|voice|tts|asr/.test(name)) return 'Speech & audio'
  if(/image|vision|ocr|segment|detect|depth|pose|clipseg|sam|yolo/.test(name)) return 'Vision & image'
  if(/text|language|embed|encoder|rerank|colbert|llm/.test(name)) return 'Language'
  return 'Other'
}
export function readFavorites(raw: string | null): string[] {
  try {
    const parsed: unknown = JSON.parse(raw ?? '[]')
    return Array.isArray(parsed) ? [...new Set(parsed.filter((id): id is string => typeof id==='string' && !!id))] : []
  } catch { return [] }
}
export function toggleFavorite(ids: readonly string[], id: string): string[] {
  return ids.includes(id) ? ids.filter(value=>value!==id) : [...ids,id]
}
export function sortCatalog(adapters: readonly ModelAdapter[], loadedId: string|null|undefined, favorites: ReadonlySet<string>, downloaded: ReadonlySet<string>): ModelAdapter[] {
  const weight = (adapter: ModelAdapter) => adapter.disabled ? 5 : adapter.modelId===loadedId ? 0 : favorites.has(adapter.modelId) ? 1 : downloaded.has(adapter.modelId) ? 2 : adapter.isPipeline ? 3 : 4
  return [...adapters].sort((a,b)=>weight(a)-weight(b))
}
