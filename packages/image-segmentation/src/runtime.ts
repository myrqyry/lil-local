/**
 * Opt-in browser inference. No model is loaded on import; weights are fetched
 * by Transformers.js only when an application calls one of these methods.
 * Host applications own cancellation via worker termination, UI and cutouts.
 */
import { FACE_PARSING_MODEL, SLIMSAM_MODEL, SLIMSAM_WEBGPU_MODEL, getSam2ModelVariant, type Sam2Variant, type SlimSamBackend } from './models'
import {
  normalizeFaceMaskLabel, validatePointInImage, validateRegion,
  validateSegmentationSource, validateSourceDimensions,
  type ProgressCallback, type Point, type SegmentationRegion,
} from './contracts'
import { decodeSamMaskCandidates } from './masks'
import { prepareSamPointPrompts, type SamPointPrompt } from './prompts'
import { boundInferenceImage } from './imageSizing'

async function readBoundedImage(file: Blob) {
  validateSegmentationSource(file)
  const { RawImage } = await import('@huggingface/transformers')
  const image = await RawImage.fromBlob(file)
  const originalWidth = image.width
  const originalHeight = image.height
  validateSourceDimensions(originalWidth, originalHeight)
  return { image: await boundInferenceImage(image), originalWidth, originalHeight }
}

export async function suggestFaceRegions(
  file: Blob,
  onProgress?: ProgressCallback,
): Promise<SegmentationRegion[]> {
  validateSegmentationSource(file)
  onProgress?.('Loading face-region parser on CPU (first use downloads weights)…')
  const { env, pipeline } = await import('@huggingface/transformers')
  env.allowLocalModels = false
  env.useBrowserCache = true
  const { image } = await readBoundedImage(file)
  const parser = await pipeline('image-segmentation', FACE_PARSING_MODEL.id, {
    revision: FACE_PARSING_MODEL.revision,
    device: FACE_PARSING_MODEL.device,
    dtype: FACE_PARSING_MODEL.dtype,
  })
  onProgress?.('Finding semantic face-region masks locally…')
  // Explicit subtask:'semantic' produced an unbound postprocessor error in
  // Transformers.js 4.2; relying on model-aware inference works in Chromium.
  const raw = await parser(image)
  const regions: SegmentationRegion[] = []
  for (const item of raw) {
    const label = normalizeFaceMaskLabel(item.label)
    const mask = item.mask
    if (!label || mask.channels !== 1) continue
    const region = {
      label, width: mask.width, height: mask.height,
      data: new Uint8Array(mask.data),
    }
    try { validateRegion(region) } catch { continue }
    if (region.data.some(value => value > 0)) regions.push(region)
  }
  if (!regions.length) throw new Error('No usable face regions found; use manual cutting')
  return regions
}

export async function selectSamPoint(
  file: Blob,
  point: Point,
  variant: Sam2Variant,
  onProgress?: ProgressCallback,
): Promise<SegmentationRegion[]> {
  return selectSamPoints(file, [{ ...point, label: 1 }], variant, onProgress)
}

/** Explicitly run signed include/exclude point selection in a browser worker. */
export async function selectSamPoints(
  file: Blob,
  prompts: readonly SamPointPrompt[],
  variant: Sam2Variant,
  onProgress?: ProgressCallback,
): Promise<SegmentationRegion[]> {
  validateSegmentationSource(file)
  // Validate the prompt contract before the first model download or decode.
  if (!Array.isArray(prompts) || !prompts.length || prompts.length > 16 ||
      prompts.some(prompt => !prompt || ![0, 1].includes(prompt.label)) ||
      !prompts.some(prompt => prompt.label === 1)) {
    throw new Error('SAM needs one to 16 valid include/exclude points and at least one include point')
  }
  const checkpoint = getSam2ModelVariant(variant)
  onProgress?.('Loading ' + checkpoint.label + ' on CPU (first use downloads weights)…')
  const { env, AutoProcessor, Sam2Model } = await import('@huggingface/transformers')
  env.allowLocalModels = false
  env.useBrowserCache = true
  const { image, originalWidth, originalHeight } = await readBoundedImage(file)
  const signedPoints = prepareSamPointPrompts(
    prompts, originalWidth, originalHeight, image.width, image.height,
  )
  const model = await Sam2Model.from_pretrained(checkpoint.repo, {
    device: 'wasm', dtype: checkpoint.dtype, revision: checkpoint.revision,
  })
  const processor = await AutoProcessor.from_pretrained(checkpoint.repo, {
    revision: checkpoint.revision,
  })
  // Runtime returns SAM2Processor; static AutoProcessor type is generic.
  if (!('post_process_masks' in processor) ||
      typeof processor.post_process_masks !== 'function') {
    throw new Error('Pinned SAM checkpoint returned an incompatible processor')
  }
  onProgress?.('Selecting object masks around the clicked point…')
  const inputs = await processor(image, signedPoints)
  const output = await model(inputs)
  const masks = await processor.post_process_masks(
    output.pred_masks, inputs.original_sizes, inputs.reshaped_input_sizes,
  )
  if (!Array.isArray(masks) || masks.length !== 1) {
    throw new Error('SAM did not return a single-image mask result')
  }
  return decodeSamMaskCandidates(
    new Uint8Array(masks[0].data),
    masks[0].dims,
    Float32Array.from(output.iou_scores.data, Number),
  )
}

/** A single-owner session. Keep at most one image's embeddings; the caller
 * must serialize selections, dispose when idle, and terminate its worker to cancel. */
export function createSlimSamSession(options: { backend?: SlimSamBackend } = {}) {
  const backend = options.backend ?? 'wasm-q8'
  if (backend !== 'wasm-q8' && backend !== 'webgpu-fp16') throw new Error('Unsupported SlimSAM backend')
  const preset = backend === 'webgpu-fp16' ? SLIMSAM_WEBGPU_MODEL : SLIMSAM_MODEL
  type Model = import('@huggingface/transformers').SamModel
  type Processor = import('@huggingface/transformers').SamProcessor
  type Tensor = import('@huggingface/transformers').Tensor
  type Embeddings = Awaited<ReturnType<Model['get_image_embeddings']>>
  let model: Model | undefined
  let processor: Processor | undefined
  let cached: {
    file: Blob; originalWidth: number; originalHeight: number
    width: number; height: number
    originalSizes: [number, number][]; reshapedSizes: [number, number][]
    embeddings: Embeddings
  } | undefined
  let busy = false
  let disposed = false
  function releaseImage() {
    const old = cached
    cached = undefined
    if (old) {
      old.embeddings.image_embeddings.dispose()
      old.embeddings.image_positional_embeddings.dispose()
    }
  }
  async function select(file: Blob, point: Point, onProgress?: ProgressCallback): Promise<SegmentationRegion[]> {
    if (disposed) throw new Error('SlimSAM session is disposed')
    if (busy) throw new Error('SlimSAM session is busy')
    busy = true
    try {
      validateSegmentationSource(file)
      const decoded = cached?.file === file ? undefined : await readBoundedImage(file)
      validatePointInImage(point, decoded?.originalWidth ?? cached!.originalWidth,
        decoded?.originalHeight ?? cached!.originalHeight)
      const { env, AutoProcessor, SamModel, Tensor } = await import('@huggingface/transformers')
      env.allowLocalModels = false
      env.useBrowserCache = true
      if (!model || !processor) {
        if (backend === 'webgpu-fp16') {
          const adapter = await globalThis.navigator?.gpu?.requestAdapter({powerPreference:'high-performance'})
          if (!adapter || adapter.info?.isFallbackAdapter) throw new Error('SlimSAM FP16 requires a hardware WebGPU adapter')
          if (!adapter.features.has('shader-f16')) throw new Error('SlimSAM FP16 requires WebGPU shader-f16 support')
        }
        onProgress?.(backend === 'webgpu-fp16'
          ? 'Loading experimental SlimSAM-77 WebGPU FP16 model…'
          : 'Loading SlimSAM-77 quantized model on CPU…')
        const loaded = await SamModel.from_pretrained(preset.repo, {
          device: preset.device, dtype: preset.dtype, revision: preset.revision,
        }) as Model
        try {
          const candidate = await AutoProcessor.from_pretrained(preset.repo, {revision: preset.revision})
          if (!('post_process_masks' in candidate) || typeof candidate.post_process_masks !== 'function' ||
              !('reshape_input_points' in candidate) || typeof candidate.reshape_input_points !== 'function') {
            throw new Error('Pinned SlimSAM checkpoint returned an incompatible processor')
          }
          processor = candidate as Processor
          model = loaded
        } catch (error) {
          await loaded.dispose()
          throw error
        }
      }
      if (decoded) {
        releaseImage()
        onProgress?.('Encoding illustration locally…')
        const inputs = await processor(decoded.image)
        try {
          const embeddings = await model.get_image_embeddings({pixel_values:inputs.pixel_values})
          cached = {file, originalWidth:decoded.originalWidth, originalHeight:decoded.originalHeight,
            width:decoded.image.width, height:decoded.image.height,
            originalSizes:inputs.original_sizes, reshapedSizes:inputs.reshaped_input_sizes, embeddings}
        } finally {
          inputs.pixel_values.dispose()
        }
      }
      const current = cached!
      const {input_points} = prepareSamPointPrompts([{...point,label:1}],
        current.originalWidth,current.originalHeight,current.width,current.height)
      onProgress?.('Selecting point-guided object masks locally…')
      let points: Tensor | undefined, labels: Tensor | undefined
      let output: {pred_masks:Tensor;iou_scores:Tensor} | undefined
      let masks: Tensor[] | undefined
      try {
        points = processor.reshape_input_points(input_points,current.originalSizes,current.reshapedSizes)
        labels = new Tensor('int64',[1n],[1,1,1])
        output = await model({...current.embeddings,input_points:points,input_labels:labels})
        masks = await processor.post_process_masks(output!.pred_masks,current.originalSizes,current.reshapedSizes)
        if (!Array.isArray(masks) || masks.length !== 1) throw new Error('SlimSAM did not return a single-image mask result')
        return decodeSamMaskCandidates(new Uint8Array(masks[0].data as Uint8Array),masks[0].dims,
          Float32Array.from(output!.iou_scores.data as Float32Array,Number))
      } finally {
        points?.dispose()
        labels?.dispose()
        output?.pred_masks.dispose()
        output?.iou_scores.dispose()
        if (Array.isArray(masks)) for (const mask of masks) mask.dispose()
      }
    } finally {
      busy = false
    }
  }
  async function dispose() {
    if (busy) throw new Error('SlimSAM session is busy; terminate the worker to cancel')
    if (disposed) return
    disposed = true
    releaseImage()
    const old = model
    model = undefined
    processor = undefined
    await old?.dispose()
  }
  return {select,dispose}
}

/** Compatibility one-shot path; no model or image retained after the call. */
export async function selectSlimSamPoint(
  file: Blob, point: Point, onProgress?: ProgressCallback,
): Promise<SegmentationRegion[]> {
  const session = createSlimSamSession()
  try { return await session.select(file,point,onProgress) }
  finally { await session.dispose() }
}
