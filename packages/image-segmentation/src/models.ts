/** Audited, immutable HF revisions. Assets never ship with this package. */
export const FACE_PARSING_MODEL = {
  id: 'Xenova/face-parsing',
  revision: 'f25b9b521a8783d4e78e80e026ef4c2a15f821e0',
  dtype: 'q8',
  device: 'wasm',
} as const

/** Smallest tested ONNX SAM variant: 8,882,165-byte encoder + 4,903,810-byte decoder. */
export const SLIMSAM_MODEL = {
  repo: 'Xenova/slimsam-77-uniform',
  revision: '5850ab45f587c112167512ffef949107115e26a0',
  dtype: 'q8',
  device: 'wasm',
  label: 'SlimSAM-77 · quantized',
  quantizedWeightBytes: 13_785_975,
} as const

/** Explicit experimental GPU preset. Do not replace the portable Q8 default. */
export const SLIMSAM_WEBGPU_MODEL = {
  repo: SLIMSAM_MODEL.repo,
  revision: SLIMSAM_MODEL.revision,
  dtype: 'fp16',
  device: 'webgpu',
  label: 'SlimSAM-77 · experimental WebGPU FP16',
  weightBytes: 20_720_775,
} as const
export type SlimSamBackend = 'wasm-q8' | 'webgpu-fp16'

export const SAM2_MODEL_VARIANTS = {
  tiny: {
    repo: 'onnx-community/sam2.1-hiera-tiny-ONNX',
    revision: '814a066640debee5a91e70aa401fb8e17e030503',
    dtype: 'q8',
    label: 'SAM 2.1 Tiny · lighter',
  },
  small: {
    repo: 'onnx-community/sam2.1-hiera-small-ONNX',
    revision: 'a7df49d8de14b9d2e4504d1687b0d568f905fd8d',
    dtype: 'q8',
    label: 'SAM 2.1 Small · more detail',
  },
} as const
export type Sam2Variant = keyof typeof SAM2_MODEL_VARIANTS
export function getSam2ModelVariant(input: string) {
  if (!Object.prototype.hasOwnProperty.call(SAM2_MODEL_VARIANTS, input)) {
    throw new Error('Unsupported SAM model variant')
  }
  return SAM2_MODEL_VARIANTS[input as Sam2Variant]
}
