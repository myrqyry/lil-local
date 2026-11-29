import catalog from './asset-catalog.json';
export const segmentationAssetCatalog = catalog;

/** Separate opt-in catalog; consumers of the default catalog still offer only Q8. */
export const slimSamWebGpuAssetCatalog = [{
  ...catalog[0],
  variants: [{
    id: 'fp16',
    label: 'FP16 · experimental WebGPU',
    files: [
      ...catalog[0].variants[0].files.filter(file => !file.name.endsWith('.onnx')),
      { name: 'onnx/vision_encoder_fp16.onnx', bytes: 12170657,
        sha256: '11aaeb49c75e7b3f4cbf8a32c2c819406520c6b3affb4068ff474b2240c8aa38' },
      { name: 'onnx/prompt_encoder_mask_decoder_fp16.onnx', bytes: 8550118,
        sha256: 'df24d49a6f1a5dc0dbbecd84ca0fff9f14c76e63b81fd35c2b92c1321b007f71' },
    ],
  }],
}];
