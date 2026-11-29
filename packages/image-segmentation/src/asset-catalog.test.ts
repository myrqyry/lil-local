import {describe,it,expect} from 'vitest';
import {segmentationAssetCatalog,slimSamWebGpuAssetCatalog} from './asset-catalog';
import {SLIMSAM_MODEL,SLIMSAM_WEBGPU_MODEL} from './models';
describe('segmentation asset catalog',()=>{
 it('exposes FP16 assets separately without changing the default catalog',()=>{
  expect(segmentationAssetCatalog[0].variants.map(v=>v.id)).toEqual(['q8']);
  const group=slimSamWebGpuAssetCatalog[0],variant=group.variants[0];
  expect(group.repo).toBe(SLIMSAM_WEBGPU_MODEL.repo);
  expect(group.revision).toBe(SLIMSAM_WEBGPU_MODEL.revision);
  expect(variant.id).toBe(SLIMSAM_WEBGPU_MODEL.dtype);
  expect(variant.files.filter(f=>f.name.endsWith('.onnx')).reduce((n,f)=>n+f.bytes,0)).toBe(SLIMSAM_WEBGPU_MODEL.weightBytes);
  expect(variant.files.map(f=>f.name)).toEqual(['config.json','preprocessor_config.json','onnx/vision_encoder_fp16.onnx','onnx/prompt_encoder_mask_decoder_fp16.onnx']);
 });
 it('matches SlimSAM’s actual pinned quantized worker',()=>{
  expect(segmentationAssetCatalog).toHaveLength(1);
  const [model]=segmentationAssetCatalog;
  expect(model.repo).toBe(SLIMSAM_MODEL.repo);expect(model.revision).toBe(SLIMSAM_MODEL.revision);
  expect(model.variants[0].id).toBe(SLIMSAM_MODEL.dtype);
  expect(model.variants[0].files.filter(f=>f.name.endsWith('.onnx')).reduce((n,f)=>n+f.bytes,0)).toBe(SLIMSAM_MODEL.quantizedWeightBytes);
 });
});
