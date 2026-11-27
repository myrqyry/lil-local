import {describe,it,expect} from 'vitest';
import {segmentationAssetCatalog} from './asset-catalog';
import {SLIMSAM_MODEL} from './models';
describe('segmentation asset catalog',()=>{
 it('matches SlimSAM’s actual pinned quantized worker',()=>{
  expect(segmentationAssetCatalog).toHaveLength(1);
  const [model]=segmentationAssetCatalog;
  expect(model.repo).toBe(SLIMSAM_MODEL.repo);expect(model.revision).toBe(SLIMSAM_MODEL.revision);
  expect(model.variants[0].id).toBe(SLIMSAM_MODEL.dtype);
  expect(model.variants[0].files.filter(f=>f.name.endsWith('.onnx')).reduce((n,f)=>n+f.bytes,0)).toBe(SLIMSAM_MODEL.quantizedWeightBytes);
 });
});
