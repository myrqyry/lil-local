import {describe,it,expect} from 'vitest';
import {depthAssetCatalog} from './asset-catalog';
import {DEPTH_ANYTHING_V2} from './depthAnythingV2';
describe('depth asset catalog',()=>{
 it('matches the existing V2 inference revision and enumerates valid pinned files',()=>{
  expect(depthAssetCatalog).toHaveLength(7);
  const v2=depthAssetCatalog.find(g=>g.repo==='onnx-community/depth-anything-v2-small')!;
  expect(v2.revision).toBe(DEPTH_ANYTHING_V2.revision);
  expect(v2.variants.map(v=>v.id)).toEqual(['q8','q4','fp32']);
  for(const g of depthAssetCatalog){expect(g.revision).toMatch(/^[a-f0-9]{40}$/);for(const v of g.variants)for(const f of v.files){expect(f.sha256).toMatch(/^[a-f0-9]{64}$/);expect(f.bytes).toBeGreaterThan(0);}}
 });
});
