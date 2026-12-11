import { expect, it } from 'vitest'
import { verifiedAsset, jeverationAssetManifest, JEVERATION_MODEL_BYTES } from './assets'
import evidence from '../../../docs/verification/2026-12-10-jeveration-onnx-assets.json'
const template = new TextEncoder().encode('{"head_ids": [248045, 846, 198, 30097, 449, 2099, 25, 220], "tail_ids": [248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271], "max_prompt_tokens": 128, "pad_id": 248044}')
it('matches the pinned evidence inventory', () => {
  expect(jeverationAssetManifest).toEqual(evidence.assets)
  expect(jeverationAssetManifest.reduce((sum,a)=>sum+a.bytes,0)).toBe(JEVERATION_MODEL_BYTES)
})
it('verifies the exact Git blob and refuses altered bytes of the same size', async () => {
  const signal = new AbortController().signal
  await expect(verifiedAsset(async()=>template,'assets/prompt_template.json',signal)).resolves.toEqual(template)
  const changed=template.slice();changed[2]^=1
  await expect(verifiedAsset(async()=>changed,'assets/prompt_template.json',signal)).rejects.toThrow('digest mismatch')
})
it('does not invoke the reader for unknown assets or pre-aborted requests', async () => {
  let reads=0
  const read=async()=>{reads++;return template}
  const controller=new AbortController()
  await expect(verifiedAsset(read,'../bad',controller.signal)).rejects.toThrow('Unknown')
  controller.abort()
  await expect(verifiedAsset(read,'assets/prompt_template.json',controller.signal)).rejects.toMatchObject({name:'AbortError'})
  expect(reads).toBe(0)
})
