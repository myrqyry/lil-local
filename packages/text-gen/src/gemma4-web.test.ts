import {describe, expect, it} from 'vitest'
import {gemma4E2bManifest, gemma4E4bManifest, gemma4E4bGpuManifest, gemma4E2bWebManifest, gemma4E4bWebManifest} from './manifest'
import {getPinnedGemma4WebSource, getPinnedGemma4FullSource, getPinnedGemma4GpuSource} from './gemma4-web'

describe('Official Gemma 4 browser artifacts', () => {
  it('selects the pinned optimized text-only E2B artifact, not the full multimodal model', () => {
    const manifest = gemma4E2bWebManifest
    expect(manifest.assets[0]).toMatchObject({
      bytes: 2_008_432_640,
      sha256: '3a08e8d94e23b814ae5414469c370c503813949acb8ceaa17e4ebf8a35af35b5',
    })
    expect(manifest.backends).toEqual({webgpu: true})
    expect(manifest.verification).toMatchObject({
      assets: 'pass', compile: 'pass', inference: 'pass', output: 'pass', qualification: 'limited',
      upstreamRevision: 'b3ca0d2f076785a8f4b2219ddbd2bdb99954eae1',
      environments: [expect.objectContaining({browser: expect.stringContaining('Chromium'),backend: 'webgpu'})],
    })
    expect(getPinnedGemma4WebSource(manifest)).toBe(
      'hf://litert-community/gemma-4-E2B-it-litert-lm@b3ca0d2f076785a8f4b2219ddbd2bdb99954eae1/gemma-4-E2B-it-web.litertlm'
    )
  })
  it('selects the full E2B multimodal browser-compatible model established by PodQast real inference', () => {
    expect(gemma4E2bManifest.assets[0]).toMatchObject({
      bytes: 2_588_147_712,
      sha256: '181938105e0eefd105961417e8da75903eacda102c4fce9ce90f50b97139a63c',
    })
    expect(gemma4E2bManifest.capabilities).toEqual(expect.arrayContaining([
      'text-generation', 'image-text-to-text', 'speech-to-text',
    ]))
    expect(gemma4E2bManifest.verification).toMatchObject({
      inference: 'pass', output: 'pass', qualification: 'limited',
      upstreamRevision: 'b3ca0d2f076785a8f4b2219ddbd2bdb99954eae1',
      environments: [expect.objectContaining({backend: 'webgpu', browser: expect.stringContaining('Chromium')})],
    })
    expect(getPinnedGemma4FullSource(gemma4E2bManifest)).toBe(
      'hf://litert-community/gemma-4-E2B-it-litert-lm@b3ca0d2f076785a8f4b2219ddbd2bdb99954eae1/gemma-4-E2B-it.litertlm'
    )
    expect(() => getPinnedGemma4FullSource(gemma4E2bWebManifest)).toThrow(/full|multimodal|model/)
  })

  it('pins the WebGPU E4B artifact independently of its general native model', () => {
    expect(gemma4E4bWebManifest.assets[0]).toMatchObject({
      bytes: 2_969_059_328,
      sha256: '3904d826d5dddd25ea173e85204caec09e68ba038116e9b992b69cbdc94f57a0',
    })
    expect(gemma4E4bWebManifest.verification).toMatchObject({
      assets: 'pass', compile: 'pass', inference: 'pass', output: 'pass', qualification: 'limited',
      upstreamRevision: '2eee7ac325f20eb8c9ac1d0e972f7c84663062da',
    })
    expect(getPinnedGemma4WebSource(gemma4E4bWebManifest)).toBe(
      'hf://litert-community/gemma-4-E4B-it-litert-lm@2eee7ac325f20eb8c9ac1d0e972f7c84663062da/gemma-4-E4B-it-web.litertlm'
    )
  })
  it('rejects unpinned, non-web or malformed model assets', () => {
    for(const path of [
      'litert-community/gemma-4-E2B-it-litert-lm/resolve/main/gemma-4-E2B-it-web.litertlm',
      'litert-community/gemma-4-E2B-it-litert-lm/resolve/abc/gemma-4-E2B-it-web.litertlm',
      'litert-community/gemma-4-E2B-it-litert-lm/resolve/b3ca0d2f076785a8f4b2219ddbd2bdb99954eae1/gemma-4-E2B-it.litertlm',
    ]) {
      expect(() => getPinnedGemma4WebSource({
        ...gemma4E2bWebManifest, assets: [{...gemma4E2bWebManifest.assets[0], path}],
      })).toThrow(/web|pinned|revision/)
    }
  })
})

it('accepts the independently pinned full E4B artifact through the same native path', () => {
  expect(getPinnedGemma4FullSource(gemma4E4bManifest)).toBe('hf://litert-community/gemma-4-E4B-it-litert-lm@2eee7ac325f20eb8c9ac1d0e972f7c84663062da/gemma-4-E4B-it.litertlm')
  expect(() => getPinnedGemma4FullSource(gemma4E4bWebManifest)).toThrow()
})

it('distinguishes the publisher GPU multimodal E4B from both full and text-only web artifacts', () => {
  expect(gemma4E4bGpuManifest.assets[0]).toMatchObject({
    bytes: 3_310_938_740,
    sha256: 'ea168f5a601b543e02712f9381f26b06ddc7d4cbe2406410387c82d69b995a60',
  })
  expect(gemma4E4bGpuManifest.capabilities).toEqual(
    ['text-generation', 'image-text-to-text', 'speech-to-text'])
  expect(gemma4E4bGpuManifest.backends).toEqual({webgpu: true})
  expect(gemma4E4bGpuManifest.verification).toMatchObject({
    assets: 'pass', compile: 'pass', inference: 'pass', output: 'pass',
    qualification: 'limited', upstreamRevision: 'f254b5ba6e36f7d89cc7892e268e9877bc20f0a0',
  })
  expect(getPinnedGemma4GpuSource(gemma4E4bGpuManifest)).toBe(
    'hf://litert-community/gemma-4-E4B-it-litert-lm@f254b5ba6e36f7d89cc7892e268e9877bc20f0a0/gemma-4-E4B-it-gpu.litertlm')
  expect(() => getPinnedGemma4GpuSource(gemma4E4bWebManifest)).toThrow()
  expect(() => getPinnedGemma4FullSource(gemma4E4bGpuManifest)).toThrow()
  expect(() => getPinnedGemma4WebSource(gemma4E4bGpuManifest)).toThrow()
})
