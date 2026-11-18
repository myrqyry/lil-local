import {describe, expect, it} from 'vitest'
import {renderToStaticMarkup} from 'react-dom/server'
import {Gemma4Panel} from './Gemma4Panel'

describe('Gemma 4 browser experience', () => {
  it('offers proven full E2B multimodal inference as well as smaller text-only web options', () => {
    const html = renderToStaticMarkup(<Gemma4Panel />)
    expect(html).toContain('value="full"')
    expect(html).toContain('value="full-e4b"')
    expect(html).toContain('value="gpu-e4b"')
    expect(html).toContain('Experimental (load blocked)')
    expect(html).toContain('value="e2b"')
    expect(html).toContain('value="e4b"')
    expect(html).toContain('Gemma prompt')
    expect(html).toContain('New chat')
    expect(html).toContain('Enable thinking')
    expect(html).toContain('Chat stays in memory')
    expect(html).toContain('Gemma chat history')
    expect(html).toContain('Load Gemma locally')
    expect(html).toContain('2.59 GB')
    expect(html).toContain('Full E2B')
    expect(html).toContain('text-only')
    expect(html).toContain('Gemma image input')
    expect(html).toContain('Gemma WAV audio input')
    expect(html).not.toContain('Gemma input mode')
  })
})

it('shows image and audio inputs for the qualified E4B GPU artifact', () => {
  const html = renderToStaticMarkup(<Gemma4Panel initialPreset="gpu-e4b" />)
  expect(html).toContain('3.31 GB')
  expect(html).toContain('verified on NVIDIA Turing WebGPU')
  expect(html).toContain('Gemma image input')
  expect(html).toContain('Gemma WAV audio input')
  expect(html).toContain('gemma-4-E4B-it-gpu.litertlm')
  expect(html).not.toContain('Gemma model"')
})

it('offers native tool proposals for the qualified multimodal Gemma models only', () => {
  for (const initialPreset of ['full','gpu-e4b']) {
    expect(renderToStaticMarkup(<Gemma4Panel initialPreset={initialPreset} />)).toContain('Native tool proposals')
  }
  for (const initialPreset of ['full-e4b','e2b','e4b']) {
    expect(renderToStaticMarkup(<Gemma4Panel initialPreset={initialPreset} />)).not.toContain('Native tool proposals')
  }
})
