import { describe, expect, it, vi } from 'vitest'
import { renderToStaticMarkup } from 'react-dom/server'
import type { ModelAdapter } from '../adapters/types'
import ModelList from './ModelList'

function adapter(overrides: Partial<ModelAdapter> = {}): ModelAdapter {
  return {
    modelId: 'test-model',
    metadata: {
      name: 'Test Model',
      description: 'A model with no durable verification record.',
      modelPath: 'https://example.com/model.tflite',
      tags: ['text'],
    },
    inputSpecs: [],
    outputSpecs: [],
    prepareInputs: () => ({}),
    parseOutputs: async () => ({}),
    ...overrides,
  }
}

function render(adapters: ModelAdapter[]): string {
  return renderToStaticMarkup(
    <ModelList
      adapters={adapters}
      onSelect={vi.fn()}
      onLoad={vi.fn()}
      onUnload={vi.fn()}
      favorites={new Set()}
      onToggleFavorite={vi.fn()}
      onRemoveStored={vi.fn()}
    />,
  )
}

describe('ModelList verification status', () => {
  it('shows registered for adapters without a verification record', () => {
    const html = render([adapter()])
    expect(html).toContain('registered')
  })

  it('shows the recorded status instead of registered when present', () => {
    const html = render([adapter({ verification: { status: 'output-verified' } })])
    expect(html).toContain('output verified')
    expect(html).not.toContain('registered')
  })
})
