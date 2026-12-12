import { afterEach, describe, expect, it, vi } from 'vitest';
import type { RuntimeContext } from '@lil-local/inference-core';
import { da3SmallPortraitSpec } from './manifest';
import { DepthEstimationPipeline } from './pipeline';

function fixture() {
  vi.stubGlobal('OffscreenCanvas', class {
    constructor(public width: number, public height: number) {}
    getContext() {
      return { drawImage() {}, getImageData: () => ({ data: new Uint8ClampedArray(16) }) };
    }
  });
  const spec = {
    ...da3SmallPortraitSpec,
    inputShape: [1, 3, 2, 2] as const,
    outputShape: [1, 1, 2, 2] as const,
  };
  const input = { delete: vi.fn() };
  const output = { delete: vi.fn() };
  const runtime = {
    loadModel: vi.fn(async () => ({
      getInputDetails: () => [{ shape: spec.inputShape }],
      getOutputDetails: () => [{ shape: spec.outputShape }],
    })),
    createTensor: vi.fn(() => input),
    predict: vi.fn(async () => [output]),
    readTensor: vi.fn(() => { throw new Error('GPU tensor requires asynchronous readback'); }),
    readTensorAsync: vi.fn(async () => new Float32Array([1, 2, 3, 5])),
    getModelInfo: () => ({ resolvedBackend: 'webgpu' }),
  };
  const context = { liteRt: runtime, backend: 'webgpu' } as unknown as RuntimeContext;
  const pipeline = new DepthEstimationPipeline(spec);
  const canvas = new OffscreenCanvas(2, 2);
  return { pipeline, context, canvas, runtime, input, output };
}

afterEach(() => vi.unstubAllGlobals());

describe('DA3 GPU output ownership', () => {
  it('reads GPU-resident output asynchronously, normalizes it and retires tensors', async () => {
    const { pipeline, context, canvas, runtime, input, output } = fixture();
    await pipeline.load(context);
    const frame = await pipeline.run({ canvas });
    expect([...frame.data]).toEqual([0, 0.25, 0.5, 1]);
    expect(frame.backend).toBe('webgpu');
    expect(runtime.readTensor).not.toHaveBeenCalled();
    expect(input.delete).toHaveBeenCalledTimes(1);
    expect(output.delete).toHaveBeenCalledTimes(1);
    expect(pipeline.status).toBe('ready');
  });

  it('releases output and input and permits retry after a failed readback', async () => {
    const { pipeline, context, canvas, runtime, input, output } = fixture();
    await pipeline.load(context);
    runtime.readTensorAsync.mockRejectedValueOnce(new Error('readback failed'));
    await expect(pipeline.run({ canvas })).rejects.toThrow('Depth inference failed');
    expect(input.delete).toHaveBeenCalledTimes(1);
    expect(output.delete).toHaveBeenCalledTimes(1);
    expect(pipeline.status).toBe('ready');
    await expect(pipeline.run({ canvas })).resolves.toMatchObject({ width: 2, height: 2 });
  });

  it('does not publish a cancelled GPU readback', async () => {
    const { pipeline, context, canvas, runtime, input, output } = fixture();
    const controller = new AbortController();
    await pipeline.load(context);
    runtime.readTensorAsync.mockImplementationOnce(async () => {
      controller.abort();
      return new Float32Array([1, 2, 3, 5]);
    });
    await expect(pipeline.run({ canvas }, {}, controller.signal)).rejects.toMatchObject({ code: 'CANCELLED' });
    expect(input.delete).toHaveBeenCalledTimes(1);
    expect(output.delete).toHaveBeenCalledTimes(1);
  });
});
