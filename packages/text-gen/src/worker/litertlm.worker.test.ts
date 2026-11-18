import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { LiteRtLmWorkerRequest, LiteRtLmWorkerResponse } from './protocol';

const mediaPipe = vi.hoisted(() => ({
  load: vi.fn(),
  generate: vi.fn(),
  cancel: vi.fn(),
  dispose: vi.fn(),
}));

const liteRt = vi.hoisted(() => ({
  backend: { CPU: 3, GPU: 4 },
  createEngine: vi.fn(),
  wasmLoad: vi.fn(),
  createConversation: vi.fn(),
  engineDelete: vi.fn(),
  conversationCancel: vi.fn(),
  conversationDelete: vi.fn(),
  sendMessage: vi.fn(),
  sendMessageStreaming: vi.fn(),
  getTokenCount: vi.fn(),
  getBenchmarkInfo: vi.fn(),
}));

vi.mock('@litert-lm/core', () => ({
  Backend: liteRt.backend,
  Engine: { create: liteRt.createEngine },
  getOrLoadGlobalLiteRtLm: liteRt.wasmLoad,
}));

vi.mock('./mediapipe-engine', () => ({
  MediaPipeMultimodalEngine: class {
    load(model: string | Blob, options?: unknown) {
      return mediaPipe.load(model, options);
    }
    generate(prompt: unknown, onToken: unknown) {
      return mediaPipe.generate(prompt, onToken);
    }
    cancel() {
      return mediaPipe.cancel();
    }
    dispose() {
      return mediaPipe.dispose();
    }
  },
}));

interface FakeWorkerScope {
  onmessage: ((event: MessageEvent<LiteRtLmWorkerRequest>) => void) | null;
  postMessage: ReturnType<typeof vi.fn>;
}
async function flushWorker(): Promise<void> {
  await Promise.resolve();
  await Promise.resolve();
  await new Promise((resolve) => setTimeout(resolve, 0));
}

async function bootWorker(): Promise<{
  scope: FakeWorkerScope;
  messages: LiteRtLmWorkerResponse[];
}> {
  vi.resetModules();
  const messages: LiteRtLmWorkerResponse[] = [];
  const scope: FakeWorkerScope = {
    onmessage: null,
    postMessage: vi.fn((message: LiteRtLmWorkerResponse) => messages.push(message)),
  };
  vi.stubGlobal('self', scope);
  await import('./litertlm.worker');
  if (!scope.onmessage) throw new Error('worker did not install onmessage');
  return { scope, messages };
}

function send(scope: FakeWorkerScope, data: LiteRtLmWorkerRequest): void {
  scope.onmessage?.({ data } as MessageEvent<LiteRtLmWorkerRequest>);
}

describe('LiteRT-LM worker dispatch', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    Object.assign(liteRt.backend, { CPU: 3, GPU: 4 });
    mediaPipe.load.mockResolvedValue(undefined);
    mediaPipe.generate.mockResolvedValue('');

    liteRt.wasmLoad.mockResolvedValue(undefined);
    liteRt.sendMessage.mockResolvedValue({ text: '' });
    liteRt.getTokenCount.mockResolvedValue(42);
    liteRt.getBenchmarkInfo.mockResolvedValue({
      lastPrefillTokensPerSecond: 150, lastDecodeTokensPerSecond: 38,
      lastPrefillTokenCount: 12, lastDecodeTokenCount: 18, timeToFirstTokenInSecond: 0.3,
    });
    liteRt.sendMessageStreaming.mockReturnValue(
      new ReadableStream({
        start(controller) {
          controller.close();
        },
      }),
    );
    liteRt.createConversation.mockResolvedValue({
      sendMessage: liteRt.sendMessage,
      sendMessageStreaming: liteRt.sendMessageStreaming,
      getTokenCount: liteRt.getTokenCount,
      getBenchmarkInfo: liteRt.getBenchmarkInfo,
      cancel: liteRt.conversationCancel,
      delete: liteRt.conversationDelete,
    });
    liteRt.createEngine.mockResolvedValue({
      createConversation: liteRt.createConversation,
      delete: liteRt.engineDelete,
    });
  });
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it('initializes version-aligned LiteRT-LM WASM before worker model creation', async () => {
    const { scope, messages } = await bootWorker()
    send(scope, { type: 'load', model: 'local.litertlm', options: { wasmBase: '/local-litert-lm-wasm/' } })
    await flushWorker()
    expect(liteRt.wasmLoad).toHaveBeenCalledExactlyOnceWith('/local-litert-lm-wasm/')
    expect(liteRt.wasmLoad.mock.invocationCallOrder[0])
      .toBeLessThan(liteRt.createEngine.mock.invocationCallOrder[0])
    expect(messages).toContainEqual({ type: 'ready' })
  })

  it('resolves WASM binary files relative to the explicitly hosted runtime directory', async () => {
    const { scope, messages } = await bootWorker();
    send(scope, {
      type: 'load', model: 'vision.litertlm',
      options: { wasmBase: 'https://example.test/vendor/litertlm-core/', visionBackend: 'gpu' },
    });
    await flushWorker();
    const module = (scope as FakeWorkerScope & {
      Module?: { locateFile: (name: string) => string };
    }).Module;
    expect(module?.locateFile('litertlm_wasm_internal.wasm')).toBe(
      'https://example.test/vendor/litertlm-core/litertlm_wasm_internal.wasm',
    );
    expect(messages).toContainEqual({ type: 'ready' });
  });

  it('does not open a worker model after an incompatible WASM load', async () => {
    liteRt.wasmLoad.mockRejectedValueOnce(new Error('WASM version mismatch'))
    const { scope, messages } = await bootWorker()
    send(scope, { type: 'load', model: 'local.litertlm' })
    await flushWorker()
    expect(liteRt.createEngine).not.toHaveBeenCalled()
    expect(messages).toContainEqual(expect.objectContaining({ type: 'error', message: expect.stringContaining('WASM version mismatch') }))
  })

  it('rejects image and audio executor options for known Gemma 4 web-only checkpoints before native init', async () => {
    const urls = [
      'hf://litert-community/gemma-4-E2B-it-litert-lm@b3ca0d2f076785a8f4b2219ddbd2bdb99954eae1/gemma-4-E2B-it-web.litertlm',
      'https://example.test/gemma-4-E4B-it-web.litertlm',
    ];
    for (const model of urls) {
      for (const options of [{ visionBackend: 'gpu' as const }, { audioBackend: 'gpu' as const }]) {
        const { scope, messages } = await bootWorker();
        send(scope, { type: 'load', model, options });
        await flushWorker();
        expect(liteRt.wasmLoad).not.toHaveBeenCalled();
        expect(liteRt.createEngine).not.toHaveBeenCalled();
        expect(messages).toContainEqual(expect.objectContaining({
          type: 'error', message: expect.stringContaining('text-only'),
        }));
        vi.clearAllMocks();
      }
    }
  });

  it('keeps a native conversation across turns and deletes it on a new session and unload', async () => {
    const { scope, messages } = await bootWorker();
    send(scope, { type: 'load', model: 'gemma-4-E2B-it-web.litertlm' });
    await flushWorker();
    send(scope, { type: 'generate', id: 'first', prompt: 'My secret word is tangerine.', config: { sessionId: 'chat-a', maxOutputTokens: 64 } });
    await flushWorker();
    send(scope, { type: 'generate', id: 'second', prompt: 'What was my secret word?', config: { sessionId: 'chat-a', maxOutputTokens: 64 } });
    await flushWorker();
    expect(messages).toContainEqual({ type: 'complete', id: 'second' });
    expect(liteRt.createConversation).toHaveBeenCalledTimes(1);
    expect(liteRt.sendMessageStreaming).toHaveBeenCalledTimes(2);
    expect(messages).toContainEqual({
      type: 'stats', id: 'second',
      data: {tokenCount: 42, prefillTokensPerSecond: 150, decodeTokensPerSecond: 38},
    });
    expect(liteRt.conversationDelete).not.toHaveBeenCalled();
    send(scope, { type: 'generate', id: 'fresh', prompt: 'New chat.', config: { sessionId: 'chat-b', maxOutputTokens: 64 } });
    await flushWorker();
    expect(liteRt.conversationDelete).toHaveBeenCalledTimes(1);
    expect(liteRt.createConversation).toHaveBeenCalledTimes(2);
    send(scope, { type: 'dispose' });
    await flushWorker();
    expect(liteRt.conversationDelete).toHaveBeenCalledTimes(2);
  });

  it('configures thinking mode when creating a native chat session', async () => {
    const { scope } = await bootWorker();
    send(scope, { type: 'load', model: 'gemma-4-E2B-it-web.litertlm' });
    await flushWorker();
    send(scope, { type: 'generate', id: 'thinking', prompt: 'Think.', config: { sessionId: 'chat-thinking', enableThinking: true } });
    await flushWorker();
    expect(liteRt.createConversation).toHaveBeenCalledWith(expect.objectContaining({
      preface: expect.objectContaining({ extra_context: { enable_thinking: true } }),
    }));
  });

  it('discards a cancelled native chat and creates a fresh session before the next turn', async () => {
    const { scope, messages } = await bootWorker();
    send(scope, { type: 'load', model: 'local.litertlm' });
    await flushWorker();
    let closeStream!: () => void;
    liteRt.sendMessageStreaming.mockReturnValueOnce(new ReadableStream({
      start(controller) { closeStream = () => controller.close(); },
    }));
    send(scope, { type: 'generate', id: 'abort-chat', prompt: 'Something', config: { sessionId: 'my-chat' } });
    await flushWorker();
    expect(liteRt.createConversation).toHaveBeenCalledTimes(1);
    send(scope, { type: 'cancel', id: 'abort-chat' });
    expect(liteRt.conversationCancel).toHaveBeenCalledTimes(1);
    closeStream();
    await flushWorker();
    expect(messages).toContainEqual({ type: 'cancelled', id: 'abort-chat' });
    expect(messages).not.toContainEqual({ type: 'complete', id: 'abort-chat' });
    expect(liteRt.conversationDelete).toHaveBeenCalledTimes(1);

    send(scope, { type: 'generate', id: 'after-abort', prompt: 'New turn', config: { sessionId: 'my-chat' } });
    await flushWorker();
    expect(liteRt.createConversation).toHaveBeenCalledTimes(2);
    expect(messages).toContainEqual({ type: 'complete', id: 'after-abort' });
  });

  it('rejects per-chat settings changes rather than silently reusing incompatible native state', async () => {
    const { scope, messages } = await bootWorker();
    send(scope, { type: 'load', model: 'local.litertlm' });
    await flushWorker();
    send(scope, { type: 'generate', id: 'original', prompt: 'Hello', config: { sessionId: 'fixed', maxOutputTokens: 32 } });
    await flushWorker();
    send(scope, { type: 'generate', id: 'changed', prompt: 'Hello', config: { sessionId: 'fixed', maxOutputTokens: 64 } });
    await flushWorker();
    expect(messages).toContainEqual(expect.objectContaining({
      type: 'error', id: 'changed', message: expect.stringContaining('settings changed'),
    }));
    expect(liteRt.createConversation).toHaveBeenCalledTimes(1);
    send(scope, { type: 'generate', id: 'unchanged', prompt: 'Hello', config: { sessionId: 'fixed', maxOutputTokens: 32 } });
    await flushWorker();
    expect(messages).toContainEqual({ type: 'complete', id: 'unchanged' });
    expect(liteRt.createConversation).toHaveBeenCalledTimes(1);
  });

  it('forwards image bytes only when LiteRT-LM vision was explicitly enabled', async () => {
    const { scope, messages } = await bootWorker();
    send(scope, { type: 'load', model: 'vision.litertlm', options: { visionBackend: 'gpu' } });
    await flushWorker();
    const image = new Blob([new Uint8Array([1, 2, 3])], { type: 'image/png' });
    send(scope, { type: 'generate', id: 'image', prompt: [{ type: 'text', text: 'Describe: ' }, { type: 'image', data: image }] });
    await flushWorker();
    expect(liteRt.createEngine).toHaveBeenCalledWith(expect.objectContaining({ visionBackend: 4 }));
    expect(liteRt.sendMessageStreaming).toHaveBeenCalledWith({ role: 'user', content: [{ type: 'text', text: 'Describe: ' }, { type: 'image', data: image }] });
    expect(messages).toContainEqual({ type: 'complete', id: 'image' });
  });

  it('reserves image capacity in native engine settings when vision is enabled', async () => {
    const { scope, messages } = await bootWorker();
    send(scope, {
      type: 'load', model: 'full-gemma4.litertlm',
      options: { visionBackend: 'gpu', maxNumImages: 8 },
    });
    await flushWorker();
    expect(liteRt.createEngine).toHaveBeenCalledWith(expect.objectContaining({
      visionBackend: 4,
      mainExecutorSettings: { maxNumTokens: 8192, maxNumImages: 8 },
    }));
    expect(messages).toContainEqual({ type: 'ready' });
  });

  it('enables full-model GPU audio and forwards a WAV Blob as native LiteRT message data', async () => {
    const { scope, messages } = await bootWorker();
    send(scope, {
      type: 'load', model: 'full-gemma4.litertlm',
      options: { visionBackend: 'gpu', audioBackend: 'gpu', maxNumImages: 8 },
    });
    await flushWorker();
    const wav = new Blob([new Uint8Array([82, 73, 70, 70])], { type: 'audio/wav' });
    send(scope, {
      type: 'generate', id: 'audio',
      prompt: [{ type: 'text', text: 'Transcribe:' }, { type: 'audio', data: wav }],
    });
    await flushWorker();
    expect(liteRt.createEngine).toHaveBeenCalledWith(expect.objectContaining({
      visionBackend: 4,
      audioBackend: 4,
    }));
    expect(liteRt.sendMessageStreaming).toHaveBeenCalledWith({
      role: 'user',
      content: [{ type: 'text', text: 'Transcribe:' }, { type: 'audio', data: wav }],
    });
    expect(messages).toContainEqual({ type: 'complete', id: 'audio' });
  });

  it('rejects audio without explicitly enabling the LiteRT audio backend', async () => {
    const { scope, messages } = await bootWorker();
    send(scope, { type: 'load', model: 'text-only.litertlm' });
    await flushWorker();
    send(scope, { type: 'generate', id: 'audio-off',
      prompt: [{ type: 'audio', data: new Blob(['wav'], { type: 'audio/wav' }) }],
    });
    await flushWorker();
    expect(liteRt.sendMessageStreaming).not.toHaveBeenCalled();
    expect(messages).toContainEqual(expect.objectContaining({
      type: 'error', id: 'audio-off', message: expect.stringContaining('audioBackend'),
    }));
  });

  it('rejects image messages when the LiteRT-LM engine was loaded text-only', async () => {
    const { scope, messages } = await bootWorker();
    send(scope, { type: 'load', model: 'text.litertlm' });
    await flushWorker();
    send(scope, { type: 'generate', id: 'image-off', prompt: [{ type: 'image', data: new Blob(['x'], { type: 'image/png' }) }] });
    await flushWorker();
    expect(liteRt.sendMessageStreaming).not.toHaveBeenCalled();
    expect(messages).toContainEqual(expect.objectContaining({ type: 'error', id: 'image-off', message: expect.stringContaining('visionBackend') }));
  });

  it('rejects MediaPipe per-generation config instead of silently dropping it', async () => {
    const { scope, messages } = await bootWorker();
    send(scope, { type: 'load', model: 'model.task', options: { engine: 'mediapipe' } });
    await flushWorker();

    send(scope, {
      type: 'generate',
      id: 'configured',
      prompt: 'hello',
      config: { temperature: 0.2 },
    });
    await flushWorker();

    expect(mediaPipe.generate).not.toHaveBeenCalled();
    expect(messages).toContainEqual({
      type: 'error',
      id: 'configured',
      message: expect.stringContaining('Per-generation config is not supported'),
    });
  });

  it('serializes reload behind active generation while keeping cancel immediate', async () => {
    const { scope, messages } = await bootWorker();
    send(scope, { type: 'load', model: 'first.task', options: { engine: 'mediapipe' } });
    await flushWorker();
    let releaseGeneration!: () => void;
    mediaPipe.generate.mockImplementationOnce(
      () => new Promise<string>((resolve) => {
        releaseGeneration = () => resolve('');
      }),
    );

    send(scope, { type: 'generate', id: 'active', prompt: 'hello' });
    await flushWorker();
    expect(mediaPipe.generate).toHaveBeenCalledTimes(1);

    send(scope, { type: 'load', model: 'second.task', options: { engine: 'mediapipe' } });
    send(scope, { type: 'cancel', id: 'active' });

    expect(mediaPipe.cancel).toHaveBeenCalledTimes(1);
    expect(mediaPipe.load).toHaveBeenCalledTimes(1);

    releaseGeneration();
    await flushWorker();

    expect(mediaPipe.dispose).toHaveBeenCalledTimes(1);
    expect(mediaPipe.load).toHaveBeenCalledTimes(2);
    expect(messages).not.toContainEqual({ type: 'complete', id: 'active' });
    expect(messages).toContainEqual({ type: 'cancelled', id: 'active' });
    expect(messages.filter((message) => message.type === 'ready')).toHaveLength(2);
  });

  it('cancels LiteRT-LM generation that is waiting for createConversation', async () => {
    const { scope, messages } = await bootWorker();
    send(scope, { type: 'load', model: 'model.litertlm' });
    await flushWorker();

    let releaseConversation!: () => void;
    liteRt.createConversation.mockImplementationOnce(
      () => new Promise((resolve) => {
        releaseConversation = () => resolve({
          sendMessage: liteRt.sendMessage,
          sendMessageStreaming: liteRt.sendMessageStreaming,
          cancel: liteRt.conversationCancel,
          delete: liteRt.conversationDelete,
        });
      }),
    );

    send(scope, { type: 'generate', id: 'litert-pending', prompt: 'hello' });
    await flushWorker();
    expect(liteRt.createConversation).toHaveBeenCalledTimes(1);

    send(scope, { type: 'cancel', id: 'litert-pending' });
    expect(liteRt.conversationCancel).not.toHaveBeenCalled();

    releaseConversation();
    await flushWorker();

    expect(liteRt.conversationDelete).toHaveBeenCalledTimes(1);
    expect(liteRt.sendMessageStreaming).not.toHaveBeenCalled();
    expect(messages).not.toContainEqual({ type: 'complete', id: 'litert-pending' });
    expect(messages).toContainEqual({ type: 'cancelled', id: 'litert-pending' });

    // The generation's finally block must clear bookkeeping: a late cancel for
    // the same id is ignored rather than resurrecting cancellation state.
    send(scope, { type: 'cancel', id: 'litert-pending' });
    expect(liteRt.conversationCancel).not.toHaveBeenCalled();
  });

  it('preserves successful LiteRT generation and retries failed cleanup during dispose', async () => {
    const { scope, messages } = await bootWorker();
    send(scope, { type: 'load', model: 'model.litertlm' });
    await flushWorker();

    const cleanupError = new Error('conversation delete failed');
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    liteRt.conversationDelete
      .mockRejectedValueOnce(cleanupError)
      .mockResolvedValueOnce(undefined);

    send(scope, { type: 'generate', id: 'cleanup-failed', prompt: 'hello' });
    await flushWorker();

    const terminal = messages.filter(
      (message) =>
        'id' in message &&
        message.id === 'cleanup-failed' &&
        (message.type === 'complete' || message.type === 'cancelled' || message.type === 'error'),
    );
    expect(terminal).toEqual([{ type: 'complete', id: 'cleanup-failed' }]);
    expect(warn).toHaveBeenCalledWith(
      '[text-gen worker] LiteRT-LM conversation cleanup failed',
      cleanupError,
      '(not attached to primary error)',
    );
    expect(liteRt.conversationDelete).toHaveBeenCalledTimes(1);

    send(scope, { type: 'dispose' });
    await flushWorker();

    expect(liteRt.conversationDelete).toHaveBeenCalledTimes(2);
    expect(liteRt.engineDelete).toHaveBeenCalledTimes(1);
    expect(messages).toContainEqual({ type: 'disposed' });
  });

  it('warns when cleanup cannot be attached to a non-Error generation failure', async () => {
    const { scope, messages } = await bootWorker();
    send(scope, { type: 'load', model: 'model.litertlm' });
    await flushWorker();

    const cleanupError = new Error('conversation delete failed');
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    liteRt.sendMessageStreaming.mockReturnValueOnce(
      new ReadableStream({
        start(controller) {
          controller.error('generation failed');
        },
      }),
    );
    liteRt.conversationDelete.mockRejectedValueOnce(cleanupError);

    send(scope, { type: 'generate', id: 'non-error-failure', prompt: 'hello' });
    await flushWorker();

    expect(messages).toContainEqual({
      type: 'error',
      id: 'non-error-failure',
      message: 'generation failed',
    });
    expect(warn).toHaveBeenCalledWith(
      '[text-gen worker] LiteRT-LM conversation cleanup failed',
      cleanupError,
      '(not attached to primary error)',
    );
  });

  it('emits only cancelled when cancellation lands during LiteRT conversation deletion', async () => {
    const { scope, messages } = await bootWorker();
    send(scope, { type: 'load', model: 'model.litertlm' });
    await flushWorker();

    let releaseDelete!: () => void;
    liteRt.conversationDelete.mockImplementationOnce(
      () => new Promise<void>((resolve) => {
        releaseDelete = resolve;
      }),
    );

    send(scope, { type: 'generate', id: 'cleanup-race', prompt: 'hello' });
    await flushWorker();

    expect(liteRt.conversationDelete).toHaveBeenCalledTimes(1);
    expect(messages).not.toContainEqual({ type: 'complete', id: 'cleanup-race' });

    send(scope, { type: 'cancel', id: 'cleanup-race' });
    releaseDelete();
    await flushWorker();

    const terminal = messages.filter(
      (message) =>
        'id' in message &&
        message.id === 'cleanup-race' &&
        (message.type === 'complete' || message.type === 'cancelled'),
    );
    expect(terminal).toEqual([{ type: 'cancelled', id: 'cleanup-race' }]);
  });

  it('cancels active LiteRT-LM generation before serialized dispose tears down the engine', async () => {
    const { scope, messages } = await bootWorker();
    send(scope, { type: 'load', model: 'model.litertlm' });
    await flushWorker();

    let streamController!: ReadableStreamDefaultController<unknown>;
    liteRt.sendMessageStreaming.mockReturnValueOnce(
      new ReadableStream({
        start(controller) {
          streamController = controller;
        },
      }),
    );

    send(scope, { type: 'generate', id: 'litert-active', prompt: 'hello' });
    await flushWorker();
    expect(liteRt.sendMessageStreaming).toHaveBeenCalledTimes(1);

    send(scope, { type: 'dispose' });
    expect(liteRt.conversationCancel).toHaveBeenCalledTimes(1);

    streamController.close();
    await flushWorker();

    expect(liteRt.conversationDelete).toHaveBeenCalledTimes(1);
    expect(liteRt.engineDelete).toHaveBeenCalledTimes(1);
    expect(messages).toContainEqual({ type: 'cancelled', id: 'litert-active' });
    expect(messages).toContainEqual({ type: 'disposed' });
    expect(messages).not.toContainEqual({ type: 'complete', id: 'litert-active' });

    send(scope, { type: 'cancel', id: 'litert-active' });
    expect(liteRt.conversationCancel).toHaveBeenCalledTimes(1);
  });

  it('ignores late cancellation for an unknown generation id', async () => {
    const { scope } = await bootWorker();
    send(scope, { type: 'load', model: 'model.task', options: { engine: 'mediapipe' } });
    await flushWorker();

    send(scope, { type: 'cancel', id: 'already-finished' });

    expect(mediaPipe.cancel).not.toHaveBeenCalled();
  });

  it('uses the runtime SDK backend identifiers rather than assuming their numeric values', async () => {
    Object.assign(liteRt.backend, { CPU: 2, GPU: 3 });
    const { scope, messages } = await bootWorker();
    send(scope, {
      type: 'load', model: 'full.litertlm',
      options: { visionBackend: 'gpu', audioBackend: 'cpu' },
    });
    await flushWorker();
    expect(liteRt.createEngine).toHaveBeenCalledWith(expect.objectContaining({
      visionBackend: 3, audioBackend: 2,
    }));
    expect(messages).toContainEqual({ type: 'ready' });
  });
  it('returns completed native calls as one batch, not token text', async () => {
    const {scope,messages}=await bootWorker();
    send(scope,{type:'load',model:'gemma.litertlm'});
    await flushWorker();
    const tools=[{name:'speak',parameters:{type:'object' as const,properties:{text:{type:'string' as const}},required:['text']}}];
    liteRt.sendMessage.mockResolvedValueOnce({role:'model',content:'',tool_calls:[{type:'function',function:{name:'speak',arguments:{text:'323'}}}]});
    send(scope,{type:'generate',id:'tools',prompt:'17 times 19?',config:{tools,enableConstrainedDecoding:true,enableThinking:false,systemPrompt:'Use the tool.'}});
    await flushWorker();
    expect(liteRt.createConversation).toHaveBeenCalledWith({enableConstrainedDecoding:true,preface:{tools,messages:[{role:'system',content:'Use the tool.'}],extra_context:{enable_thinking:false}}});
    expect(messages).toContainEqual({type:'complete',id:'tools',toolCalls:[{name:'speak',arguments:{text:'323'}}]});
    expect(messages.some(m=>m.type==='token')).toBe(false);
  });

  it('rejects an undeclared native call without exposing a partial result',async()=>{
    const {scope,messages}=await bootWorker();
    send(scope,{type:'load',model:'gemma.litertlm'});await flushWorker();
    liteRt.sendMessage.mockResolvedValueOnce({role:'model',tool_calls:[{type:'function',function:{name:'unknown',arguments:{}}}]});
    send(scope,{type:'generate',id:'bad',prompt:'hi',config:{tools:[{name:'speak'}]}});
    await flushWorker();
    expect(messages).toContainEqual({type:'error',id:'bad',message:expect.stringContaining('undeclared')});
    expect(messages.some(m=>m.type==='complete')).toBe(false);
  });

  it('does not publish native calls after cancellation',async()=>{
    const {scope,messages}=await bootWorker();
    send(scope,{type:'load',model:'gemma.litertlm'});await flushWorker();
    let finish:(value:unknown)=>void=()=>{};
    liteRt.sendMessage.mockImplementationOnce(()=>new Promise(resolve=>{finish=resolve}));
    send(scope,{type:'generate',id:'cancel-tools',prompt:'hi',config:{tools:[{name:'speak'}]}});
    await flushWorker();
    send(scope,{type:'cancel',id:'cancel-tools'});
    finish({role:'model',tool_calls:[{type:'function',function:{name:'speak',arguments:{}}}]});
    await flushWorker();
    expect(messages).toContainEqual({type:'cancelled',id:'cancel-tools'});
    expect(messages.some(m=>m.type==='complete')).toBe(false);
  });

  it('rejects retained chat and history for one-shot native tool proposals',async()=>{
    const {scope,messages}=await bootWorker();
    send(scope,{type:'load',model:'gemma.litertlm'});await flushWorker();
    send(scope,{type:'generate',id:'chat-tools',prompt:'hi',config:{tools:[{name:'speak'}],sessionId:'chat'}});
    await flushWorker();
    expect(messages).toContainEqual({type:'error',id:'chat-tools',message:expect.stringContaining('one-shot')});
    expect(liteRt.createConversation).not.toHaveBeenCalled();
  });

  it('preserves multiple complete calls and supports an ordinary reply without a call',async()=>{
    const {scope,messages}=await bootWorker();
    send(scope,{type:'load',model:'gemma.litertlm'});await flushWorker();
    const config={tools:[{name:'speak'},{name:'pause'}]};
    liteRt.sendMessage.mockResolvedValueOnce({role:'model',content:'',tool_calls:[
      {type:'function',function:{name:'speak',arguments:{text:'hello'}}},
      {type:'function',function:{name:'pause',arguments:{}}},
    ]});
    send(scope,{type:'generate',id:'batch',prompt:'hi',config});await flushWorker();
    expect(messages).toContainEqual({type:'complete',id:'batch',toolCalls:[
      {name:'speak',arguments:{text:'hello'}},{name:'pause',arguments:{}},
    ]});
    liteRt.sendMessage.mockResolvedValueOnce({role:'model',content:'No action needed.'});
    send(scope,{type:'generate',id:'none',prompt:'hi',config});await flushWorker();
    expect(messages).toContainEqual({type:'token',id:'none',text:'No action needed.'});
    expect(messages).toContainEqual({type:'complete',id:'none',toolCalls:[]});
  });

  it('rejects malformed argument objects rather than repairing JSON strings',async()=>{
    const {scope,messages}=await bootWorker();
    send(scope,{type:'load',model:'gemma.litertlm'});await flushWorker();
    liteRt.sendMessage.mockResolvedValueOnce({role:'model',tool_calls:[{type:'function',function:{name:'speak',arguments:'{}'}}]});
    send(scope,{type:'generate',id:'malformed',prompt:'hi',config:{tools:[{name:'speak'}]}});await flushWorker();
    expect(messages).toContainEqual({type:'error',id:'malformed',message:expect.stringContaining('arguments must be an object')});
    expect(messages.some(m=>m.type==='complete')).toBe(false);
  });

});
