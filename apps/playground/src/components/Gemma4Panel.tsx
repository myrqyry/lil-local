import {workspaceAdmission,type WorkspaceLease} from '../workspaceAdmission'
import {useEffect, useRef, useState} from 'react'
import {
  createClassicLiteRtLmWorkerClient,
  gemma4E2bManifest,
  gemma4E4bManifest,
  gemma4E4bGpuManifest,
  gemma4E2bWebManifest,
  gemma4E4bWebManifest,
  getPinnedGemma4WebSource,
  getPinnedGemma4FullSource,
  getPinnedGemma4GpuSource,
  type LiteRtLmWorkerPrompt,
  type LiteRtLmWorkerClient,
  type LiteRtLmWorkerTool,
  type LiteRtLmGenerationOptions,
} from '@lil-local/text-gen/litertlm'
import {canonicalWavBlob} from './gemma-audio'
import {manifestDownloadPlan} from '../catalogDownload'
import {catalogDownloadStatus,readDownloadedModelFile} from '../modelStorage'

const MODELS = [
  {id: 'full', label: 'Full E2B · Text, image and audio', manifest: gemma4E2bManifest, multimodal: true},
  {id: 'full-e4b', label: 'Full E4B · Experimental (load blocked)', manifest: gemma4E4bManifest, multimodal: true},
  {id: 'gpu-e4b', label: 'E4B GPU · Text, image and audio', manifest: gemma4E4bGpuManifest, multimodal: true},
  {id: 'e2b', label: 'Optimized E2B · Text only', manifest: gemma4E2bWebManifest, multimodal: false},
  {id: 'e4b', label: 'Optimized E4B · Text only', manifest: gemma4E4bWebManifest, multimodal: false},
] as const

const EXAMPLE_TOOLS: LiteRtLmWorkerTool[] = [{
  type: 'function',
  function: {
    name: 'record_answer',
    description: 'Record the answer to the current question.',
    parameters: {type: 'object', properties: {answer: {type: 'string'}}, required: ['answer']},
  },
}]

type Stage = 'idle' | 'loading' | 'ready' | 'generating' | 'error'
type ChatTurn = {role: 'user' | 'assistant'; text: string}
type ChatStats = {tokenCount: number; prefillTokensPerSecond: number; decodeTokensPerSecond: number}

/**
 * Browser-local Gemma 4 native inference through the shared LiteRT-LM
 * worker. The complete E2B model supports real image and WAV audio input
 * with GPU vision + CPU audio (proven in PodQast's Chromium browser run);
 * optimized web exports remain text-only.
 */
export function Gemma4Panel({initialPreset}: {initialPreset?:string} = {}) {
  const [modelId, setModelId] = useState<'full'|'full-e4b'|'gpu-e4b'|'e2b'|'e4b'>(()=>initialPreset==='e2b'||initialPreset==='e4b'||initialPreset==='full-e4b'||initialPreset==='gpu-e4b'?initialPreset:'full')
  const [modelFile, setModelFile] = useState<File | null>(null)
  const [imageFile, setImageFile] = useState<File | null>(null)
  const [audioFile, setAudioFile] = useState<File | null>(null)
  const [attachmentEpoch, setAttachmentEpoch] = useState(0)
  const [prompt, setPrompt] = useState('What is one interesting fact about the night sky?')
  const [maxTokens, setMaxTokens] = useState(128)
  const [stage, setStage] = useState<Stage>('idle')
  const [output, setOutput] = useState('')
  const [reasoning, setReasoning] = useState('')
  const [turns, setTurns] = useState<ChatTurn[]>([])
  const [activeQuestion, setActiveQuestion] = useState<string | null>(null)
  const [thinking, setThinking] = useState(false)
  const [toolMode, setToolMode] = useState(false)
  const [toolDeclarations, setToolDeclarations] = useState(() => JSON.stringify(EXAMPLE_TOOLS, null, 2))
  const [stats, setStats] = useState<ChatStats | null>(null)
  const [error, setError] = useState('')
  const clientRef = useRef<LiteRtLmWorkerClient | null>(null)
  const controllerRef = useRef<AbortController | null>(null)
  const generationRef = useRef(0)
  const admissionRef = useRef<{controller:AbortController;lease:Promise<WorkspaceLease>}|null>(null)
  // A native LiteRT-LM Conversation is shared by turns with this ID. Changing
  // it starts a fresh native session on the next prompt; Unload frees the worker.
  const sessionCounterRef = useRef(0)

  const model = MODELS.find(item => item.id === modelId) ?? MODELS[0]
  const toolsAvailable = model.id === 'full' || model.id === 'gpu-e4b'
  const useTools = toolsAvailable && toolMode
  const modelAsset = model.manifest.assets[0]
  const expectedFileName = modelAsset?.path.split('/').pop() ?? ''
  const remoteBytes = modelAsset?.bytes ?? 0
  const [downloaded,setDownloaded]=useState(false)
  useEffect(()=>{let live=true;setDownloaded(false);const refresh=()=>{void catalogDownloadStatus(manifestDownloadPlan(model.manifest)).then(s=>{if(live)setDownloaded(s.complete)}).catch(()=>{if(live)setDownloaded(false)})};refresh();window.addEventListener('lil-catalog-storage-change',refresh);return()=>{live=false;window.removeEventListener('lil-catalog-storage-change',refresh)}},[model.manifest])

  function retireClient() {
    const admission=admissionRef.current
    admissionRef.current=null
    admission?.controller.abort()
    const client=clientRef.current
    clientRef.current=null
    const completion=client?.disposeAsync() ?? Promise.resolve()
    // The lease remains held until worker termination, not merely until its
    // dispose message was posted. Forced termination is not a VRAM fence.
    if(admission) void admission.lease.then(
      lease=>lease.releaseAfter(completion),
      async()=>{await completion},
    ).catch(reason=>console.error('Gemma worker retirement failed',reason))
    else void completion.catch(reason=>console.error('Gemma worker retirement failed',reason))
  }

  function unload() {
    generationRef.current++
    sessionCounterRef.current++
    controllerRef.current?.abort()
    controllerRef.current = null
    retireClient()
    setTurns([])
    setActiveQuestion(null)
    setStats(null)
    setImageFile(null)
    setAudioFile(null)
    setAttachmentEpoch(value => value + 1)
    setStage('idle')
  }

  function newChat() {
    if (stage === 'loading' || stage === 'generating') return
    sessionCounterRef.current++
    setTurns([])
    setActiveQuestion(null)
    setStats(null)
    setOutput('')
    setReasoning('')
    setError('')
  }

  useEffect(() => {
    return () => {
      generationRef.current++
      controllerRef.current?.abort()
      retireClient()
    }
  }, [])

  async function load() {
    unload()
    const generation = generationRef.current
    setStage('loading')
    setError('')
    setOutput('')
    setReasoning('')
    try {
      const controller=new AbortController()
      const lease=workspaceAdmission.acquire('Gemma 4',controller.signal)
      admissionRef.current={controller,lease}
      await lease
      if (generation !== generationRef.current) return
      const browser = navigator as Navigator & {gpu?: {requestAdapter(): Promise<unknown>}}
      if (!browser.gpu || !(await browser.gpu.requestAdapter())) {
        throw new Error('WebGPU adapter unavailable. Gemma 4 browser models need WebGPU.')
      }
      if (generation !== generationRef.current) return
      if (modelFile && (modelFile.name !== expectedFileName || modelFile.size !== remoteBytes)) {
        throw new Error('Choose the matching official WebGPU model file: ' + expectedFileName)
      }
      const cachedFile=modelFile?undefined:await readDownloadedModelFile(manifestDownloadPlan(model.manifest),modelAsset,controller.signal)
      if(generation!==generationRef.current)return
      const client = createClassicLiteRtLmWorkerClient()
      clientRef.current = client
      await client.load(modelFile ?? cachedFile ?? (model.id==='gpu-e4b'
        ? getPinnedGemma4GpuSource(model.manifest)
        : model.multimodal
        ? getPinnedGemma4FullSource(model.manifest)
        : getPinnedGemma4WebSource(model.manifest)), {
        engine: 'litert-lm',
        wasmBase: new URL('/vendor/litert-lm-0.19.0/', window.location.href).href,
        ...(model.multimodal ? {
          visionBackend: 'gpu' as const,
          audioBackend: 'cpu' as const,
          maxNumImages: model.id==='full' ? 8 : 1,
        } : {}),
      })
      if (generation !== generationRef.current) return
      setStage('ready')
    } catch (reason) {
      if (generation !== generationRef.current) return
      retireClient()
      setStage('error')
      setError(reason instanceof Error ? reason.message : String(reason))
    }
  }

  async function generate() {
    const client = clientRef.current
    if (!client || stage !== 'ready') return
    if (!prompt.trim()) {
      setError('Enter a text prompt.')
      return
    }
    if (!model.multimodal && (imageFile || audioFile)) {
      setError('Choose a multimodal Gemma model for image/audio input.')
      return
    }
    if (imageFile && (!['image/png','image/jpeg','image/webp'].includes(imageFile.type) || imageFile.size > 8_000_000)) {
      setError('Image must be PNG, JPEG or WebP (up to 8 MB).')
      return
    }
    const controller = new AbortController()
    controllerRef.current = controller
    const generation = generationRef.current
    const question = prompt.trim()
    const submittedImage = model.multimodal ? imageFile : null
    const submittedAudio = model.multimodal ? audioFile : null
    const sessionId = 'gemma-chat-' + sessionCounterRef.current
    setStage('generating')
    setActiveQuestion(question)
    setError('')
    setOutput('')
    setReasoning('')
    setStats(null)
    try {
      const content: LiteRtLmWorkerPrompt = !submittedImage && !submittedAudio
        ? question
        : [
          ...(submittedImage ? [{type: 'image' as const, data: submittedImage}] : []),
          {type: 'text', text: question},
          ...(submittedAudio ? [{type: 'audio' as const, data: await canonicalWavBlob(submittedAudio)}] : []),
        ]
      const options: LiteRtLmGenerationOptions = {
        maxOutputTokens: maxTokens,
        enableThinking: thinking,
        onReasoning: text => {
          if (generation === generationRef.current && !controller.signal.aborted) {
            setReasoning(previous => previous + text)
          }
        },
      }
      let result: string
      if (useTools) {
        // Input is declarations, never code or an implementation. Native tool
        // proposals are a separate one-shot mode, not an executable chat.
        const tools = JSON.parse(toolDeclarations) as LiteRtLmWorkerTool[]
        if (!Array.isArray(tools) || !tools.length) throw new Error('Enter a nonempty array of tool declarations.')
        const response = await client.generateWithTools(content, tools, controller.signal, {
          ...options,
          systemPrompt: 'Use the provided tools to fulfill the request. Call only the relevant tools. Never invent actions.',
        })
        result = JSON.stringify(response, null, 2)
      } else {
        result = await client.generate(content,
          text => { if (generation === generationRef.current) setOutput(previous => previous + text) },
          controller.signal,
          {...options, sessionId, onStats: data => {
            if (generation === generationRef.current && !controller.signal.aborted) setStats(data)
          }},
        )
      }
      if (generation === generationRef.current && !controller.signal.aborted) {
        setOutput(result)
        if (!useTools) setTurns(previous => [...previous, {role: 'user', text: question}, {role: 'assistant', text: result}])
        setActiveQuestion(null)
        setPrompt('')
        setImageFile(null)
        setAudioFile(null)
        setAttachmentEpoch(value => value + 1)
        setStage('ready')
      }
    } catch (reason) {
      if (generation !== generationRef.current) return
      // A cancelled or failed native turn may have an incomplete KV cache.
      // Never display stale chat history as if the next prompt can use it.
      sessionCounterRef.current++
      setTurns([])
      setActiveQuestion(null)
      setStats(null)
      setOutput('')
      setReasoning('')
      setStage('ready')
      setError(controller.signal.aborted
        ? 'Generation canceled. Native chat context reset.'
        : (reason instanceof Error ? reason.message : String(reason)) + ' · Native chat context reset.')
    } finally {
      if (controllerRef.current === controller) controllerRef.current = null
    }
  }

  return <section className="space-y-4" aria-label="Gemma 4 browser inference">
    <div className="next-step" aria-label="Next step">
      <span className="next-step__label">Next step</span>
      <p>{stage==='ready' ? 'Enter a prompt'+(model.multimodal?' or attach an image or WAV file':'')+', then generate locally.'
        :stage==='generating'?'Generating your response. Cancel if needed.'
        :stage==='loading'?'Loading model weights. Wait for the ready status.'
        :'Select Download & load locally, or supply your own model file.'}</p>
    </div>
    <p className="text-xs text-on-surface-variant">{initialPreset ? (model.id==='full-e4b'?'Full E4B: pinned file verified, but browser loading aborts in LiteRT-LM 0.19.0. Experimental retry only.':model.id==='gpu-e4b'?'E4B GPU: text, image and WAV audio verified on NVIDIA Turing WebGPU.':model.multimodal?'Text, image and WAV audio.':'Text only.') : 'Full E2B supports text, image and WAV audio. Full E4B loading currently aborts. E4B GPU supports text, image and WAV audio on verified hardware. Legacy web variants are text-only.'} Chat stays in memory on this device.</p>
    {!initialPreset && <label className="block text-xs text-on-surface-variant">
      Model
      <select aria-label="Gemma model" value={modelId}
        onChange={event => {
          unload()
          setModelId(event.target.value as 'full'|'full-e4b'|'gpu-e4b'|'e2b'|'e4b')
          setToolMode(false)
          setModelFile(null)
          setError('')
        }}
        className="mt-1 w-full rounded-lg border border-outline bg-surface-container px-3 py-2 text-on-surface">
        {MODELS.map(item => <option key={item.id} value={item.id}>{item.label}</option>)}
      </select>
    </label>}
    <label className="block text-xs text-on-surface-variant">
      Optional local LiteRT-LM model file (otherwise use the pinned official model)
      <input key={modelId} type="file" accept=".litertlm" aria-label="Gemma local model file"
        onChange={event => {
          unload()
          setModelFile(event.target.files?.[0] ?? null)
          setError('')
        }}
        className="mt-1 block w-full text-xs text-on-surface"/>
    </label>
    <p className="text-xs text-on-surface-variant">
      {modelFile
        ? 'Selected local file: ' + modelFile.name + ' (filename/size checked; content not cryptographically verified by this UI)'
        : downloaded ? 'Verified catalog download available on this device.' : 'Official pinned download: ' + expectedFileName + ' (' + (remoteBytes / 1e9).toFixed(2) + ' GB). Download only after clicking Load.'}
    </p>
    <div className="flex flex-wrap items-center gap-3">
      <button type="button" aria-label="Load Gemma locally"
        disabled={stage === 'loading' || stage === 'ready' || stage === 'generating'}
        onClick={() => void load()}
        className="rounded-full bg-primary px-5 py-2 text-sm font-semibold text-on-primary disabled:opacity-50">
        {stage === 'loading' ? 'Loading model…' : modelFile ? 'Load selected local model' : downloaded ? 'Load downloaded model' : 'Download & load locally'}
      </button>
      {(stage === 'loading' || stage === 'ready' || stage === 'generating') && (
        <button type="button" onClick={unload}
          className="rounded-full border border-outline px-4 py-2 text-xs text-on-surface">
          Unload / stop
        </button>
      )}
      <span className="text-xs text-on-surface-variant" role="status">Gemma status: {stage}</span>
    </div>
    {error && <p role="alert" className="text-sm text-error">{error}</p>}
    <div className="flex flex-wrap items-center gap-4">
      <button hidden={!!initialPreset && stage!=='ready'} type="button" aria-label="New Gemma chat"
        disabled={stage !== 'ready'}
        onClick={newChat}
        className="rounded-full border border-outline px-4 py-2 text-xs text-on-surface disabled:opacity-50">
        New chat
      </button>
      <details className="text-xs text-on-surface-variant">
        <summary className="cursor-pointer">Generation settings</summary>
      <label className="mt-2 flex items-center gap-2 text-xs text-on-surface-variant">
        <input type="checkbox" aria-label="Enable thinking" checked={thinking}
          disabled={stage === 'loading' || stage === 'generating'}
          onChange={event => {newChat(); setThinking(event.target.checked)}}
        />
        Enable thinking (starts a new chat)
      </label>
        {toolsAvailable && <label className="mt-2 flex items-center gap-2">
          <input type="checkbox" aria-label="Native tool proposals" checked={useTools}
            disabled={stage === 'loading' || stage === 'generating'}
            onChange={event => {newChat(); setToolMode(event.target.checked)}}/>
          Native tool proposals (one-shot)
        </label>}
        <label className="mt-2 flex items-center gap-2">Max output tokens
          <input aria-label="Gemma max output tokens" type="number" min={1} max={512} value={maxTokens}
            disabled={stage === 'generating' || turns.length > 0}
            onChange={event => setMaxTokens(Math.max(1, Math.min(512, Number(event.target.value)||1)))}
            className="w-20 rounded-lg border border-outline bg-surface-container px-2 py-1 text-on-surface"/>
        </label>
      </details>
    </div>
    <div hidden={!turns.length&&!activeQuestion} aria-label="Gemma chat history" className="space-y-2">
      {(activeQuestion ? turns : turns.slice(0, -1)).map((turn, index) => (
        <div key={index} className="rounded-lg border border-outline-variant p-3 text-sm text-on-surface">
          <span className="font-semibold">{turn.role === 'user' ? 'You' : 'Gemma'}:</span> {turn.text}
        </div>
      ))}
      {activeQuestion && <div className="rounded-lg border border-outline-variant p-3 text-sm text-on-surface">
        <span className="font-semibold">You:</span> {activeQuestion}
      </div>}
    </div>
    {model.multimodal && <div className="grid gap-3 sm:grid-cols-2">
      <label className="block text-xs text-on-surface-variant">
        Image (PNG, JPEG, WebP, up to 8 MB)
        <input key={'image-'+attachmentEpoch} aria-label="Gemma image input"
          disabled={stage === 'generating'} type="file" accept="image/png,image/jpeg,image/webp"
          onChange={event => setImageFile(event.target.files?.[0] ?? null)}
          className="mt-1 block w-full text-xs text-on-surface"/>
        {imageFile && <span>Selected: {imageFile.name}</span>}
      </label>
      <label className="block text-xs text-on-surface-variant">
        Audio (16 kHz mono, 16-bit PCM WAV, up to 8 MB)
        <input key={'audio-'+attachmentEpoch} aria-label="Gemma WAV audio input"
          disabled={stage === 'generating'} type="file" accept=".wav,audio/wav"
          onChange={event => setAudioFile(event.target.files?.[0] ?? null)}
          className="mt-1 block w-full text-xs text-on-surface"/>
        {audioFile && <span>Selected: {audioFile.name}</span>}
      </label>
    </div>}
    {useTools && <label className="block text-xs text-on-surface-variant">
      Tool declarations (JSON array)
      <textarea aria-label="Gemma tool declarations" rows={7} spellCheck={false} value={toolDeclarations}
        disabled={stage === 'generating'} onChange={event => setToolDeclarations(event.target.value)}
        className="mt-1 w-full rounded-lg border border-outline bg-surface-container p-2 font-mono text-xs text-on-surface"/>
      <span>Native constrained decoding; proposed calls are displayed, never executed. Each request starts fresh.</span>
    </label>}
    <div className="eui-workspace-composer"><label className="block text-xs text-on-surface-variant">Prompt
      <textarea aria-label="Gemma prompt" rows={3} value={prompt}
        onChange={event => setPrompt(event.target.value)}
        className="mt-1 w-full rounded-xl border border-outline bg-surface-container p-3 text-sm text-on-surface"/>
    </label>
    <div className="flex flex-wrap items-center gap-3">
      <button type="button" aria-label="Generate with Gemma locally"
        disabled={stage !== 'ready'} onClick={() => void generate()}
        className="rounded-full bg-primary px-5 py-2 text-sm font-semibold text-on-primary disabled:opacity-50">
        Generate locally
      </button>
      {stage === 'generating' && <button type="button"
        onClick={() => controllerRef.current?.abort()}
        className="rounded-full border border-outline px-4 py-2 text-xs text-on-surface">
        Cancel generation
      </button>}
    </div>
    </div>
    {(stage==='generating' || output || reasoning) && <div className="rounded-xl border border-outline-variant bg-surface-container p-3">
      <p className="mb-2 text-xs font-semibold text-on-surface-variant">Model output</p>
      <pre aria-label="Gemma model output" className="min-h-24 whitespace-pre-wrap break-words text-sm text-on-surface">{output}</pre>
      {reasoning && <details className="mt-3 text-xs text-on-surface-variant">
        <summary>Reasoning channel</summary>
        <pre className="mt-2 whitespace-pre-wrap break-words">{reasoning}</pre>
      </details>}
    </div>}
    {stats && <p aria-label="Gemma inference stats" className="text-xs text-on-surface-variant">
      Native session: {stats.tokenCount.toLocaleString()} tokens · prefill {stats.prefillTokensPerSecond > 0 ? stats.prefillTokensPerSecond.toFixed(1) + ' tok/s' : 'unavailable'} · decode {stats.decodeTokensPerSecond > 0 ? stats.decodeTokensPerSecond.toFixed(1) + ' tok/s' : 'unavailable'}
    </p>}
    <details className="text-xs text-on-surface-variant"><summary className="cursor-pointer">Runtime evidence & file requirements</summary><p className="mt-2">
      Full E2B has a verified browser vision path (GPU) and native WAV path
      (CPU audio encoder). Smaller optimized web exports lack those encoders
      and remain text-only. Audio must be a decoded canonical 16 kHz mono PCM
      WAV; this screen does not yet convert MP3 or WebM. Unload releases the
      worker. Model weights are not bundled into the application.
    </p></details>
  </section>
}
