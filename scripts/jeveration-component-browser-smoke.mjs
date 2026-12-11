#!/usr/bin/env node
/** Opt-in actual graph qualification; not full Jeveration generation. No network downloads. */
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { createReadStream, existsSync, readFileSync, statSync } from 'node:fs'
import { createServer } from 'node:http'
import { resolve, basename } from 'node:path'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright'

const root = fileURLToPath(new URL('../', import.meta.url))
const [directory, mode = 'decision'] = process.argv.slice(2)
assert(directory && ['decision', 'backbone'].includes(mode) && process.argv.length <= 4,
  'Usage: node scripts/jeveration-component-browser-smoke.mjs <model-directory> [decision|backbone]')
const manifest = JSON.parse(readFileSync(resolve(root, 'docs/verification/2026-12-10-jeveration-onnx-assets.json'), 'utf8'))
const graphs = ['decision_embed_fp16.onnx', ...(mode === 'backbone' ? ['backbone_int8/chunk_0.onnx'] : [])]
const files = graphs.flatMap(name => [name, name + '_data'])
for (const name of files) {
  const spec = manifest.assets.find(a => a.path === name)
  assert(spec?.sha256, 'Missing publisher SHA-256: ' + name)
  const path = resolve(directory, name)
  assert.equal(statSync(path).size, spec.bytes, 'Size mismatch: ' + name)
  const hash = createHash('sha256')
  for await (const bytes of createReadStream(path)) hash.update(bytes)
  assert.equal(hash.digest('hex'), spec.sha256, 'Digest mismatch: ' + name)
}
const ortRoot = resolve(root, 'packages/decision-onnx/node_modules/onnxruntime-web')
assert.equal(JSON.parse(readFileSync(resolve(ortRoot, 'package.json'), 'utf8')).version, '1.31.1')
const dist = resolve(ortRoot, 'dist')
const server = createServer((req, res) => {
  const pathname = new URL(req.url, 'http://127.0.0.1').pathname
  if (pathname === '/') { res.end('<!doctype html><title>Jeveration graph qualification</title>'); return }
  const asset = pathname.slice('/model/'.length)
  const runtime = pathname.slice('/ort/'.length)
  const path = pathname.startsWith('/model/') && files.includes(asset)
    ? resolve(directory, asset)
    : pathname.startsWith('/ort/') && runtime === basename(runtime) && /^(ort[.-])[a-zA-Z0-9_.-]+\.(mjs|wasm)$/.test(runtime)
      ? resolve(dist, runtime) : null
  if (!path || !existsSync(path)) { res.writeHead(404).end(); return }
  res.writeHead(200, {
    'content-type': path.endsWith('.mjs') ? 'text/javascript' : path.endsWith('.wasm') ? 'application/wasm' : 'application/octet-stream',
    'content-length': statSync(path).size,
  })
  createReadStream(path).pipe(res)
})
let browser
try {
  await new Promise(ok => server.listen(0, '127.0.0.1', ok))
  const base = 'http://127.0.0.1:' + server.address().port
  browser = await chromium.launch({
    headless: false, executablePath: process.env.CHROME_PATH || '/usr/bin/chromium',
    args: ['--disable-dev-shm-usage', '--enable-unsafe-webgpu', '--ignore-gpu-blocklist',
      '--enable-features=Vulkan', '--use-angle=gl', '--window-position=-2500,-2500', '--window-size=800,600'],
  })
  const page = await browser.newPage()
  const external = [], errors = [], diagnostics = []
  await page.route('**/*', route => {
    if (route.request().url().startsWith(base + '/')) return route.continue()
    external.push(route.request().url()); return route.abort()
  })
  page.on('pageerror', error => errors.push(error.message))
  page.on('console', message => {
    if (['warning', 'error'].includes(message.type())) diagnostics.push(message.text().slice(0, 500))
  })
  await page.goto(base)
  const result = await page.evaluate(async mode => {
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' })
    if (!adapter || adapter.info.isFallbackAdapter || !adapter.info.vendor || !adapter.features.has('shader-f16'))
      throw Error('Identified hardware WebGPU with shader-f16 required')
    const ort = await import('/ort/ort.webgpu.bundle.min.mjs')
    ort.env.wasm.wasmPaths = location.origin + '/ort/'
    ort.env.wasm.numThreads = 1
    ort.env.webgpu.powerPreference = 'high-performance'
    const bytes = async name => {
      const r = await fetch('/model/' + name)
      if (!r.ok) throw Error('Asset unavailable: ' + name)
      return new Uint8Array(await r.arrayBuffer())
    }
    const sessions = []
    async function load(name) {
      const start = performance.now()
      const session = await ort.InferenceSession.create(await bytes(name), {
        executionProviders: ['webgpu'], graphOptimizationLevel: 'all',
        externalData: [{ path: name.split('/').at(-1) + '_data', data: await bytes(name + '_data') }],
      })
      sessions.push(session)
      return { session, ms: performance.now() - start }
    }
    const output = async (session, inputs, key, expected) => {
      const start = performance.now()
      let outputs
      try {
        outputs = await session.run(inputs)
        const tensor = outputs[key] ?? (key === 'hidden_out' ? outputs.hidden : undefined)
        if (!tensor || JSON.stringify(tensor.dims) !== JSON.stringify(expected)) throw Error('Unexpected output shape')
        const values = Float32Array.from(await tensor.getData())
        if (values.length !== expected.reduce((a, v) => a*v, 1) ||
            !values.every(Number.isFinite) || !values.some(v => v !== values[0])) throw Error('Invalid output')
        return { values, ms: performance.now() - start, shape: tensor.dims }
      } finally {
        for (const tensor of Object.values(outputs ?? {})) tensor.dispose()
        for (const tensor of Object.values(inputs)) tensor.dispose()
      }
    }
    const summarize = (out, first) => {
      let delta = 0, min = Infinity, max = -Infinity
      for (let i = 0; i < out.values.length; i++) {
        const v = out.values[i]; min = Math.min(min,v); max = Math.max(max,v)
        if (first) delta = Math.max(delta,Math.abs(v-first[i]))
      }
      return { shape: out.shape, ms: out.ms, delta, min, max }
    }
    const check = runs => {
      if (runs[1].delta > 1e-5 || runs[2].delta < 1e-3) throw Error('Repeatability/input sensitivity failed')
    }
    try {
      const decision = await load('decision_embed_fp16.onnx')
      const backbone = mode === 'backbone' ? await load('backbone_int8/chunk_0.onnx') : null
      const decisionRuns = [], backboneRuns = []
      let firstDecision, firstBackbone
      for (const k of [0, 0, 1]) {
        const tail = await output(decision.session, {
          state: new ort.Tensor('float32', Float32Array.from({length:128*64}, (_,i)=>Math.sin(i*.01+k)), [1,128,64]),
          t: new ort.Tensor('float32', new Float32Array([.5]), [1]),
        }, 'tail', [1,128,2560])
        decisionRuns.push(summarize(tail, firstDecision))
        firstDecision ??= tail.values
        if (backbone) {
          // Synthetic prompt embeddings followed by actual decision embeddings.
          // This does not exercise tokenization or the token embedding graph.
          const length = 160, hidden = new Float32Array(length*2560)
          for (let i=0;i<32*2560;i++) hidden[i]=Math.sin(i*.001)*.1
          hidden.set(tail.values,32*2560)
          const positions = BigInt64Array.from({length:3*length},(_,i)=>BigInt(i%length))
          const out = await output(backbone.session, {
            hidden_in: new ort.Tensor('float32', hidden, [1,length,2560]),
            position_ids: new ort.Tensor('int64', positions, [3,1,length]),
          }, 'hidden_out', [1,length,2560])
          backboneRuns.push(summarize(out, firstBackbone))
          firstBackbone ??= out.values
        }
      }
      check(decisionRuns)
      if (backbone) check(backboneRuns)
      return { adapter: {vendor: adapter.info.vendor, architecture: adapter.info.architecture,
        maxBufferSize: adapter.limits.maxBufferSize, maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize},
        decision: {loadMs: decision.ms, runs: decisionRuns},
        ...(backbone ? {backbone: {loadMs: backbone.ms, runs: backboneRuns}} : {}) }
    } finally { for (const session of sessions.reverse()) await session.release() }
  }, mode)
  assert.deepEqual(errors, [])
  assert.deepEqual(external, [])
  console.log(JSON.stringify({ ...result, mode, runtime: 'onnxruntime-web 1.31.1', external, errors, diagnostics }, null, 2))
} finally {
  await browser?.close()
  server.close()
}
