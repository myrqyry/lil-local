// Opt-in hardware qualification, not a CI gate or a production adapter.
// Usage: node scripts/unlimited-svg-encoder-browser-smoke.mjs MODEL_DIR INPUT_PNG
import assert from 'node:assert/strict'
import { createServer } from 'node:http'
import { createReadStream } from 'node:fs'
import { stat } from 'node:fs/promises'
import { resolve, basename, dirname } from 'node:path'
import { createRequire } from 'node:module'
import { chromium } from 'playwright'

const [modelDir, input] = process.argv.slice(2)
assert.ok(modelDir && input, 'Provide a verified model directory and PNG fixture')
const require = createRequire(new URL('../packages/nemotron-asr/package.json', import.meta.url))
const ortDir = dirname(require.resolve('onnxruntime-web/webgpu'))
const assets = new Map([
  ['/encoder.onnx', resolve(modelDir, 'encoder/encoder_fp16.onnx')],
  ['/encoder.onnx.data', resolve(modelDir, 'encoder/encoder_fp16.onnx.data')],
  ['/input.png', resolve(input)],
])
for (const path of assets.values()) assert.ok((await stat(path)).size > 0)
const code = `
import * as ort from '/ort/ort.webgpu.min.mjs'
ort.env.wasm.numThreads = 1
ort.env.wasm.proxy = false
ort.env.webgpu.powerPreference = 'high-performance'
window.run = async () => {
  const adapter = await navigator.gpu?.requestAdapter({powerPreference:'high-performance'})
  if (!adapter || adapter.info.isFallbackAdapter || !adapter.info.vendor ||
      /google|swiftshader|llvmpipe/i.test(adapter.info.vendor+' '+adapter.info.description)) {
    throw new Error('Hardware WebGPU unavailable')
  }
  console.log('ADAPTER', adapter.info.vendor, adapter.info.architecture, adapter.info.device)
  const image = await createImageBitmap(await (await fetch('/input.png')).blob())
  const canvas = new OffscreenCanvas(2048, 2048), ctx = canvas.getContext('2d')
  // Only square, opaque fixtures are qualified by this probe; no claims about arbitrary preprocessing.
  if (image.width !== 2048 || image.height !== 2048) { image.close(); throw new Error('Expected 2048 square fixture') }
  ctx.fillStyle = 'white'; ctx.fillRect(0,0,2048,2048)
  ctx.drawImage(image,0,0); image.close()
  const n=2048*2048, rgba=ctx.getImageData(0,0,2048,2048).data, pixels=new Float32Array(n*3)
  for(let i=0;i<n;i++)for(let j=0;j<3;j++)pixels[i+n*j]=rgba[4*i+j]/127.5-1
  let session, tensor, outputs
  try {
    const t0 = performance.now()
    session = await ort.InferenceSession.create('/encoder.onnx', {
      executionProviders:['webgpu'], graphOptimizationLevel:'all',
      externalData:[{path:'encoder_fp16.onnx.data', data:location.origin+'/encoder.onnx.data'}],
    })
    console.log('ENCODER LOADED', performance.now()-t0)
    tensor = new ort.Tensor('float32',pixels,[1,3,2048,2048])
    const t1 = performance.now()
    outputs = await session.run({pixel_values:tensor})
    const result = outputs.image_embeds, values = result.data
    if (result.dims.join(',') !== '1057,1280' || !values.every(Number.isFinite) ||
        !values.some(x=>x!==0)) throw new Error('Invalid or all-zero image embeddings')
    return {shape:result.dims, inferenceMs:performance.now()-t1}
  } finally {
    tensor?.dispose()
    if(outputs)for(const value of Object.values(outputs))value.dispose()
    if(session)await session.release()
    console.log('ENCODER RELEASED')
  }
}
`
const server=createServer(async(req,res)=>{
  try {
    const path=new URL(req.url,'http://localhost').pathname
    res.setHeader('Cross-Origin-Opener-Policy','same-origin')
    res.setHeader('Cross-Origin-Embedder-Policy','require-corp')
    if(path==='/'){res.setHeader('Content-Type','text/html');res.end('<script type="module" src="/probe.mjs"></script>');return}
    if(path==='/probe.mjs'){res.setHeader('Content-Type','text/javascript');res.end(code);return}
    const file=assets.get(path) ?? (path.startsWith('/ort/') ? resolve(ortDir,basename(path)) : null)
    if(!file)throw new Error('Unknown asset')
    res.setHeader('Content-Length',(await stat(file)).size)
    res.setHeader('Content-Type',file.endsWith('.mjs')?'text/javascript':file.endsWith('.wasm')?'application/wasm':'application/octet-stream')
    const stream=createReadStream(file);stream.on('error',()=>res.destroy());stream.pipe(res)
  }catch{res.statusCode=404;res.end()}
})
let browser
try{
  await new Promise((r,reject)=>{server.once('error',reject);server.listen(0,'127.0.0.1',r)})
  const origin='http://127.0.0.1:'+server.address().port
  browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||'/usr/bin/chromium',args:[
    '--enable-unsafe-webgpu','--enable-features=Vulkan','--use-angle=vulkan','--enable-webgpu-developer-features',
  ]})
  const context=await browser.newContext(), external=[], errors=[]
  await context.route('**/*',route=>{
    if(route.request().url().startsWith(origin+'/'))return route.continue()
    external.push(route.request().url());return route.abort()
  })
  const page=await context.newPage()
  page.on('console',m=>{console.log(m.type(),m.text().slice(0,1200));if(m.type()==='error'||/out of device memory|vkAllocateMemory|WebGPU validation error/i.test(m.text()))errors.push(m.text())})
  page.on('pageerror',e=>errors.push(String(e)))
  await page.goto(origin)
  await page.waitForFunction(()=>typeof window.run==='function')
  const result=await page.evaluate(()=>window.run())
  assert.equal(errors.length,0,errors[0])
  assert.equal(external.length,0,'Unexpected external request')
  console.log('ENCODER PASS',JSON.stringify(result))
}finally{await browser?.close();server.close()}
