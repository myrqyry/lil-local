// Real local-model transcript comparison. Model assets must already be staged.
import assert from 'node:assert/strict'
import { readFile, stat } from 'node:fs/promises'
import { createReadStream } from 'node:fs'
import { resolve } from 'node:path'
import { createServer } from 'vite'
import { chromium } from 'playwright'

const [wasmPath, audioPath, modelDirectory, backend='wasm', expectedText, languageArg='101', streamArg] = process.argv.slice(2)
assert.ok(wasmPath && audioPath && modelDirectory && expectedText, 'provide WASM, audio, local model directory, backend, expected transcript')
assert.ok(['wasm','webgpu'].includes(backend))
const includeStreaming=streamArg==='stream'
assert.ok(streamArg===undefined||includeStreaming,'optional final argument must be stream')
const languageId=Number(languageArg)
assert.ok(Number.isInteger(languageId)&&languageId>=0&&languageId<128,'invalid prompt ID')
const files = ['tokenizer.json','encoder.onnx','encoder.onnx.data','decoder.onnx','decoder.onnx.data','joint.onnx.data']
for(const name of files) assert.ok((await stat(resolve(modelDirectory,name))).size>0)
const wasm = Array.from(await readFile(wasmPath))
const audio = Array.from(await readFile(audioPath))
const server=await createServer({
  configFile:false,
  server:{host:'127.0.0.1',port:0,headers:{
    'Cross-Origin-Opener-Policy':'same-origin',
    'Cross-Origin-Embedder-Policy':'require-corp',
  }},
  plugins:[{name:'local-asr-test',configureServer(server){
    server.middlewares.use('/portable-asr-test',(_req,res)=>{
      res.setHeader('Content-Type','text/html')
      res.end('<!doctype html><title>Local ASR test</title>')
    })
    server.middlewares.use('/local-model',async(req,res)=>{
      const name=req.url.split('?')[0].slice(1)
      if(!files.includes(name)){res.statusCode=404;res.end();return}
      const file=resolve(modelDirectory,name)
      res.setHeader('Content-Length',(await stat(file)).size)
      res.setHeader('Content-Type','application/octet-stream')
      createReadStream(file).pipe(res)
    })
    server.middlewares.use('/joint-argmax.onnx',(_req,res)=>{
      res.setHeader('Content-Type','application/octet-stream')
      createReadStream(resolve('apps/playground/public/nemotron-web/joint-argmax.onnx')).pipe(res)
    })
  }}],
})
let browser
try {
  await server.listen()
  const origin='http://127.0.0.1:'+server.httpServer.address().port
  browser=await chromium.launch({
    headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,
    args:backend==='webgpu'?['--enable-unsafe-webgpu','--enable-features=Vulkan','--use-angle=vulkan','--enable-webgpu-developer-features']:[],
  })
  const page=await browser.newPage()
  const errors=[], external=[]
  page.on('pageerror',e=>errors.push(String(e)))
  page.on('console',m=>{if(m.text().startsWith('ASR '))console.log(m.text())})
  await page.route('**/*',route=>{
    if(route.request().url().startsWith(origin+'/'))return route.continue()
    external.push(route.request().url());return route.abort()
  })
  await page.goto(origin+'/portable-asr-test')
  const adapterInfo=backend==='webgpu'?await page.evaluate(async()=>{
    const adapter=await navigator.gpu?.requestAdapter({powerPreference:'high-performance'})
    if(!adapter)throw new Error('WebGPU adapter unavailable')
    const {vendor,architecture,device,description,isFallbackAdapter}=adapter.info
    if(!vendor||vendor==='google'||isFallbackAdapter||/swiftshader|llvmpipe|software/i.test(architecture+' '+description))
      throw new Error('Hardware WebGPU adapter not verified')
    const gpu=await adapter.requestDevice()
    gpu.destroy()
    return {vendor,architecture,device,description,isFallbackAdapter}
  }):null
  console.log('ADAPTER',JSON.stringify(adapterInfo))
  const result=await page.evaluate(async({wasm,audio,backend,origin,fileName,languageId,includeStreaming})=>{
    const {NemotronClient,decodeAudioFile,logMelSpectrogram,CHUNK_SAMPLES}=await import('/packages/nemotron-asr/src/index.ts')
    const file=new File([new Uint8Array(audio)],fileName)
    const client=new NemotronClient({assets:{modelRoot:origin+'/local-model',jointModelUrl:origin+'/joint-argmax.onnx'}})
    try {
      const start=performance.now()
      await client.load(s=>console.log('ASR '+s),backend)
      const loadMs=performance.now()-start
      const results=[]
      for(const mode of ['web-audio','symphonia']){
        const t=performance.now()
        const pcm=await decodeAudioFile(file,mode==='symphonia'?{moduleBytes:new Uint8Array(wasm)}:undefined)
        const mel=logMelSpectrogram(pcm,Math.ceil(pcm.length/CHUNK_SAMPLES)*CHUNK_SAMPLES)
        const decodeMs=performance.now()-t
        const inference=performance.now()
        const text=await client.transcribe(mel,languageId,progress=>console.log('ASR '+mode+' chunk '+progress.chunk+'/'+progress.totalChunks))
        results.push({mode,samples:pcm.length,decodeAndMelMs:decodeMs,inferenceMs:performance.now()-inference,text})
      }
      if(includeStreaming){
        const pcm=await decodeAudioFile(file,{moduleBytes:new Uint8Array(wasm)})
        const inference=performance.now()
        client.startStream(languageId)
        let progress
        let chunks=0
        for(let i=0;i<pcm.length;i+=320){
          progress=await client.pushAudio(pcm.subarray(i,i+320))
          if(progress.chunks){chunks+=progress.chunks;console.log('ASR stream chunks '+chunks)}
        }
        console.log('ASR flushing stream')
        progress=await client.pushAudio(new Float32Array(),true)
        console.log('ASR stream flush complete')
        chunks+=progress.chunks
        results.push({mode:'stream',samples:pcm.length,chunks,inferenceMs:performance.now()-inference,text:progress.text})
      }
      console.log('ASR completed '+JSON.stringify(results))
      return {backend,languageId,loadMs,results}
    } finally {
      console.log('ASR disposing model')
      await client.dispose()
      console.log('ASR disposal complete')
    }
  },{wasm,audio,backend,origin,fileName:audioPath.split('/').pop(),languageId,includeStreaming})
  console.log(JSON.stringify({...result,adapterInfo},null,2))
  assert.deepEqual(errors,[])
  assert.deepEqual(external,[])
  function words(text) { return text.toLowerCase().replace(/[^a-z0-9 ]/g,'').trim().split(/ +/).filter(Boolean) }
  function wordErrorRate(expected, actual) {
    const a=words(expected), b=words(actual)
    let row=Array.from({length:b.length+1},(_,i)=>i)
    for(let i=1;i<=a.length;i++){
      const next=[i]
      for(let j=1;j<=b.length;j++)next[j]=Math.min(row[j]+1,next[j-1]+1,row[j-1]+Number(a[i-1]!==b[j-1]))
      row=next
    }
    return row[b.length]/a.length
  }
  const parity=result.results.every(r=>r.text===result.results[0].text)
  const accuracy=result.results.map(r=>({mode:r.mode,wer:wordErrorRate(expectedText,r.text)}))
  console.log(JSON.stringify({expectedText,parity,accuracy}))
  assert.ok(result.results.every(r=>r.text.trim()),'empty transcript')
  assert.ok(parity,'transcript parity')
  if(accuracy.some(r=>r.wer>0.25)) {
    console.error('Recognition quality failed: WER exceeds 25%; decoder parity passed')
    process.exitCode=2
  }
}finally{await browser?.close();await server.close()}
