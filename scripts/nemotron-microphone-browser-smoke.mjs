// Real playground microphone UI, Chromium simulated audio device, local model assets.
// Never opens the physical microphone or sends captured audio to an external host.
import assert from 'node:assert/strict'
import { stat } from 'node:fs/promises'
import { createReadStream } from 'node:fs'
import { resolve } from 'node:path'
import { createServer } from 'vite'
import react from '@vitejs/plugin-react'
import { chromium } from 'playwright'

const [audioPath, modelDirectory, durationArg='20'] = process.argv.slice(2)
const duration=Number(durationArg)
assert.ok(audioPath && modelDirectory && Number.isFinite(duration) && duration>=5 && duration<=60)
const files=['tokenizer.json','encoder.onnx','encoder.onnx.data','decoder.onnx','decoder.onnx.data','joint.onnx.data']
for(const name of files)assert.ok((await stat(resolve(modelDirectory,name))).size>0)
const server=await createServer({
  configFile:false,server:{host:'127.0.0.1',port:0,headers:{
    'Cross-Origin-Opener-Policy':'same-origin',
    'Cross-Origin-Embedder-Policy':'require-corp',
  }},
  plugins:[react(),{name:'local-microphone-fixture',configureServer(server){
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
    server.middlewares.use('/mic-test',async(_req,res)=>{
      res.setHeader('Content-Type','text/html')
      res.end(await server.transformIndexHtml('/mic-test','<!doctype html><div id="root"></div><script type="module" src="/mic-entry.tsx"></script>'))
    })
  },resolveId(id){if(id==='/mic-entry.tsx')return resolve('mic-entry.tsx')},
  load(id){if(id===resolve('mic-entry.tsx'))return `
import React from 'react'
import { createRoot } from 'react-dom/client'
import { NemotronAsrPanel } from './apps/playground/src/components/NemotronAsrPanel'
const root=createRoot(document.getElementById('root'))
root.render(<NemotronAsrPanel assets={{modelRoot:location.origin+'/local-model',jointModelUrl:location.origin+'/joint-argmax.onnx'}} />)
window.unmountMicPanel=()=>root.unmount()
`
  }}],
})
let browser
try{
  await server.listen()
  const origin='http://127.0.0.1:'+server.httpServer.address().port
  browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||'/usr/bin/chromium',args:[
    '--enable-unsafe-webgpu','--enable-features=Vulkan','--use-angle=vulkan','--enable-webgpu-developer-features',
    '--use-fake-device-for-media-stream','--use-fake-ui-for-media-stream','--use-file-for-fake-audio-capture='+resolve(audioPath),
  ]})
  const context=await browser.newContext({permissions:['microphone']})
  const external=[],errors=[]
  await context.route('**/*',route=>{
    if(route.request().url().startsWith(origin+'/'))return route.continue()
    external.push(route.request().url());console.log('Blocked external request',route.request().url());return route.abort()
  })
  const page=await context.newPage()
  page.on('pageerror',e=>errors.push(String(e)))
  page.on('console',m=>{if(m.type()==='error')console.log('CONSOLE',m.text())})
  await page.addInitScript(()=>{
    const original=navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices)
    window.micStreams=[]
    navigator.mediaDevices.getUserMedia=async(...args)=>{
      const stream=await original(...args)
      window.micStreams.push(stream)
      return stream
    }
    // Count actual worker requests and responses, without intercepting their data.
    window.micQueue={sent:0,completed:0,peak:0,flushes:0,samples:0,errors:0,disposals:0,disposed:0}
    const post=Worker.prototype.postMessage
    const pending=new Map()
    Worker.prototype.postMessage=function(message,...rest){
      if(message?.type==='pushAudio'||message?.type==='dispose'){
        if(!pending.has(this)){
          const ids=new Map();pending.set(this,ids)
          this.addEventListener('message',({data})=>{
            if(data?.type!=='result'&&data?.type!=='error')return
            const type=ids.get(data.id)
            if(!type)return
            ids.delete(data.id)
            if(data.type==='error')window.micQueue.errors++
            if(type==='pushAudio')window.micQueue.completed++
            if(type==='dispose'&&data.type==='result')window.micQueue.disposed++
          })
        }
        pending.get(this).set(message.id,message.type)
        if(message.type==='pushAudio'){
          window.micQueue.sent++
          window.micQueue.samples+=message.samples.byteLength/4
          if(message.flush)window.micQueue.flushes++
          window.micQueue.peak=Math.max(window.micQueue.peak,window.micQueue.sent-window.micQueue.completed)
        }else window.micQueue.disposals++
      }
      return post.call(this,message,...rest)
    }
  })
  await page.goto(origin+'/mic-test')
  const adapter=await page.evaluate(async()=>{
    const a=await navigator.gpu?.requestAdapter({powerPreference:'high-performance'})
    if(!a||!a.info.vendor||a.info.isFallbackAdapter||/google|swiftshader|llvmpipe/i.test(a.info.vendor+' '+a.info.description))throw new Error('Hardware WebGPU unavailable')
    return {vendor:a.info.vendor,description:a.info.description}
  })
  console.log('ADAPTER',JSON.stringify(adapter))
  await page.getByLabel('ASR backend').selectOption('webgpu')
  await page.getByLabel('ASR language').selectOption('0')
  await page.getByRole('button',{name:'Load ONNX model'}).click()
  await page.getByText('Nemotron loaded. Choose an audio file or record from microphone.').or(page.getByRole('alert')).first().waitFor({timeout:60000})
  assert.equal(await page.getByRole('alert').count(),0,await page.getByRole('alert').allTextContents().then(a=>a.join('; ')))
  let previousSamples=0
  for(const seconds of [duration,6]){
    await page.getByRole('button',{name:'Record microphone'}).click()
    await page.getByText('Listening — live local transcription').waitFor({timeout:10000})
    const start=Date.now()
    await page.waitForTimeout(seconds*1000)
    await page.getByRole('button',{name:'Stop & finalize'}).click()
    await page.getByText('Microphone transcription complete').waitFor({timeout:30000})
    const text=await page.getByLabel('Transcript',{exact:true}).textContent()
    const result=await page.evaluate(()=>({queue:{...window.micQueue},tracks:window.micStreams.flatMap(s=>s.getTracks().map(t=>t.readyState))}))
    console.log(JSON.stringify({seconds,elapsedMs:Date.now()-start,text,...result}))
    assert.match(text,/quilter/i)
    assert.ok(result.tracks.every(s=>s==='ended'),'microphone track still live')
    assert.equal(result.queue.sent,result.queue.completed,'pending audio requests after stop')
    assert.equal(result.queue.errors,0,'audio worker errors')
    const capturedSamples=result.queue.samples-previousSamples
    previousSamples=result.queue.samples
    assert.ok(Math.abs(capturedSamples/16000-seconds)<1,'captured PCM duration mismatch')
    console.log('CAPTURED_SAMPLES',capturedSamples)

    assert.equal(await page.getByRole('alert').count(),0)
  }
  // Active capture must also stop on unmount, without waiting for a UI stop.
  await page.getByRole('button',{name:'Record microphone'}).click()
  await page.getByText('Listening — live local transcription').waitFor({timeout:10000})
  await page.waitForTimeout(2000)
  await page.evaluate(()=>window.unmountMicPanel())
  await page.waitForFunction(()=>window.micQueue.disposed===1&&window.micStreams.flatMap(s=>s.getTracks()).every(t=>t.readyState==='ended'),{},{timeout:15000})
  const final=await page.evaluate(()=>({queue:{...window.micQueue},tracks:window.micStreams.flatMap(s=>s.getTracks().map(t=>t.readyState))}))
  console.log('UNMOUNT',JSON.stringify(final))
  assert.equal(final.queue.errors,0)
  assert.equal(final.queue.disposals,1)
  assert.equal(final.queue.sent,final.queue.completed)
  assert.equal(final.queue.flushes,2)

  assert.deepEqual(errors,[])
  assert.deepEqual(external,[])
  console.log('Simulated microphone, repeated start/stop, final flush, local inference and track cleanup passed')
}finally{await browser?.close();await server.close()}
