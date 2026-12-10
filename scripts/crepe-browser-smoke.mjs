import assert from 'node:assert/strict'
import { preview } from 'vite'
import { chromium } from 'playwright'
import { resolve } from 'node:path'
import { readFile, writeFile } from 'node:fs/promises'
import { createHash } from 'node:crypto'
const modelPath=process.argv[2]
assert.ok(modelPath,'provide the actual local CREPE TFLite weights')
const server=await preview({root:resolve('apps/playground'),configFile:false,preview:{host:'127.0.0.1',port:0,strictPort:true}})
let browser
try{
 const origin='http://127.0.0.1:'+server.httpServer.address().port
 browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||'/usr/bin/chromium',args:['--disable-dev-shm-usage']})
 const page=await browser.newPage({acceptDownloads:true})
 await page.addInitScript(()=>{
  globalThis.__receiptAdapterQueries=0
  if(navigator.gpu) {
   const original=navigator.gpu.requestAdapter.bind(navigator.gpu)
   navigator.gpu.requestAdapter=(...args)=>{globalThis.__receiptAdapterQueries++;return original(...args)}
  }
 })
 const direct=process.env.CREPE_DIRECT==='1'
 if(direct)await page.addInitScript(()=>{globalThis.Worker=undefined})
 const admissionFixture=process.env.CREPE_ADMISSION==='1'
 if(admissionFixture){
  // Real browser Worker + production worker client; only the old Gemma
  // worker's model execution is replaced by a controllable protocol fixture.
  await page.addInitScript(()=>{
   const NativeWorker=Worker
   globalThis.__retirement={posted:false,terminated:false}
   globalThis.Worker=new Proxy(NativeWorker,{construct(target,args){
    const worker=Reflect.construct(target,args)
    if(String(args[0]).includes('litertlm.worker-')){
     const post=worker.postMessage.bind(worker),terminate=worker.terminate.bind(worker)
     globalThis.__retirement.ack=()=>post({type:'fixture-ack'})
     worker.postMessage=(message,...rest)=>{
      if(message.type==='dispose')globalThis.__retirement.posted=true
      return post(message,...rest)
     }
     worker.terminate=()=>{globalThis.__retirement.terminated=true;terminate()}
    }
    return worker
   }})
  })
  await page.route('**/litertlm.worker-*.js',route=>route.fulfill({
   contentType:'text/javascript',
   body:"self.onmessage=({data})=>{if(data.type==='load')self.postMessage({type:'ready'});if(data.type==='fixture-ack')self.postMessage({type:'disposed'});}",
  }))
 }
 const errors=[]
 page.on('pageerror',e=>errors.push(e.message))
 page.on('console',m=>{if(m.type()==='error')console.log('CONSOLE',m.text().slice(0,300))})
 let requests=0
 await page.route('https://cdn.jsdelivr.net/npm/@litertjs/core@2.6.0/wasm/*',async route=>{
   const file=new URL(route.request().url()).pathname.split('/').pop()
   assert.match(file,/^litert_wasm_[a-z_]+\.(js|wasm)$/)
   await route.fulfill({path:resolve('node_modules/@litertjs/core/wasm',file),contentType:file.endsWith('.wasm')?'application/wasm':'text/javascript',headers:{'Access-Control-Allow-Origin':'*'}})
 })
 await page.route('**/crepe_full_fp16.tflite',async route=>{
   if(admissionFixture)assert.equal(await page.evaluate(()=>globalThis.__retirement.terminated),true,'new model request must follow worker retirement')
   requests++
   await route.fulfill({path:modelPath,contentType:'application/octet-stream',headers:{'Access-Control-Allow-Origin':'*'}})
 })
 await page.goto(origin)
 if(admissionFixture){
  assert.equal(await page.evaluate(()=>globalThis.__receiptAdapterQueries),0)
  await page.getByRole('searchbox',{name:'Search models'}).fill('gemma 4')
  await page.getByRole('button',{name:'Open Gemma 4 E2B · Web',exact:true}).click()
  // Only the Gemma admission precheck uses this fixture adapter.
  await page.evaluate(()=>{
   globalThis.__gpuOwnDescriptor=Object.getOwnPropertyDescriptor(navigator,'gpu')
   Object.defineProperty(navigator,'gpu',{configurable:true,value:{requestAdapter:async()=>({})}})
  })
  await page.getByRole('button',{name:'Load Gemma locally'}).click()
  await page.getByRole('button',{name:'Generate with Gemma locally'}).waitFor()
  await page.waitForFunction(()=>!document.querySelector('[aria-label="Generate with Gemma locally"]').disabled)
  await page.evaluate(()=>{
   if(globalThis.__gpuOwnDescriptor)Object.defineProperty(navigator,'gpu',globalThis.__gpuOwnDescriptor)
   else delete navigator.gpu
  })
 }
 await page.getByRole('searchbox',{name:'Search models'}).fill('CREPE')
 await page.getByRole('button',{name:/CREPE.*Select to inspect details/}).click()
 await page.getByLabel('Test backend').selectOption('wasm')
 assert.equal(await page.evaluate(()=>globalThis.__receiptAdapterQueries),0,'catalog selection must not probe GPU')
 console.log('CREPE_SELECTED')
 if(admissionFixture){
  await page.waitForFunction(()=>globalThis.__retirement.posted)
  assert.equal(await page.evaluate(()=>globalThis.__retirement.terminated),false)
 }
 await page.getByRole('button',{name:/^(Download|Load) CREPE/}).click()
 if(admissionFixture){
  assert.equal(await page.evaluate(()=>globalThis.__retirement.terminated),false,'fixture must still be awaiting acknowledgement')
  assert.equal(requests,0)
  await page.evaluate(()=>globalThis.__retirement.ack())
  await page.waitForFunction(()=>globalThis.__retirement.terminated)
  console.log('WORKSPACE_ADMISSION_PASS: new explicit load waited for previous worker termination')
 }
 await page.getByRole('button',{name:/Run Inference · WASM/}).waitFor({timeout:120000})
 console.log('CREPE_LOADED')
 const samples=16000*.3
 const wav=Buffer.alloc(44+samples*2)
 wav.write('RIFF',0);wav.writeUInt32LE(wav.length-8,4);wav.write('WAVEfmt ',8);wav.writeUInt32LE(16,16)
 wav.writeUInt16LE(1,20);wav.writeUInt16LE(1,22);wav.writeUInt32LE(16000,24);wav.writeUInt32LE(32000,28);wav.writeUInt16LE(2,32);wav.writeUInt16LE(16,34)
 wav.write('data',36);wav.writeUInt32LE(samples*2,40)
 for(let i=0;i<samples;i++)wav.writeInt16LE(i<1600||i>=3200?0:Math.round(10000*Math.sin(i*2*Math.PI*440/16000)),44+2*i)
 await page.locator('#model-tool input[type=file]').setInputFiles({name:'pitch.wav',mimeType:'audio/wav',buffer:wav})
 await page.getByText('0.30 s · 16 kHz mono').waitFor()
 await page.getByRole('button',{name:/Run Inference · WASM/}).click()
 await page.getByTestId('pitch-summary').waitFor({timeout:180000})
 console.log('SUMMARY',await page.getByTestId('pitch-summary').textContent())
 assert.match(await page.getByTestId('pitch-summary').textContent(),/30 frames/)
 const pending=page.waitForEvent('download')
 await page.getByRole('button',{name:'Export pitch CSV'}).click()
 const download=await pending
 const csv=await readFile(await download.path(),'utf8')
 const rows=csv.trim().split('\n').slice(1).map(line=>line.split(','))
 assert.equal(rows.length,30)
 assert.equal(rows[0][1],'');assert.equal(rows[29][1],'')
 assert.ok(rows.slice(12,18).every(r=>Math.abs(Number(r[1])-440)<12),JSON.stringify(rows))
 const pendingReceipt=page.waitForEvent('download')
 await page.getByRole('button',{name:'Download unified session proof JSON'}).click()
 const receipt=JSON.parse(await readFile(await (await pendingReceipt).path(),'utf8'))
 assert.equal(receipt.schemaVersion,2)
 assert.equal(receipt.substrateId,'litertjs')
 assert.equal(receipt.resolvedBackend,'wasm')
 assert.equal(receipt.litertProof.executionContext,direct?'direct':'worker')
 assert.ok(receipt.environment.userAgent)
 assert.equal(receipt.environment.wasm.simd,true)
 assert.ok(receipt.timings.inferenceMs>=0)
 // CREPE skips zero-variance windows; the contour contains 30 frames but
 // only 17 overlap the non-silent portion of this fixed waveform.
 assert.equal(receipt.litertProof.inferenceEvents.length,17)
 const actualModel=await readFile(modelPath)
 const digest=createHash('sha256').update(actualModel).digest('hex')
 const asset=receipt.assetProvenance.find(a=>a.path.endsWith('crepe_full_fp16.tflite'))
 assert.equal(asset.sha256,digest)
 assert.equal(asset.bytes,actualModel.length)
 assert.equal(asset.evidence,'observed-digest')
 console.log('CREPE_RECEIPT_PASS',JSON.stringify({schemaVersion:receipt.schemaVersion,backend:receipt.resolvedBackend,environment:receipt.environment,asset,events:receipt.litertProof.inferenceEvents.length}))
 if(process.env.CREPE_RELOAD==='1'){
  await page.getByRole('button',{name:'Unload model',exact:true}).click()
  await page.getByRole('button',{name:/^Load CREPE/}).click()
  await page.getByRole('button',{name:/Run Inference · WASM/}).waitFor({timeout:30000})
  await page.locator('#model-tool input[type=file]').setInputFiles({name:'pitch.wav',mimeType:'audio/wav',buffer:wav})
  await page.getByText('0.30 s · 16 kHz mono').waitFor()
  await page.getByRole('button',{name:/Run Inference · WASM/}).click()
  await page.getByTestId('pitch-summary').waitFor({timeout:30000})
  assert.equal(requests,1,'reload should reuse the model-library cache')
  console.log('CREPE_RELOAD_PASS',direct?'direct':'worker')
 }
 if(process.env.CREPE_RESPONSIVENESS==='1'){
  const sampleCount=160000
  const longWav=Buffer.alloc(44+sampleCount*2)
  wav.copy(longWav,0,0,44)
  longWav.writeUInt32LE(longWav.length-8,4)
  longWav.writeUInt32LE(sampleCount*2,40)
  for(let i=0;i<sampleCount;i++)longWav.writeInt16LE(Math.round(10000*Math.sin(i*2*Math.PI*440/16000)),44+2*i)
  await page.locator('#model-tool input[type=file]').setInputFiles({name:'long-pitch.wav',mimeType:'audio/wav',buffer:longWav})
  await page.getByText('10.00 s · 16 kHz mono').waitFor()
  await page.evaluate(()=>{
   const state=globalThis.__frameProbe={running:true,intervals:[],start:performance.now()}
   let previous
   const tick=now=>{
    if(!state.running)return
    if(previous!==undefined)state.intervals.push(now-previous)
    previous=now;requestAnimationFrame(tick)
   }
   requestAnimationFrame(tick)
  })
  await page.getByRole('button',{name:/Run Inference · WASM/}).click()
  await page.getByTestId('pitch-summary').filter({hasText:'1000 frames'}).waitFor({timeout:180000})
  const metrics=await page.evaluate(()=>{
   const s=globalThis.__frameProbe;s.running=false
   const sorted=[...s.intervals].sort((a,b)=>a-b)
   return {wallMs:performance.now()-s.start,frames:sorted.length,maxMs:sorted.at(-1),p95Ms:sorted[Math.floor(sorted.length*.95)]}
  })
  console.log('CREPE_WORKER_RESPONSIVENESS',JSON.stringify(metrics))
  assert.ok(metrics.frames>5,'expected animation frames during native inference')
  const longReceiptEvent=page.waitForEvent('download')
  await page.getByRole('button',{name:'Download unified session proof JSON'}).click()
  const longReceipt=JSON.parse(await readFile(await (await longReceiptEvent).path(),'utf8'))
  assert.equal(longReceipt.litertProof.executionContext,'worker')
  assert.equal(longReceipt.litertProof.telemetryPossiblyTruncated,true)
  assert.ok(metrics.maxMs<50,'Main-thread rAF gap exceeded 50 ms: '+JSON.stringify(metrics))
 }
 assert.deepEqual(errors,[])
 assert.ok(requests>0)
 if(process.env.CREPE_EVIDENCE){await writeFile(process.env.CREPE_EVIDENCE+'/browser-contour.csv',csv);await page.screenshot({path:process.env.CREPE_EVIDENCE+'/browser-contour.png',fullPage:true})}
 console.log('CREPE_REAL_BROWSER_PASS',JSON.stringify({frames:rows.length,medianHz:rows[15][1],requests,backend:'wasm'}))
}finally{await browser?.close();await new Promise(r=>server.httpServer.close(r))}
