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
   requests++
   await route.fulfill({path:modelPath,contentType:'application/octet-stream',headers:{'Access-Control-Allow-Origin':'*'}})
 })
 await page.goto(origin)
 await page.getByRole('searchbox',{name:'Search models'}).fill('CREPE')
 await page.getByRole('button',{name:/CREPE.*Select to inspect details/}).click()
 await page.getByLabel('Test backend').selectOption('wasm')
 assert.equal(await page.evaluate(()=>globalThis.__receiptAdapterQueries),0,'catalog selection must not probe GPU')
 console.log('CREPE_SELECTED')
 await page.getByRole('button',{name:/^(Download|Load) CREPE/}).click()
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
 assert.deepEqual(errors,[])
 assert.ok(requests>0)
 if(process.env.CREPE_EVIDENCE){await writeFile(process.env.CREPE_EVIDENCE+'/browser-contour.csv',csv);await page.screenshot({path:process.env.CREPE_EVIDENCE+'/browser-contour.png',fullPage:true})}
 console.log('CREPE_REAL_BROWSER_PASS',JSON.stringify({frames:rows.length,medianHz:rows[15][1],requests,backend:'wasm'}))
}finally{await browser?.close();await new Promise(r=>server.httpServer.close(r))}
