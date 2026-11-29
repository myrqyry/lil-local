#!/usr/bin/env node
/** Real browser worker lifecycle, no model download or inference required. */
import { createServer } from 'vite'
import { chromium } from 'playwright'
import { resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import assert from 'node:assert/strict'

const root=fileURLToPath(new URL('../',import.meta.url))
const server=await createServer({
  root:resolve(root,'apps/playground'),
  server:{host:'127.0.0.1',port:0,fs:{allow:[root]}},
  configFile:false,
})
let browser
try {
  await server.listen()
  const base='http://127.0.0.1:'+server.httpServer.address().port
  browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_PATH||'/usr/bin/chromium',args:['--disable-dev-shm-usage']})
  const context=await browser.newContext({serviceWorkers:'block'})
  const external=[]
  await context.route('**/*',route=>{
    if(new URL(route.request().url()).origin===base)return route.continue()
    external.push(route.request().url());return route.abort()
  })
  const page=await context.newPage()
  await page.goto(base+'/src/main.ts',{waitUntil:'domcontentloaded'})
  const results=await page.evaluate(async url=>{
    const {LiteRtLmWorkerClient}=await import(url)
    const actual=new LiteRtLmWorkerClient()
    let invalidLoadRejected=false
    try{
      // Existing exact web-checkpoint admission rejection happens before SDK/model load.
      await actual.load('gemma-4-E2B-it-web.litertlm',{visionBackend:'gpu'})
    }catch(error){invalidLoadRejected=String(error).includes('text-only')}
    if(!invalidLoadRejected)throw Error('Expected real worker admission error')
    const begin=performance.now()
    const first=actual.disposeAsync(),second=actual.disposeAsync()
    if(first!==second)throw Error('Disposal promise not shared')
    const acknowledged=await first,ackMs=Math.round(performance.now()-begin)
    const rejected=await actual.generate('test',()=>{}).then(()=>false,()=>true)
    if(!rejected)throw Error('Disposed client accepted generation')
    const blobUrl=URL.createObjectURL(new Blob(['self.onmessage=()=>{}'],{type:'text/javascript'}))
    try{
      const stalled=new LiteRtLmWorkerClient(()=>new Worker(blobUrl))
      const start=performance.now()
      const forced=await stalled.disposeAsync(),forcedMs=Math.round(performance.now()-start)
      return {invalidLoadRejected,acknowledged,ackMs,forced,forcedMs}
    }finally{URL.revokeObjectURL(blobUrl)}
  },'/@fs'+resolve(root,'packages/text-gen/src/worker/client.ts'))
  assert.deepEqual(results.acknowledged,{kind:'acknowledged'})
  assert.deepEqual(results.forced,{kind:'forced',reason:'timeout'})
  assert.ok(results.forcedMs>=950)
  assert.deepEqual(external,[])
  console.log('PASS real worker termination protocol (no model loaded)',JSON.stringify(results))
}finally{
  await browser?.close()
  await server.close()
}
