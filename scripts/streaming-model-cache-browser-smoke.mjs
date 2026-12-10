#!/usr/bin/env node
/** Exercise native Cache Storage with the production streaming model resolver. */
import {createServer} from 'vite'
import {chromium} from 'playwright'
import {resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'

const root=fileURLToPath(new URL('../',import.meta.url))
const fixture=Buffer.alloc(2*1024*1024+13)
for(let i=0;i<fixture.length;i++)fixture[i]=i%251
const sha256=createHash('sha256').update(fixture).digest('hex')
let downloads=0
const server=await createServer({
 root:resolve(root,'apps/playground'),
 server:{host:'127.0.0.1',port:0,fs:{allow:[root]}},
 configFile:false,
 plugins:[{name:'cache-smoke',configureServer(s){
  s.middlewares.use((req,res,next)=>{
   if(req.url==='/cache-smoke.html'){res.setHeader('Content-Type','text/html');res.end('<!doctype html><title>Cache smoke</title>');return}
   if(req.url!=='/fixture.bin'&&req.url!=='/corrupt.bin')return next()
   downloads++
   const bytes=req.url==='/fixture.bin'?fixture:Buffer.alloc(fixture.length)
   res.setHeader('Content-Type','application/octet-stream')
   res.setHeader('Content-Length',bytes.length)
   let offset=0
   const send=()=>{
    while(offset<bytes.length){
     const end=Math.min(offset+32749,bytes.length)
     const ready=res.write(bytes.subarray(offset,end));offset=end
     if(!ready){res.once('drain',send);return}
    }
    res.end()
   }
   send()
  })
 }}],
})
let browser
try{
 await server.listen()
 const base='http://127.0.0.1:'+server.httpServer.address().port
 browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_PATH||'/usr/bin/chromium',args:['--disable-dev-shm-usage']})
 const context=await browser.newContext({serviceWorkers:'block'})
 const page=await context.newPage()
 await page.goto(base+'/cache-smoke.html')
 const load=async()=>page.evaluate(async({base,sha256,size})=>{
  const {openVerifiedModelStream,listStoredModels}=await import('/src/modelStorage.ts')
  const manifest={modelId:'cache-smoke',name:'Cache smoke',version:'1',capabilities:['text-generation'],backends:{wasm:true},memory:{downloadBytes:size,residentBytes:size},assets:[{id:'model',path:'fixture.bin',bytes:size,sha256}]}
  const stream=await openVerifiedModelStream(base+'/',manifest,'fixture.bin')
  const bytes=await new Response(stream).arrayBuffer()
  const digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),b=>b.toString(16).padStart(2,'0')).join('')
  return {bytes:bytes.byteLength,digest,inventory:await listStoredModels(base+'/')}
 },{base,sha256,size:fixture.length})
 const first=await load()
 assert.equal(downloads,1)
 await page.reload()
 const second=await load()
 assert.equal(downloads,1)
 assert.deepEqual(first,second)
 assert.equal(second.digest,sha256)
 assert.equal(second.bytes,fixture.length)
 assert.deepEqual(second.inventory,[{modelId:'cache-smoke',bytes:fixture.length,assets:1}])
 const cleanup=await page.evaluate(async({base,sha256,size})=>{
  const {openVerifiedModelStream,listStoredModels,removeStoredModel}=await import('/src/modelStorage.ts')
  const manifest={modelId:'corrupt-smoke',name:'Corrupt smoke',version:'1',capabilities:['text-generation'],backends:{wasm:true},memory:{downloadBytes:size,residentBytes:size},assets:[{id:'model',path:'corrupt.bin',bytes:size,sha256}]}
  let rejected=false
  try{await openVerifiedModelStream(base+'/',manifest,'corrupt.bin')}catch{rejected=true}
  const before=await listStoredModels(base+'/')
  await removeStoredModel('cache-smoke',base+'/')
  return {rejected,before,after:await listStoredModels(base+'/')}
 },{base,sha256,size:fixture.length})
 assert.equal(cleanup.rejected,true)
 assert.deepEqual(cleanup.before,second.inventory)
 assert.deepEqual(cleanup.after,[])
 assert.equal(downloads,2)
 console.log('PASS native Cache Storage: verified reload, one valid network request, corrupt body not committed, scoped removal',JSON.stringify({bytes:second.bytes,sha256,downloads}))
}finally{
 await browser?.close()
 await server.close()
}
