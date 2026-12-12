#!/usr/bin/env node
/** Local, real hardware dense inference with pinned assets and numerical references. */
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {createHash} from 'node:crypto'
import {createReadStream,readFileSync,statSync,writeFileSync,mkdirSync} from 'node:fs'
import {createServer} from 'node:http'
import {resolve,basename} from 'node:path'
import {fileURLToPath} from 'node:url'
import {chromium} from 'playwright'
const root=fileURLToPath(new URL('../',import.meta.url))
const [cache,output]=process.argv.slice(2)
assert(cache&&output,'Usage: dense-browser-smoke CACHE NEW_OUTPUT_DIR')
mkdirSync(output)
const base=resolve(cache,'687b4fe9993ade3525b54056708406152333bd27')
const work=resolve(cache,'dense-probe.4TDbtF')
const json=p=>JSON.parse(readFileSync(resolve(root,p),'utf8'))
const manifest=json('packages/jeveration/src/assets.json').assets.filter(a=>a.path.startsWith('tokenizer/qwen/')||a.path.startsWith('embed_tokens_q4f16'))
const vision=json('packages/jeveration/src/conditional-assets.json').filter(a=>a.path.startsWith('conditional/vision/'))
const dense=json('packages/jeveration/src/dense-assets.json')
const paths=new Map()
for(const a of [...manifest,...vision,...dense]){
 const p=a.path.startsWith('dense/backbone/')?resolve(work,'backbone',a.path.slice(15)):a.path.startsWith('dense/heads/')?resolve(work,'official-heads',basename(a.path)):a.path.startsWith('conditional/vision/')?resolve(cache,'vision-probe.A6qY1H',basename(a.path)):resolve(base,a.path)
 assert.equal(statSync(p).size,a.bytes,a.path)
 const hash=createHash(a.sha256?'sha256':'sha1');if(!a.sha256)hash.update('blob '+a.bytes+'\0')
 for await(const b of createReadStream(p))hash.update(b)
 assert.equal(hash.digest('hex'),a.sha256??a.gitBlobSha1,a.path)
 paths.set('/model/'+a.path,p)
}
paths.set('/room.rgb',resolve(work,'room.rgb'))
const ort=resolve(root,'packages/decision-onnx/node_modules/onnxruntime-web/dist')
paths.set('/tokenizers.mjs',resolve(root,'packages/jeveration/node_modules/@huggingface/tokenizers/dist/tokenizers.mjs'))
const code=execFileSync('pnpm',['exec','esbuild','packages/jeveration/src/index.ts','--bundle','--format=esm','--external:onnxruntime-web/webgpu','--external:@huggingface/tokenizers'],{cwd:root,encoding:'utf8'}).replaceAll('"@huggingface/tokenizers"','"/tokenizers.mjs"').replaceAll('"onnxruntime-web/webgpu"','"/ort/ort.webgpu.bundle.min.mjs"')
const server=createServer((req,res)=>{
 const url=new URL(req.url,'http://127.0.0.1').pathname
 if(url==='/')return res.end('<!doctype html><title>Dense qualification</title>')
 if(url==='/pipeline.mjs')return res.writeHead(200,{'content-type':'text/javascript'}).end(code)
 const runtime=url.slice(5)
 const path=paths.get(url)??(url.startsWith('/ort/')&&runtime===basename(runtime)&&/^ort[.-][a-zA-Z0-9_.-]+\.(mjs|wasm)$/.test(runtime)?resolve(ort,runtime):undefined)
 if(!path)return res.writeHead(404).end()
 res.writeHead(200,{'content-type':path.endsWith('.mjs')?'text/javascript':path.endsWith('.wasm')?'application/wasm':'application/octet-stream','content-length':statSync(path).size})
 createReadStream(path).pipe(res)
})
let browser
try{
 await new Promise(ok=>server.listen(0,'127.0.0.1',ok))
 const url='http://127.0.0.1:'+server.address().port
 browser=await chromium.launch({headless:false,executablePath:process.env.CHROME_PATH||'/usr/bin/chromium',args:['--disable-dev-shm-usage','--enable-unsafe-webgpu','--ignore-gpu-blocklist','--enable-features=Vulkan','--use-angle=gl','--window-position=-2500,-2500','--window-size=800,600']})
 const page=await browser.newPage(),external=[],errors=[]
 await page.route('**/*',r=>{if(r.request().url().startsWith(url+'/'))return r.continue();external.push(r.request().url());return r.abort()})
 page.on('pageerror',e=>errors.push(e.message))
 page.on('console',m=>console.log(m.type(),m.text().slice(0,500)))
 await page.goto(url)
 const tasks=process.env.JEVERATION_DENSE_TASKS?.split(',')??['seg','depth','normal']
 for(const task of tasks){
  const result=await page.evaluate(async task=>{
   const a=await navigator.gpu.requestAdapter({powerPreference:'high-performance'})
   if(!a||a.info.isFallbackAdapter||!a.features.has('shader-f16'))throw Error('Hardware WebGPU required')
   const ort=await import('/ort/ort.webgpu.bundle.min.mjs')
   ort.env.wasm.wasmPaths=location.origin+'/ort/';ort.env.wasm.numThreads=1;ort.env.webgpu.powerPreference='high-performance'
   const {JeverationSession}=await import('/pipeline.mjs')
   const rgb=new Uint8Array(await (await fetch('/room.rgb')).arrayBuffer()),graphs=[]
   const session=new JeverationSession({ort,assets:async path=>{const r=await fetch('/model/'+path);if(!r.ok)throw Error('Asset unavailable '+path);return new Uint8Array(await r.arrayBuffer())}})
   try{
    const r=await session.predictDense({rgb,width:384,height:288,task},{progress:e=>{if(e.phase==='released')graphs.push(e.graph);console.log(JSON.stringify(e))}})
    return {values:Array.from(r.values),width:r.width,height:r.height,channels:r.channels,elapsedMs:r.elapsedMs,graphs,adapter:a.info.vendor+' '+a.info.architecture}
   }finally{await session.dispose()}
  },task)
  const {values,...receipt}=result
  assert.equal(receipt.graphs.length,12);assert.equal(receipt.width,384);assert.equal(receipt.height,288)
  assert.equal(values.length,384*288*(task==='normal'?3:1));assert(values.every(Number.isFinite))
  const bytes=readFileSync(resolve(work,task+'-reference.f32')),expected=new Float32Array(bytes.buffer,bytes.byteOffset,bytes.byteLength/4)
  let sum=0,max=0,changed=0
  for(let i=0;i<values.length;i++){const e=Math.abs(values[i]-expected[i]);sum+=e;max=Math.max(max,e);changed+=Number(e!==0)}
  if(task==='seg'){assert(values.every(v=>Number.isInteger(v)&&v>=0&&v<13));assert(new Set(values).size>=2);assert(changed/values.length<.15)}
  else if(task==='depth'){assert(values.every(v=>v>0));assert(sum/values.length<.3)}
  else{for(let i=0;i<values.length;i+=3)assert(Math.abs(Math.hypot(...values.slice(i,i+3))-1)<1e-5);assert(sum/values.length<.15)}
  writeFileSync(resolve(output,task+'.f32'),Buffer.from(Float32Array.from(values).buffer),{flag:'wx'})
  const report={task,...receipt,meanAbsError:sum/values.length,maxAbsError:max,changed,external,errors}
  assert.deepEqual(external,[]);assert.deepEqual(errors,[])
  writeFileSync(resolve(output,task+'.json'),JSON.stringify(report,null,2)+'\n')
  console.log('DENSE_BROWSER_OK',JSON.stringify(report))
 }
}finally{await browser?.close();server.close()}
