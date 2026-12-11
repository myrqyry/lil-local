#!/usr/bin/env node
/** Opt-in full T2I candidate test, using pinned upstream orchestration and one graph session at a time. */
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { createReadStream, readFileSync, statSync, writeFileSync, existsSync } from 'node:fs'
import { createServer } from 'node:http'
import { resolve, basename } from 'node:path'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright'

const root = fileURLToPath(new URL('../', import.meta.url))
const [directory, output, prompt = 'a small red cabin beside a turquoise lake, mountains and pine trees, digital illustration'] = process.argv.slice(2)
assert(directory && output && process.argv.length <= 5, 'Usage: node scripts/jeveration-image-browser-smoke.mjs <model-directory> <new-output.png> [prompt]')
assert(!existsSync(output), 'Output already exists')
const manifest = JSON.parse(readFileSync(resolve(root,'docs/verification/2026-12-10-jeveration-onnx-assets.json'),'utf8'))
for (const a of manifest.assets) {
  const path=resolve(directory,a.path)
  assert.equal(statSync(path).size,a.bytes,'Size mismatch: '+a.path)
  const hash=createHash(a.sha256?'sha256':'sha1')
  if (!a.sha256) hash.update('blob '+a.bytes+'\0')
  for await(const bytes of createReadStream(path)) hash.update(bytes)
  assert.equal(hash.digest('hex'),a.sha256??a.gitBlobSha1,'Digest mismatch: '+a.path)
}
const editMode=process.env.JEVERATION_EDIT_MODE
const conditionalRoot=process.env.JEVERATION_CONDITIONAL_ROOT
const sourceRgb=process.env.JEVERATION_SOURCE_RGB
const conditionalManifest=JSON.parse(readFileSync(resolve(root,'packages/jeveration/src/conditional-assets.json'),'utf8'))
assert(!editMode||(process.env.JEVERATION_PACKAGE==='1'&&conditionalRoot&&sourceRgb),'Conditional test requires package mode, conditional root and RGB fixture')
if(editMode){
 assert(['hed','depth','colorize','style'].includes(editMode))
 assert.equal(statSync(sourceRgb).size,512*512*3)
 for(const a of conditionalManifest){
  const path=resolve(conditionalRoot,a.path.slice('conditional/'.length)),hash=createHash('sha256')
  assert.equal(statSync(path).size,a.bytes)
  for await(const bytes of createReadStream(path))hash.update(bytes)
  assert.equal(hash.digest('hex'),a.sha256,a.path)
 }
}
const source=readFileSync(resolve(directory,'jeveration.js'))
assert.equal(createHash('sha1').update('blob '+source.length+'\0').update(source).digest('hex'),'e841e23f57f1631f6da5c96c3ef82a701110d0a3')
const ortRoot=resolve(root,'packages/decision-onnx/node_modules/onnxruntime-web')
const tokenizerRoot=resolve(root,'node_modules/.pnpm/@huggingface+tokenizers@0.2.0/node_modules/@huggingface/tokenizers')
assert.equal(JSON.parse(readFileSync(resolve(ortRoot,'package.json'),'utf8')).version,'1.31.1')
assert.equal(JSON.parse(readFileSync(resolve(tokenizerRoot,'package.json'),'utf8')).version,'0.2.0')
// Keep the upstream math and tokenization. Only replace eager session creation with
// a sequential run/release adapter, and resolve the pinned tokenizer locally.
let code=source.toString('utf8').replace('https://cdn.jsdelivr.net/npm/@huggingface/tokenizers@0.2.0/+esm','/tokenizers.mjs')
const start=code.indexOf('    const S = async (path,')
const end=code.indexOf('    p.tpl =',start)
assert(start>=0 && end>start)
code=code.slice(0,start)+`    const S = async (path) => ({
      run: async inputs => {
        progress?.({status:'graph',file:path});
        const begin=performance.now();
        let session, outputs;
        try {
          const data=await files.bytes(path+"_data");
          const graph=await files.bytes(path);
          session=await ort.InferenceSession.create(graph,{
            executionProviders:["webgpu"],graphOptimizationLevel:"all",
            externalData:[{path:path.split("/").pop()+"_data",data}]
          });
          const loaded=performance.now();
          outputs=await session.run(inputs);
          const copied={};
          for(const [key,value] of Object.entries(outputs)) {
            const v=await value.getData();
            copied[key]=new ort.Tensor(value.type,v.slice(),value.dims);
          }
          progress?.({status:"graph-done",file:path,loadMs:loaded-begin,runMs:performance.now()-loaded});
          return copied;
        } finally {
          for(const value of Object.values(outputs??{})) value.dispose();
          if(session) await session.release();
        }
      }
    });
`+code.slice(end)
const packageMode=process.env.JEVERATION_PACKAGE==='1'
const prefetchBackbone=process.env.JEVERATION_PREFETCH==='1'
assert(!prefetchBackbone||packageMode,'Prefetch requires package mode')
if(packageMode){
  code=execFileSync('pnpm',['exec','esbuild','packages/jeveration/src/index.ts','--bundle','--format=esm','--external:onnxruntime-web/webgpu','--external:@huggingface/tokenizers'],{cwd:root,encoding:'utf8'})
    .replaceAll('"@huggingface/tokenizers"','"/tokenizers.mjs"')
    .replaceAll('"onnxruntime-web/webgpu"','"/ort/ort.webgpu.bundle.min.mjs"')
}
const assets=new Set(manifest.assets.map(a=>a.path))
const editAssets=new Set(editMode?conditionalManifest.map(a=>a.path):[])
const dist=resolve(ortRoot,'dist')
const server=createServer((req,res)=>{
  const pathname=new URL(req.url,'http://127.0.0.1').pathname
  if(pathname==='/'){res.end('<!doctype html><title>Jeveration local image qualification</title>');return}
  if(pathname==='/pipeline.mjs'){res.writeHead(200,{'content-type':'text/javascript'}).end(code);return}
  const asset=pathname.slice('/model/'.length),runtime=pathname.slice('/ort/'.length)
  const path=editMode&&pathname==='/source.rgb'?sourceRgb
    :editAssets.has(asset)&&pathname.startsWith('/model/')?resolve(conditionalRoot,asset.slice('conditional/'.length))
    :pathname==='/tokenizers.mjs'?resolve(tokenizerRoot,'dist/tokenizers.mjs')
    :pathname.startsWith('/model/')&&assets.has(asset)?resolve(directory,asset)
    :pathname.startsWith('/ort/')&&runtime===basename(runtime)&&/^(ort[.-])[a-zA-Z0-9_.-]+\.(mjs|wasm)$/.test(runtime)?resolve(dist,runtime):null
  if(!path||!existsSync(path)){res.writeHead(404).end();return}
  res.writeHead(200,{'content-type':path.endsWith('.mjs')?'text/javascript':path.endsWith('.wasm')?'application/wasm':path.endsWith('.json')?'application/json':'application/octet-stream','content-length':statSync(path).size})
  createReadStream(path).pipe(res)
})
let browser
try{
 await new Promise(ok=>server.listen(0,'127.0.0.1',ok))
 const base='http://127.0.0.1:'+server.address().port
 browser=await chromium.launch({headless:false,executablePath:process.env.CHROME_PATH||'/usr/bin/chromium',args:['--disable-dev-shm-usage','--enable-unsafe-webgpu','--ignore-gpu-blocklist','--enable-features=Vulkan','--use-angle=gl','--window-position=-2500,-2500','--window-size=800,600']})
 const page=await browser.newPage(), external=[],errors=[]
 await page.route('**/*',route=>{if(route.request().url().startsWith(base+'/'))return route.continue();external.push(route.request().url());return route.abort()})
 page.on('pageerror',e=>errors.push(e.message))
 page.on('console',m=>console.log(m.type(),m.text().slice(0,1000)))
 await page.goto(base)
 const result=await page.evaluate(async ({prompt,packageMode,prefetchBackbone,editMode})=>{
   const a=await navigator.gpu?.requestAdapter({powerPreference:'high-performance'})
   if(!a||a.info.isFallbackAdapter||!a.info.vendor||!a.features.has('shader-f16'))throw Error('Hardware WebGPU shader-f16 required')
   const ort=await import('/ort/ort.webgpu.bundle.min.mjs')
   ort.env.wasm.wasmPaths=location.origin+'/ort/';ort.env.wasm.numThreads=1;ort.env.webgpu.powerPreference='high-performance'
   const pipeline=await import('/pipeline.mjs')
   const bytes=async path=>{const r=await fetch('/model/'+path);if(!r.ok)throw Error('Asset unavailable: '+path);return new Uint8Array(await r.arrayBuffer())}
   const json=async path=>JSON.parse(new TextDecoder().decode(await bytes(path)))
   const graphs=[]
   let out
   if(packageMode){
     const session=new pipeline.JeverationSession({assets:bytes,ort,prefetchBackbone})
     try {
       const edit=editMode?{mode:editMode,rgb:new Uint8Array(await (await fetch('/source.rgb')).arrayBuffer())}:undefined
       out=await session.generate(prompt,42,{edit,progress:e=>{if(e.phase==='released')graphs.push(e);console.log(JSON.stringify(e))}})
       out.timings={total:out.elapsedMs}
     } finally {await session.dispose()}
   }else{
     const pipe=await pipeline.JeverationPipeline.load({bytes,json},{ort,device:'webgpu',progress:e=>{if(e.status==='graph-done')graphs.push(e);console.log(JSON.stringify(e))}})
     out=await pipe.generate(prompt,{seed:42})
   }
   if(out.rgb.length!==512*512*3||out.codes.length!==128||!out.codes.every(c=>c>=0n&&c<8192n))throw Error('Invalid image or code shape')
   let min=255,max=0;const counts=new Set()
   for(const v of out.rgb){min=Math.min(min,v);max=Math.max(max,v);counts.add(v)}
   if(max-min<16||counts.size<16)throw Error('Degenerate RGB output')
   const canvas=document.createElement('canvas');canvas.width=canvas.height=512
   const ctx=canvas.getContext('2d');const img=ctx.createImageData(512,512)
   for(let i=0;i<512*512;i++){img.data.set(out.rgb.subarray(i*3,i*3+3),i*4);img.data[i*4+3]=255}
   ctx.putImageData(img,0,0)
   return {png:canvas.toDataURL('image/png').split(',')[1],min,max,unique:counts.size,codes:Array.from(out.codes,Number),timings:out.timings,graphs,adapter:a.info.vendor+' '+a.info.architecture}
 },{prompt,packageMode,prefetchBackbone,editMode})
 assert.deepEqual(errors,[]);assert.deepEqual(external,[])
 const {png,...receipt}=result
 assert.equal(receipt.graphs.length,editMode?14:13)
 writeFileSync(output,Buffer.from(png,'base64'),{flag:'wx'})
 console.log('RESULT',JSON.stringify({...receipt,prompt,editMode,seed:42,prefetchBackbone,external,errors,output}))
}finally{await browser?.close();server.close()}
