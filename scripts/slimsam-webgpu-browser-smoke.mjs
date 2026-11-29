#!/usr/bin/env node
/** Opt-in hardware WebGPU FP16 comparison against the default WASM Q8 session. */
import { spawn } from 'node:child_process'
import { existsSync } from 'node:fs'
import { createServer } from 'node:net'
import { resolve } from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright'

const root = fileURLToPath(new URL('../', import.meta.url))
const port = await new Promise((ok, fail) => {
  const socket = createServer().on('error', fail)
  socket.listen(0, '127.0.0.1', () => {
    const chosen = socket.address().port
    socket.close(() => ok(chosen))
  })
})
const base = `http://127.0.0.1:${port}`
const server = spawn('pnpm', ['--filter', 'playground', 'exec', 'vite', '--host', '127.0.0.1', '--port', String(port), '--strictPort'], {
  cwd: root, detached: true, stdio: 'ignore',
})
let browser
try {
  let ready = false
  for (let attempt = 0; attempt < 120; attempt++) {
    if (server.exitCode !== null) throw new Error('Vite exited before becoming available')
    try { ready = (await fetch(base, { signal: AbortSignal.timeout(500) })).ok } catch { /* startup */ }
    if (ready) break
    await delay(250)
  }
  if (!ready) throw new Error('Vite did not start')
  const binary = [process.env.CHROME_PATH, '/usr/bin/google-chrome-beta', '/usr/bin/chromium', chromium.executablePath()]
    .find(candidate => candidate && existsSync(candidate))
  if (!binary) throw new Error('Chromium not installed; set CHROME_PATH to a Chromium executable')
  browser = await chromium.launch({
    headless: false, executablePath: binary,
    args: ['--disable-dev-shm-usage','--enable-unsafe-webgpu','--ignore-gpu-blocklist','--enable-features=Vulkan','--use-angle=gl','--window-position=-2500,-2500','--window-size=800,600'],
  })
  const context=await browser.newContext({serviceWorkers:'block'})
  const modulePath=name=>'/@fs'+resolve(root,name)
  const modules={
    runtime:modulePath('packages/image-segmentation/src/runtime.ts'),
    catalog:modulePath('packages/image-segmentation/src/asset-catalog.ts'),
    cache:modulePath('packages/browser-cache/src/verified.ts'),
  }
  const setup=await context.newPage()
  await setup.goto(base,{waitUntil:'domcontentloaded'})
  const adapter=await setup.evaluate(async ()=>{
    const a=await navigator.gpu?.requestAdapter({powerPreference:'high-performance'})
    return a?{vendor:a.info.vendor,architecture:a.info.architecture,fallback:a.info.isFallbackAdapter,f16:a.features.has('shader-f16')}:null
  })
  if(!adapter||adapter.fallback||!adapter.f16||!adapter.vendor)throw Error('Identified hardware WebGPU with shader-f16 required: '+JSON.stringify(adapter))
  console.log('ADAPTER',JSON.stringify(adapter))
  await setup.evaluate(async ({catalog,cache})=>{
    const {segmentationAssetCatalog,slimSamWebGpuAssetCatalog}=await import(catalog)
    const {createHuggingFaceCache,hfCacheName}=await import(cache)
    const store=await caches.open(hfCacheName)
    const {installModelVariant,variantStatus}=createHuggingFaceCache()
    for(const group of [...segmentationAssetCatalog,...slimSamWebGpuAssetCatalog]){
      const variant=group.variants[0]
      await installModelVariant(group,variant,store,url=>fetch(url,{credentials:'omit'}))
      if(await variantStatus(group,variant,store)!=='verified')throw Error('Model assets not verified')
    }
  },modules)
  console.log('VERIFIED_Q8_AND_FP16')
  await setup.close()
  const blocked=[]
  await context.route('https://**/*',route=>{
    const host=new URL(route.request().url()).hostname
    if(host==='huggingface.co'||host.endsWith('.hf.co')||host.endsWith('.huggingface.co')){
      blocked.push(route.request().url());return route.abort()
    }
    return route.continue()
  })
  const results={}
  for(const backend of ['wasm-q8','webgpu-fp16']){
    const page=await context.newPage()
    const errors=[]
    page.on('pageerror',err=>errors.push(err.message))
    await page.goto(base,{waitUntil:'domcontentloaded'})
    const result=await page.evaluate(async ({runtime,backend})=>{
      const {createSlimSamSession}=await import(runtime)
      const session=createSlimSamSession({backend}),scenes=[]
      try{
        for(let i=0;i<3;i++){
          const canvas=new OffscreenCanvas(128,128),ctx=canvas.getContext('2d')
          ctx.fillStyle='#eee';ctx.fillRect(0,0,128,128);ctx.fillStyle='#b32735'
          const rects=i===0?[[24,24,80,80]]:i===1?[[18,20,48,88],[66,80,42,28]]:[[40,32,60,60]]
          const truth=new Uint8Array(128*128)
          for(const [x,y,w,h] of rects){
            ctx.fillRect(x,y,w,h)
            for(let yy=y;yy<y+h;yy++)for(let xx=x;xx<x+w;xx++)truth[yy*128+xx]=1
          }
          ctx.fillStyle='#2377ac'
          if(i===1)ctx.fillRect(76,16,38,44)
          if(i===2)ctx.fillRect(7,90,28,25)
          const file=await canvas.convertToBlob({type:'image/png'})
          const points=i===1?[{x:40,y:50},{x:44,y:65}]:[{x:64,y:64},{x:55,y:55}]
          const selections=[]
          for(const point of points){
            const start=performance.now(),regions=await session.select(file,point)
            const ms=Math.round(performance.now()-start)
            const candidates=regions.map(r=>{
              if(r.width!==128||r.height!==128||r.data.length!==truth.length||!Number.isFinite(r.score))throw Error('Invalid mask')
              let intersection=0,union=0
              for(let p=0;p<truth.length;p++){intersection+=Number(r.data[p]>0&&truth[p]>0);union+=Number(r.data[p]>0||truth[p]>0)}
              return {score:r.score,iou:intersection/union,mask:Array.from(r.data,v=>v?1:0)}
            })
            if(!candidates.length||Math.max(...candidates.map(c=>c.iou))<0.95)throw Error('Synthetic target best candidate fidelity regression')
            selections.push({ms,candidates})
          }
          scenes.push(selections)
        }
      }finally{await session.dispose()}
      return scenes
    },{runtime:modules.runtime,backend})
    if(errors.length)throw Error('Browser page errors: '+errors.join('; '))
    results[backend]=result
    console.log('RESULT',backend,JSON.stringify(result.map(s=>s.map(p=>({ms:p.ms,candidates:p.candidates.map(({mask,...c})=>c)})))))
    await page.close()
  }
  if(blocked.length)throw Error('Model network requests after verified install: '+JSON.stringify(blocked))
  const iou=(a,b)=>{let intersection=0,union=0;for(let i=0;i<a.length;i++){intersection+=Number(a[i]&&b[i]);union+=Number(a[i]||b[i])}return intersection/union}
  const agreement=results['wasm-q8'].map((scene,i)=>scene.map((cpu,j)=>{
    const gpu=results['webgpu-fp16'][i][j]
    const best=cpu.candidates.reduce((a,b)=>a.iou>b.iou?a:b)
    const match=Math.max(...gpu.candidates.map(c=>iou(best.mask,c.mask)))
    if(match<0.95)throw Error('GPU lacks matching candidate for CPU best mask')
    return {bestCpuCandidateAgreement:match,topRankAgreement:iou(cpu.candidates[0].mask,gpu.candidates[0].mask)}
  }))
  console.log('AGREEMENT',JSON.stringify(agreement))
  console.log('PASS verified assets, hardware FP16 session and synthetic mask comparisons')

} finally {
  await browser?.close()
  try { process.kill(-server.pid, 'SIGTERM') } catch { /* exited already */ }
}
