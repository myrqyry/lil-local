import {chromium} from 'playwright'
import {preview} from 'vite'
import assert from 'node:assert/strict'
import {resolve} from 'node:path'
import {mkdirSync} from 'node:fs'

const server=await preview({root:resolve('apps/playground'),configFile:false,preview:{host:'127.0.0.1',port:0,strictPort:true}})
const base='http://127.0.0.1:'+server.httpServer.address().port
let browser
try{
 browser=await chromium.launch({executablePath:process.env.CHROMIUM_BINARY||'/usr/bin/google-chrome',headless:true})
 const ctx=await browser.newContext({viewport:{width:1440,height:900}})
 const errors=[],external=[]
 await ctx.route('**/*',route=>{const u=new URL(route.request().url());if(u.origin===base)return route.continue();external.push(u.href);return route.abort()})
 const page=await ctx.newPage()
 page.on('pageerror',e=>errors.push(e.message))
 await page.goto(base)
 await page.getByRole('searchbox',{name:'Search models'}).waitFor()
 const search=page.getByRole('searchbox',{name:'Search models'})
 const cards=page.locator('article.model-card')
 const count=await cards.count()
 assert.ok(count>97)
 const screenshot=async(name)=>{if(process.env.LIL_UI_SCREENSHOTS){mkdirSync(process.env.LIL_UI_SCREENSHOTS,{recursive:true});await page.screenshot({path:process.env.LIL_UI_SCREENSHOTS+'/'+name+'.png'})}}
 await screenshot('integrated-library')
 await page.getByRole('combobox',{name:'What do you want to do?'}).selectOption('Transcribe speech')
 assert.equal(await page.getByRole('button',{name:/Open Parakeet TDT/}).count(),1)
 assert.equal(await page.getByRole('button',{name:/Open Gemma 4/}).count(),0)
 await page.getByRole('button',{name:/Favorite Parakeet TDT ·/}).click()
 await page.getByRole('button',{name:'Favorites',exact:true}).click()
 assert.equal(await cards.count(),1)
 await page.reload()
 await page.getByRole('button',{name:'Favorites',exact:true}).click()
 assert.equal(await cards.count(),1)
 await page.getByRole('button',{name:'All models'}).click()
 await search.fill('unmatched-xyz')
 await page.getByText('No models match this view.').waitFor()
 await page.getByRole('button',{name:'Clear',exact:true}).click()
 assert.equal(await cards.count(),count)
 await search.fill('Bonsai')
 await page.getByRole('button',{name:/Bonsai 2 · 2B. Unavailable/}).click()
 assert.equal(await page.getByLabel('Test backend').count(),0)
 await page.getByText('This model is not available for inference. Inspect its evidence or choose another model.').waitFor()
 await search.fill('')
 await page.getByRole('combobox',{name:'What do you want to do?'}).selectOption('Estimate depth')
 assert.ok(await cards.count()>1 && await cards.count()<count)
 await page.getByRole('combobox',{name:'What do you want to do?'}).selectOption('')

 await page.getByRole('searchbox',{name:'Search models'}).fill('depth anything v2')
 assert.equal(await cards.count(),1)
 await page.getByRole('button',{name:'Open Depth Anything V2 Small',exact:true}).click({timeout:3000})
 assert.equal(await page.getByRole('searchbox',{name:'Search models'}).isVisible(),true)
 assert.equal(await page.getByLabel('Depth execution backend').isVisible(),true)
 assert.equal(await page.locator('#vision-task').count(),0)
 assert.equal(await page.getByLabel('Local vision camera').isVisible(),false)
 assert.equal(await page.getByText('No inference results',{exact:true}).count(),0)
 await screenshot('integrated-depth')
 await page.getByLabel('Image for local vision analysis').setInputFiles({name:'sample.png',mimeType:'image/png',buffer:Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jVn0AAAAASUVORK5CYII=','base64')})
 await search.fill('Selfie Segmenter')
 await page.getByRole('button',{name:'Open Selfie Segmenter',exact:true}).click()
 assert.equal(await page.getByLabel('Depth execution backend').count(),0)
 assert.equal(await page.getByLabel('Image for local vision analysis').evaluate(el=>el.files?.[0]?.name),'sample.png')
 await search.fill('depth anything v2')
 await page.getByRole('button',{name:'Open Depth Anything V2 Small',exact:true}).click()

 assert.equal(await page.locator('iframe').count(),0)
 assert.equal(await page.getByRole('searchbox',{name:'Search models'}).inputValue(),'depth anything v2')
 await page.getByRole('searchbox',{name:'Search models'}).fill('gemma 4')
 await page.getByRole('button',{name:'Open Gemma 4 E2B · Full',exact:true}).click()
 assert.equal(await page.getByLabel('Gemma image input').isVisible(),true)
 assert.equal(await page.getByLabel('Gemma model',{exact:true}).count(),0)
 assert.equal(await page.getByRole('link',{name:'Model file',exact:true}).first().getAttribute('href').then(u=>u?.includes('gemma-4-E2B-it.litertlm')),true)
 await screenshot('integrated-gemma')
 await page.getByRole('button',{name:'Open Gemma 4 E2B · Web',exact:true}).click()
 assert.equal(await page.getByLabel('Gemma WAV audio input').count(),0)
 assert.equal(await page.getByText('Model output',{exact:true}).count(),0)
 await page.getByRole('searchbox',{name:'Search models'}).fill('whisper tiny')
 assert.ok(await page.getByRole('link',{name:'Model file',exact:true}).first().isVisible())
 assert.equal(await page.getByRole('button',{name:/^Download Whisper Tiny/}).count(),1)
 await page.getByRole('searchbox',{name:'Search models'}).fill('')
 const keys=await page.evaluate(async()=>{
  const cache=await caches.open('lil-tart-model-library-v1')
  const path='models/browser-smoke.tflite',model='qa-cache-fixture'
  const urls=[new URL(path,location.origin).href,'https://previous.example/'+path]
  const keys=urls.map(url=>location.origin+'/__lil_tart_model_cache__/'+model+'/'+encodeURIComponent(url))
  for(let i=0;i<keys.length;i++)await cache.put(keys[i],new Response(new Uint8Array([1,2,3]),{headers:{'x-lil-tart-asset-url':urls[i],'x-lil-tart-asset-path':path,'x-lil-tart-bytes':'3'}}))
  return keys
 })
 await page.reload()
 await page.getByRole('button',{name:/^Storage ·/}).click()
 await page.getByRole('heading',{name:'Previous-source downloads'}).waitFor()
 const storage=page.getByRole('region',{name:'Local storage'})
 await storage.getByRole('button',{name:'Remove',exact:true}).click()
 await storage.getByRole('button',{name:'Cancel',exact:true}).click()
 const present=()=>page.evaluate(async keys=>{const c=await caches.open('lil-tart-model-library-v1');return Promise.all(keys.map(async k=>!!await c.match(k)))},keys)
 assert.deepEqual(await present(),[true,true])
 await storage.getByRole('button',{name:'Remove',exact:true}).click()
 await storage.getByRole('button',{name:'Confirm removal'}).click()
 await page.getByRole('heading',{name:'Previous-source downloads'}).waitFor({state:'hidden'})
 assert.deepEqual(await present(),[true,false])
 // Real Cache Storage and OPFS; seed only inside this isolated browser context.
 const fixture=await page.evaluate(async()=>{
  const directory=await (await navigator.storage.getDirectory()).getDirectoryHandle('litert-playground',{create:true})
  const keys=['qa/model/weights/r1','qa/model/weights/r2']
  for(const key of keys){
   const file=await directory.getFileHandle(encodeURIComponent(key),{create:true})
   const writer=await file.createWritable()
   await writer.write(new Uint8Array(7));await writer.close()
  }
  const hf=await caches.open('transformers-cache')
  const urls=['https://huggingface.co/qa/model/resolve/r1/config.json','https://huggingface.co/qa/model/resolve/r2/config.json','https://example.test/other']
  for(let i=0;i<urls.length;i++)await hf.put(urls[i],new Response(new Uint8Array(5),{headers:i===0?{'content-length':'5'}:{}}))
  return {keys,urls}
 })
 await storage.getByRole('button',{name:'Refresh inventory'}).click()
 await storage.getByRole('heading',{name:'OPFS model files · 14 B'}).waitFor()
 await storage.getByRole('heading',{name:'Transformers cache · 5 B+'}).waitFor()
 await storage.getByText('2 entries have unknown size',{exact:false}).waitFor()
 await storage.getByRole('progressbar',{name:'Browser origin storage usage'}).waitFor()
 await storage.getByRole('button',{name:'Remove OPFS qa/model/weights/r1'}).click()
 await storage.getByRole('button',{name:'Cancel',exact:true}).click()
 await storage.getByRole('button',{name:'Remove OPFS qa/model/weights/r1'}).click()
 await storage.getByRole('button',{name:'Confirm removal'}).click()
 await storage.getByRole('heading',{name:'OPFS model files · 7 B'}).waitFor()
 await storage.getByText('qa/model · 2 files · 5 B+',{exact:true}).click()
 await storage.getByText('r2 · Size unknown',{exact:true}).waitFor()
 await storage.getByRole('button',{name:'Remove Transformers qa/model/r1/config.json'}).click()
 await storage.getByRole('button',{name:'Confirm removal'}).click()
 await storage.getByRole('heading',{name:'Transformers cache · 0 B+'}).waitFor()
 const remaining=await page.evaluate(async()=>{
  const d=await (await navigator.storage.getDirectory()).getDirectoryHandle('litert-playground')
  const names=[];for await(const [name] of d.entries())names.push(decodeURIComponent(name))
  const h=await caches.open('transformers-cache')
  return {names,urls:(await h.keys()).map(k=>k.url).sort()}
 })
 assert.deepEqual(remaining.names,[fixture.keys[1]])
 assert.deepEqual(remaining.urls,fixture.urls.slice(1).sort())
 assert.deepEqual(await present(),[true,false])
 console.log('STORAGE_INVENTORY_PASS: all three stores, unknown sizes, quota, cancel and exact scoped removal')

 await storage.getByRole('button',{name:'Close',exact:true}).click()
 await search.fill('Gemma 4')
 await page.getByRole('button',{name:'Open Gemma 4 E2B · Web',exact:true}).click()
 await page.setViewportSize({width:390,height:844})
 await screenshot('integrated-mobile')

 assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth))
 assert.deepEqual(errors,[]);assert.deepEqual(external,[])
 console.log('PASS: persistent catalog, direct model variants, model file links, compact workspace, no automatic downloads, mobile width')
}finally{await browser?.close();await new Promise(r=>server.httpServer.close(r))}
