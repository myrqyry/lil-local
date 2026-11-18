// Production catalog/navigation browser checks, deliberately no model downloads.
import {chromium} from 'playwright'
import {preview} from 'vite'
import assert from 'node:assert/strict'
import {resolve} from 'node:path'

const root = resolve('apps/playground')
let browser
 const previewServer=await preview({root,configFile:false,preview:{host:'127.0.0.1',port:0,strictPort:true}})
 const base='http://127.0.0.1:'+previewServer.httpServer.address().port
 try{
 browser=await chromium.launch({executablePath:process.env.CHROMIUM_BINARY||'/usr/bin/google-chrome',headless:true})
 const context=await browser.newContext({viewport:{width:1440,height:900},deviceScaleFactor:1})
 const requests=[];const errors=[]
 await context.route('**/*',route=>{
   const u=new URL(route.request().url())
   if(u.origin===base)return route.continue()
   requests.push(u.hostname+u.pathname);return route.abort()
 })
 const page=await context.newPage()
 page.on('pageerror',error=>errors.push(error.message))
 await page.goto(base)
 await page.getByRole('heading',{name:'What will you run today?'}).waitFor()
 const cards=page.locator('article.model-card')
 const count=await cards.count()
 assert.ok(count>12)
 if(process.env.LIL_UI_SCREENSHOTS)await page.screenshot({path:process.env.LIL_UI_SCREENSHOTS+'/library.png'})
 await page.getByRole('button',{name:'Audio',exact:true}).click()
 assert.equal(await page.getByRole('button',{name:/Open Parakeet TDT/}).count(),1)
 assert.equal(await page.getByRole('button',{name:/Open Gemma 4/}).count(),0)
 await page.getByRole('button',{name:/Favorite Parakeet TDT ·/}).click()
 await page.getByRole('button',{name:'Favorites',exact:true}).click()
 assert.equal(await cards.count(),1)
 await page.reload()
 await page.getByRole('button',{name:'Favorites',exact:true}).click()
 assert.equal(await cards.count(),1)
 await page.getByRole('button',{name:'All models',exact:true}).click()
 await page.getByRole('searchbox',{name:'Search models'}).fill('does-not-exist-xyz')
 await page.getByText('No models match this view.').waitFor()
 await page.getByRole('button',{name:'Clear',exact:true}).click()
 assert.equal(await cards.count(),count)
 await page.getByRole('button',{name:/Bonsai 2 · 2B\. Unavailable/}).click()
 await page.getByText('Unavailable for execution. This model has not met the required runtime qualification.').waitFor()
 assert.equal(await page.getByLabel('Test backend').count(),0)
 await page.getByRole('navigation').getByRole('button',{name:'Library'}).click()
 const gemma=page.getByRole('button',{name:/^Open Gemma 4/})
 await gemma.click()
 await page.getByRole('heading',{name:'Gemma 4 · Local inference'}).waitFor()
 await page.evaluate(()=>document.fonts.ready)
 assert.ok(await page.evaluate(()=>window.scrollY===0))
 await page.locator('.lab-brand__mark img').evaluate(img=>img.decode())
 if(process.env.LIL_UI_SCREENSHOTS)await page.screenshot({path:process.env.LIL_UI_SCREENSHOTS+'/workbench.png'})
 await page.getByRole('button',{name:'Back to model list',exact:false}).click()
 await page.getByRole('navigation').getByRole('button',{name:'Storage'}).click()
 await page.getByRole('heading',{name:'Local storage',exact:true}).waitFor()
 assert.equal(await page.getByRole('button',{name:'Clear downloaded models'}).count(),0)
 // Seed two tiny synthetic entries for the same model, not the user's real cache.
 const keys = await page.evaluate(async()=>{
   const cache=await caches.open('lil-tart-model-library-v1')
   const path='models/browser-smoke.tflite', model='qa-cache-fixture'
   const urls=[new URL(path,location.origin).href,'https://previous.example/'+path]
   const keys=urls.map(url=>location.origin+'/__lil_tart_model_cache__/'+model+'/'+encodeURIComponent(url))
   for(let i=0;i<keys.length;i++)await cache.put(keys[i],new Response(new Uint8Array([1,2,3]),{headers:{
      'x-lil-tart-asset-url':urls[i],'x-lil-tart-asset-path':path,'x-lil-tart-bytes':'3'}}))
   return keys
 })
 await page.reload()
 await page.getByRole('navigation').getByRole('button',{name:'Storage'}).click()
 await page.getByRole('heading',{name:'Previous-source downloads'}).waitFor()
 await page.getByRole('button',{name:'Remove',exact:true}).click()
 await page.getByRole('button',{name:'Cancel',exact:true}).click()
 assert.deepEqual(await page.evaluate(async keys=>{const c=await caches.open('lil-tart-model-library-v1');return Promise.all(keys.map(async k=>!!await c.match(k)))},keys),[true,true])
 await page.getByRole('button',{name:'Remove',exact:true}).click()
 await page.getByRole('button',{name:'Confirm removal'}).click()
 await page.getByRole('heading',{name:'Previous-source downloads'}).waitFor({state:'hidden'})
 assert.deepEqual(await page.evaluate(async keys=>{const c=await caches.open('lil-tart-model-library-v1');return Promise.all(keys.map(async k=>!!await c.match(k)))},keys),[true,false])

 await page.getByRole('navigation').getByRole('button',{name:'Library'}).click()
 await page.setViewportSize({width:390,height:844})
 await page.getByRole('heading',{name:'What will you run today?'}).waitFor()
 assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth))
 if(process.env.LIL_UI_SCREENSHOTS)await page.screenshot({path:process.env.LIL_UI_SCREENSHOTS+'/mobile.png'})
 assert.deepEqual(errors,[])
 assert.deepEqual(requests,[])
 console.log(JSON.stringify({catalogCount:count,favoritesPersist:true,categoryFilter:true,emptySearch:true,candidateSafe:true,pipelineNavigation:true,storageView:true,orphanDeletionScoped:true,cancelPreservesCache:true,mobileNoOverflow:true,externalRequests:requests.length,pageErrors:errors}))
 }finally{await browser?.close();await new Promise(r=>previewServer.httpServer.close(r))}
