import assert from 'node:assert/strict'
import {preview} from 'vite'
import {chromium} from 'playwright'
import {resolve} from 'node:path'
import {readFileSync,writeFileSync} from 'node:fs'
import {createHash} from 'node:crypto'

const directory=process.argv[2]
const editRoot=process.env.JEVERATION_EDIT_CACHE,outputRoot=process.env.JEVERATION_EDIT_OUTPUT
assert(!editRoot||outputRoot,'Conditional smoke requires output directory')
assert(directory,'Provide the pinned local model directory')
const server=await preview({root:resolve('apps/playground'),configFile:false,preview:{host:'127.0.0.1',port:0,strictPort:true}})
let browser
try{
 const origin='http://127.0.0.1:'+server.httpServer.address().port
 browser=await chromium.launch({headless:false,executablePath:process.env.CHROME_PATH||'/usr/bin/chromium',args:['--disable-dev-shm-usage','--enable-unsafe-webgpu','--ignore-gpu-blocklist','--enable-features=Vulkan','--use-angle=gl','--window-position=-2500,-2500','--window-size=800,600']})
 const context=await browser.newContext({acceptDownloads:true,serviceWorkers:'block'})
 const external=[],errors=[],workers=[]
 await context.route('**/*',route=>{
  const url=route.request().url()
  if(url.startsWith(origin+'/'))return route.continue()
  external.push(url);return route.abort()
 })
 const page=await context.newPage()
 page.on('pageerror',e=>errors.push(e.message))
 page.on('worker',w=>workers.push(w.url()))
 page.on('console',m=>{if(m.type()==='error')console.log('CONSOLE',m.text().slice(0,180))})
 await page.goto(origin)
 await page.getByRole('searchbox',{name:'Search models'}).fill('jeveration')
 await page.getByRole('button',{name:'Open Jeveration · Local image generation',exact:true}).click()
 const status=page.getByTestId('jeveration-status')
 const generate=page.getByRole('button',{name:'Generate image locally'})
 assert(await generate.isDisabled())
 assert.equal(workers.filter(u=>u.includes('jeveration.worker')).length,0)
 await page.getByLabel('Jeveration model directory').setInputFiles(resolve(directory))
 assert.match(await status.innerText(),/35 files selected/)
 assert(await generate.isEnabled())
 await generate.click()
 await page.waitForFunction(()=>document.querySelector('[data-testid="jeveration-status"]')?.textContent?.includes('running · backbone_int8/chunk_'),{},{timeout:90000})
 console.log('NATIVE_GRAPH_RUNNING')
 await page.getByRole('button',{name:'Cancel generation'}).click()
 await page.waitForFunction(()=>document.querySelector('[data-testid="jeveration-status"]')?.textContent?.includes('Cancelled · worker retired'),{},{timeout:90000})
 assert.equal(await page.getByLabel('Generated Jeveration image').count(),0)
 assert(await generate.isEnabled())
 console.log('CANCELLED_AND_RETIRED')
 await generate.click()
 await page.waitForFunction(()=>document.querySelector('[data-testid="jeveration-status"]')?.textContent?.includes('Image ready'),{},{timeout:180000})
 const canvas=page.getByLabel('Generated Jeveration image')
 const png=await canvas.evaluate(el=>el.toDataURL('image/png').split(',')[1])
 const hash=createHash('sha256').update(Buffer.from(png,'base64')).digest('hex')
 const reference=process.argv[3]
 if(reference)assert.equal(hash,createHash('sha256').update(readFileSync(reference)).digest('hex'))
 assert.equal(await page.getByLabel('Graph progress').getAttribute('value'),'13')
 const download=page.waitForEvent('download')
 await page.getByRole('button',{name:'Save PNG'}).click()
 const saved=await download
 assert.equal(saved.suggestedFilename(),'jeveration-42.png')
 assert.equal(createHash('sha256').update(readFileSync(await saved.path())).digest('hex'),hash)
 assert.deepEqual(external,[])
 assert.deepEqual(errors,[])
 assert.equal(workers.filter(u=>u.includes('jeveration.worker')).length,2)
 if(editRoot){
  const mode=page.getByLabel('Jeveration generation mode')
  await mode.selectOption('style')
  assert(await generate.isDisabled())
  for(const [part,dir] of [['backbone','extend-probe.zrkGOu/extended-copy'],['vision','vision-probe.A6qY1H'],['decoder','source-decoder.F6YVJF']]){
   await page.getByLabel('Jeveration conditional '+part).setInputFiles(resolve(editRoot,dir))
  }
  const cases=[
   ['style','first-image-42.png','Convert this image into a clean modern anime illustration, keep the same composition.'],
   ['hed','structure-accept.ulx04p/hed.png','A fluffy white Samoyed puppy smiling in a field of yellow flowers on a sunny afternoon.'],
   ['depth','structure-accept.ulx04p/depth.png','A stack of pancakes with blueberries and syrup on a plate.'],
   ['colorize','structure-accept.ulx04p/colorize.png','']
  ]
  for(const [task,path,prompt] of cases){
   await mode.selectOption(task)
   if(task==='colorize')assert.equal(await page.getByLabel('Jeveration prompt').count(),0)
   else await page.getByLabel('Jeveration prompt').fill(prompt)
   await page.getByLabel('Jeveration source image').setInputFiles(resolve(editRoot,path))
   assert(await generate.isEnabled())
   if(task==='style'){
    await generate.click()
    await page.waitForFunction(()=>document.querySelector('[data-testid="jeveration-status"]')?.textContent?.includes('running · conditional/backbone/'),{},{timeout:90000})
    await page.getByRole('button',{name:'Cancel generation'}).click()
    await page.waitForFunction(()=>document.querySelector('[data-testid="jeveration-status"]')?.textContent?.includes('Cancelled · worker retired'),{},{timeout:90000})
    assert.equal(await canvas.evaluate(el=>el.toDataURL('image/png').split(',')[1]),png)
    console.log('EDIT_CANCEL_RETAINED')
   }
   await generate.click()
   await page.waitForFunction(()=>{const s=document.querySelector('[data-testid="jeveration-status"]')?.textContent;return s?.includes('Image ready')||s?.includes('Generation failed')},{},{timeout:180000})
   assert.match(await status.innerText(),/Image ready/,await page.getByRole('alert').allTextContents())
   assert.equal(await page.getByLabel('Graph progress').getAttribute('value'),'14')
   const bytes=Buffer.from(await canvas.evaluate(el=>el.toDataURL('image/png').split(',')[1]),'base64')
   writeFileSync(resolve(outputRoot,task+'.png'),bytes,{flag:'wx'})
   const receipt=createHash('sha256').update(bytes).digest('hex')
   console.log('EDIT_UI_OK',task,receipt)
   if(task==='style'){
    const expected=readFileSync(resolve(outputRoot,'anime.png'))
    assert.equal(receipt,createHash('sha256').update(expected).digest('hex'),'Package vs worker style output')
   }
  }
  assert.equal(workers.filter(u=>u.includes('jeveration.worker')).length,7)
  assert.deepEqual(external,[]);assert.deepEqual(errors,[])
 }
 console.log(JSON.stringify({status:await status.innerText(),hash,workers,external,errors}))
}finally{await browser?.close();await new Promise(ok=>server.httpServer.close(ok))}
