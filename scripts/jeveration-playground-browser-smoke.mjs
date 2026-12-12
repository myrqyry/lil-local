import assert from 'node:assert/strict'
import {preview} from 'vite'
import {chromium} from 'playwright'
import {resolve} from 'node:path'
import {readFileSync,writeFileSync} from 'node:fs'
import {createHash} from 'node:crypto'

const directory=process.argv[2]
const bundled=process.env.JEVERATION_COMPLETE_BUNDLE==='1'
const representative=bundled&&process.env.JEVERATION_BUNDLE_REPRESENTATIVE==='1'
const expectedEditWorkers=representative?2:5,expectedDenseWorkers=representative?3:5
const editRoot=process.env.JEVERATION_EDIT_CACHE,outputRoot=process.env.JEVERATION_EDIT_OUTPUT
const denseRoot=process.env.JEVERATION_DENSE_CACHE,denseOutput=process.env.JEVERATION_DENSE_OUTPUT
assert(!denseRoot||denseOutput,'Dense smoke requires output directory')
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
 if(bundled){
  await page.getByLabel('Use complete Jeveration bundle').check()
  if(editRoot){
   await page.getByLabel('Jeveration complete bundle').setInputFiles(resolve(editRoot,'687b4fe9993ade3525b54056708406152333bd27'))
   assert.match(await status.innerText(),/Model bundle incomplete/)
   assert(await generate.isDisabled())
   await page.getByLabel('Use complete Jeveration bundle').uncheck()
   assert(await generate.isDisabled())
   await page.getByLabel('Jeveration model directory').setInputFiles(resolve(editRoot,'687b4fe9993ade3525b54056708406152333bd27'))
   assert(await generate.isEnabled())
   await page.getByLabel('Use complete Jeveration bundle').check()
   assert(await generate.isDisabled())
  }
  await page.getByLabel('Jeveration complete bundle').setInputFiles(resolve(directory))
  assert.match(await status.innerText(),/74 files selected/)
  assert.equal(await page.getByLabel('Jeveration model directory').count(),0)
 }else{
  await page.getByLabel('Jeveration model directory').setInputFiles(resolve(directory))
  assert.match(await status.innerText(),/35 files selected/)
 }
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
  if(!bundled)for(const [part,dir] of [['backbone','extend-probe.zrkGOu/extended-copy'],['vision','vision-probe.A6qY1H'],['decoder','source-decoder.F6YVJF']]){
   await page.getByLabel('Jeveration conditional '+part).setInputFiles(resolve(editRoot,dir))
  }
  if(bundled)assert.equal(await page.getByLabel('Jeveration conditional backbone').count(),0)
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
   if(representative&&task!=='style')continue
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
  assert.equal(workers.filter(u=>u.includes('jeveration.worker')).length,2+expectedEditWorkers)
  assert.deepEqual(external,[]);assert.deepEqual(errors,[])
 }
 if(denseRoot){
  const mode=page.getByLabel('Jeveration generation mode')
  await mode.selectOption('analyze_seg')
  const analyze=page.getByRole('button',{name:'Analyze image locally'})
  assert(await analyze.isDisabled())
  assert.equal(await page.getByLabel('Jeveration seed').count(),0)
  assert.equal(await page.getByLabel('Jeveration prompt').count(),0)
  const fixtures=resolve(denseRoot,'dense-probe.4TDbtF')
  if(bundled)assert.equal(await page.getByLabel('Jeveration dense backbone').count(),0)
  else{
   await page.getByLabel('Jeveration dense backbone').setInputFiles(resolve(fixtures,'backbone'))
   await page.getByLabel('Jeveration dense heads').setInputFiles(resolve(fixtures,'official-heads'))
   await page.getByLabel('Jeveration conditional vision').setInputFiles(resolve(denseRoot,'vision-probe.A6qY1H'))
  }
  await page.getByLabel('Jeveration source image').setInputFiles(resolve(fixtures,'room_1.png'))
  assert(await analyze.isEnabled())
  const previous=await canvas.evaluate(el=>el.toDataURL('image/png'))
  await analyze.click()
  await page.waitForFunction(()=>document.querySelector('[data-testid="jeveration-status"]')?.textContent?.includes('running · dense/backbone/'),{},{timeout:90000})
  await page.getByRole('button',{name:'Cancel generation'}).click()
  await page.waitForFunction(()=>document.querySelector('[data-testid="jeveration-status"]')?.textContent?.includes('Cancelled · worker retired'),{},{timeout:90000})
  assert.equal(await canvas.evaluate(el=>el.toDataURL('image/png')),previous)
  assert.equal(await page.getByRole('button',{name:'Save numerical map (.npy)'}).count(),0)
  console.log('DENSE_CANCEL_RETAINED')
  for(const task of ['seg','depth','normal']){
   await mode.selectOption('analyze_'+task)
   assert(await analyze.isEnabled())
   if(representative&&task!=='normal')continue
   await analyze.click()
   await page.waitForFunction(()=>{const s=document.querySelector('[data-testid="jeveration-status"]')?.textContent;return s?.includes('Analysis ready')||s?.includes('Generation failed')},{},{timeout:180000})
   assert.match(await status.innerText(),/Analysis ready/,await page.getByRole('alert').allTextContents())
   assert.equal(await page.getByLabel('Graph progress').getAttribute('value'),'12')
   const download=page.waitForEvent('download')
   await page.getByRole('button',{name:'Save numerical map (.npy)'}).click()
   const saved=await download
   assert.equal(saved.suggestedFilename(),'jeveration-'+task+'.npy')
   const bytes=readFileSync(await saved.path()),headerLength=bytes.readUInt16LE(8)
   assert.equal(bytes.subarray(0,8).toString('hex'),'934e554d50590100')
   const header=bytes.subarray(10,10+headerLength).toString('ascii')
   assert(header.includes(task==='normal'?"'shape': (288, 384, 3)":"'shape': (288, 384)"))
   const raw=bytes.subarray(10+headerLength),ref=readFileSync(resolve(denseOutput,'results',task+'.f32'))
   assert.equal(raw.length,ref.length)
   let max=0,changed=0
   for(let i=0;i<raw.length;i+=4){
    const delta=Math.abs(raw.readFloatLE(i)-ref.readFloatLE(i))
    assert(Number.isFinite(delta));max=Math.max(max,delta);changed+=Number(delta!==0)
   }
   assert(max<=(task==='seg'?0:.0001),'Standalone vs worker map mismatch')
   writeFileSync(resolve(denseOutput,'ui-'+task+'.npy'),bytes,{flag:'wx'})
   writeFileSync(resolve(denseOutput,'ui-'+task+'.png'),Buffer.from(await canvas.evaluate(el=>el.toDataURL('image/png').split(',')[1]),'base64'),{flag:'wx'})
   console.log('DENSE_UI_OK',task,JSON.stringify({maxAbsError:max,changed,bytes:raw.length}))
  }
  // Error after a successful analysis must not replace its displayed map.
  const last=await canvas.evaluate(el=>el.toDataURL('image/png'))
  await page.getByLabel('Jeveration source image').setInputFiles({name:'invalid.png',mimeType:'image/png',buffer:Buffer.from('not an image')})
  await analyze.click()
  await page.waitForFunction(()=>document.querySelector('[data-testid="jeveration-status"]')?.textContent?.includes('Generation failed'),{},{timeout:90000})
  assert.equal(await canvas.evaluate(el=>el.toDataURL('image/png')),last)
  assert(await page.getByRole('button',{name:'Save numerical map (.npy)'}).isVisible())
  console.log('DENSE_ERROR_RETAINED')
  assert.equal(workers.filter(u=>u.includes('jeveration.worker')).length,2+(editRoot?expectedEditWorkers:0)+expectedDenseWorkers)
  assert.deepEqual(external,[]);assert.deepEqual(errors,[])
 }
 console.log(JSON.stringify({status:await status.innerText(),hash,workers,external,errors}))
}finally{await browser?.close();await new Promise(ok=>server.httpServer.close(ok))}
