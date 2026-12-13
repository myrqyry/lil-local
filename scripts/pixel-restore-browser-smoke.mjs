import assert from 'node:assert/strict'
import {createServer} from 'vite'
import {chromium} from 'playwright'
import {resolve} from 'node:path'
import {readFileSync} from 'node:fs'
const source=process.argv[2],reference=process.argv[3]
assert(source&&reference,'Provide enlarged input PNG and native expected PNG')
const server=await createServer({root:resolve('apps/playground'),server:{host:'127.0.0.1',port:0,strictPort:true}})
let browser
try{
 await server.listen()
 const origin='http://127.0.0.1:'+server.httpServer.address().port
 browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_PATH||'/usr/bin/chromium',args:['--disable-dev-shm-usage']})
 const context=await browser.newContext({acceptDownloads:true,serviceWorkers:'block'})
 const page=await context.newPage(),errors=[],external=[],workers=[]
 page.on('pageerror',e=>errors.push(e.message))
 page.on('worker',w=>workers.push(w.url()))
 await context.route('**/*',r=>r.request().url().startsWith(origin+'/')?r.continue():(external.push(r.request().url()),r.abort()))
 await page.goto(origin)
 await page.getByRole('searchbox',{name:'Search models'}).fill('jeveration')
 await page.getByRole('button',{name:'Open Jeveration · Local image generation',exact:true}).click()
 assert(await page.getByRole('button',{name:'Generate image locally'}).isDisabled())
 await page.getByLabel('Pixel restoration source').setInputFiles(source)
 await page.getByLabel('Fixed pixel dimensions').check()
 await page.getByRole('button',{name:'Restore uploaded image'}).click()
 const canvas=page.getByLabel('Restored pixel art')
 await canvas.waitFor({timeout:30000})
 const matches=await canvas.evaluate(async(el,reference64)=>{
  const img=await createImageBitmap(await (await fetch('data:image/png;base64,'+reference64)).blob())
  const c=new OffscreenCanvas(img.width,img.height),ctx=c.getContext('2d')
  ctx.drawImage(img,0,0);const a=ctx.getImageData(0,0,img.width,img.height).data
  const b=el.getContext('2d').getImageData(0,0,el.width,el.height).data
  return el.width===img.width&&el.height===img.height&&a.every((v,i)=>v===b[i])
 },readFileSync(reference).toString('base64'))
 assert(matches,'Native pixel parity failed')
 const download=page.waitForEvent('download')
 await page.getByRole('button',{name:'Save restored PNG'}).click()
 const saved=await download
 assert.equal(saved.suggestedFilename(),'restored-pixel-art.png')
 assert(readFileSync(await saved.path()).subarray(0,8).equals(Buffer.from([137,80,78,71,13,10,26,10])))
 assert(workers.some(u=>u.includes('pixelRestore.worker')))
 assert.deepEqual(errors,[])
 assert.deepEqual(external,[])
 console.log('PASS real browser: uploaded sprite, worker recovery, exact native RGBA, PNG download, no external requests')
}finally{await browser?.close();await server.close()}
