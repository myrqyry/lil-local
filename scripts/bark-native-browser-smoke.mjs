import assert from 'node:assert/strict'
import {preview} from 'vite'
import {chromium} from 'playwright'
import {resolve} from 'node:path'
import {readFile} from 'node:fs/promises'
const root=resolve('apps/playground')
const server=await preview({root,configFile:resolve(root,'vite.config.ts'),preview:{host:'127.0.0.1',port:0,strictPort:true}})
let browser
try{
 const origin='http://127.0.0.1:'+server.httpServer.address().port
 assert.equal(process.env.LIL_LOCAL_BARK,'1','Explicit opt-in required')
 // Confirm foreign-origin rejection without forwarding a speech request.
 assert.equal((await fetch(origin+'/api/lil-local/bark/speech',{method:'POST',headers:{Origin:'https://example.org','Content-Type':'application/json'},body:'{}'})).status,403)
 browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||'/usr/bin/chromium',args:['--disable-dev-shm-usage']})
 const page=await browser.newPage({acceptDownloads:true})
 const errors=[],external=[],posts=[]
 page.on('pageerror',e=>errors.push(e.message))
 page.on('response',r=>{if(r.url()===origin+'/api/lil-local/bark/speech')posts.push(r.status())})
 await page.route('**/*',async route=>{
  const url=route.request().url()
  if(url.startsWith(origin+'/')||url.startsWith('blob:')||url.startsWith('data:'))await route.continue()
  else{external.push(url);await route.abort()}
 })
 await page.goto(origin)
 await page.getByRole('searchbox',{name:'Search models'}).fill('Bark Small')
 await page.getByRole('button',{name:/Open Bark Small/}).click()
 await page.getByRole('button',{name:'Connect local Bark'}).click()
 await page.getByText('Connected · local native Bark service',{exact:true}).waitFor({timeout:10000})
 const picker=page.locator('select').filter({has:page.locator('option[value="en_speaker_0"]')})
 await picker.waitFor({timeout:10000})
 assert.deepEqual(await picker.locator('option').evaluateAll(options=>options.map(o=>o.value)),['default','en_speaker_0','en_speaker_1'])
 const generate=page.getByRole('button',{name:'Generate speech'})
 const output=page.getByTestId('bark-output')
 async function speech(voice){
  await picker.selectOption(voice)
  await generate.click()
  await output.waitFor({timeout:50000})
  return await output.locator('audio').evaluate(async a=>{
   const b=await (await fetch(a.src)).arrayBuffer(),v=new DataView(b)
   let peak=0,nonzero=0
   for(let i=44;i+1<b.byteLength;i+=2){const x=v.getInt16(i,true);peak=Math.max(peak,Math.abs(x));if(x)nonzero++}
   const sha=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',b)),x=>x.toString(16).padStart(2,'0')).join('')
   return {sha,peak,nonzero,bytes:b.byteLength,rate:v.getUint32(24,true)}
  })
 }
 const a=await speech('en_speaker_0')
 const b=await speech('en_speaker_1')
 assert.notEqual(a.sha,b.sha)
 for(const x of [a,b])assert.ok(x.nonzero>2400&&x.peak<=29205&&x.rate===24000)
 const download=page.waitForEvent('download')
 await page.getByRole('link',{name:'Download WAV'}).click()
 const file=await download
 assert.equal((await readFile(await file.path())).length,b.bytes)
 // Real decoded media element playback, then Stop removes it.
 await output.locator('audio').evaluate(a=>a.play())
 await page.waitForFunction(()=>document.querySelector('[data-testid=bark-output] audio')?.currentTime>.15)
 await page.getByRole('button',{name:'Stop',exact:true}).click()
 await output.waitFor({state:'detached'})
 await page.getByLabel('Speech prompt').fill('The first day of winter arrived, and everyone in the little village gathered around the fire to tell stories and celebrate their friendship.')
 const request=page.waitForRequest(r=>r.url()===origin+'/api/lil-local/bark/speech')
 await generate.click()
 await request
 await page.getByRole('button',{name:'Stop',exact:true}).click()
 await page.getByText('Stopped.',{exact:true}).waitFor()
 await page.getByLabel('Speech prompt').fill('Hello from lil-local.')
 const c=await speech('default')
 assert.ok(c.nonzero>2400)
 if(process.env.BARK_EVIDENCE)await page.screenshot({path:process.env.BARK_EVIDENCE+'/lil-bark-browser.png',fullPage:true})
 assert.deepEqual(errors,[])
 assert.deepEqual(external,[])
 console.log('LIL_BARK_REAL_BROWSER_PASS',JSON.stringify({a,b,c,posts,external:external.length}))
}finally{await browser?.close();await new Promise(r=>server.httpServer.close(r))}
