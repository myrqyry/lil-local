import assert from 'node:assert/strict'
import {preview} from 'vite'
import {chromium} from 'playwright'
import {resolve,join} from 'node:path'
import {readFile} from 'node:fs/promises'
const server=await preview({root:resolve('apps/playground'),configFile:false,preview:{host:'127.0.0.1',port:0,strictPort:true}})
let browser
try{
 const origin='http://127.0.0.1:'+server.httpServer.address().port
 browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||'/usr/bin/chromium',args:['--disable-dev-shm-usage']})
 const context=await browser.newContext({acceptDownloads:true,serviceWorkers:'block'})
 const page=await context.newPage()
 const errors=[],external=[]
 page.on('pageerror',e=>errors.push(e.message))
 page.on('console',m=>{if(m.type()==='error')console.log('BROWSER_CONSOLE',m.text().slice(0,350))})
 await context.route('**/*',async route=>{
  const url=route.request().url()
  if(url.startsWith(origin+'/')||url.startsWith('blob:')||url.startsWith('data:'))await route.continue()
  else{external.push(url);await route.abort()}
 })
 await page.goto(origin)
 await page.getByRole('searchbox',{name:'Search models'}).fill('Supertonic 3')
 await page.getByRole('button',{name:/Open Supertonic 3/}).click()
 await page.getByRole('button',{name:'Load local Supertonic · WASM'}).click()
 await page.getByText('Ready · local WASM',{exact:true}).waitFor({timeout:125000})
 await page.getByLabel('Speech prompt').fill('The weather is lovely today.')
 async function generate(name){
  await page.getByRole('button',{name:'Generate speech',exact:true}).click()
  await page.getByTestId('supertonic-output').waitFor({timeout:125000})
  const receipt=await page.getByTestId('supertonic-status').textContent()
  const download=page.waitForEvent('download')
  await page.getByRole('button',{name:'Download WAV',exact:true}).click()
  const d=await download,raw=await readFile(await d.path())
  assert.equal(raw.toString('ascii',0,4),'RIFF');assert.equal(raw.readUInt32LE(24),44100)
  assert.equal(raw.readUInt16LE(22),1);assert.equal(raw.readUInt16LE(34),16)
  assert.equal(raw.readUInt32LE(40),raw.length-44)
  let peak=0,energy=0
  for(let i=44;i<raw.length;i+=2){const x=raw.readInt16LE(i)/32768;peak=Math.max(peak,Math.abs(x));energy+=x*x}
  const seconds=(raw.length-44)/88200
  assert.ok(seconds>.3&&seconds<20&&peak>.001&&peak<.892&&energy>0)
  console.log('REAL_SUPERTONIC',JSON.stringify({name,seconds,peak,receipt}))
  if(process.env.SUPERTONIC_EVIDENCE)await d.saveAs(join(process.env.SUPERTONIC_EVIDENCE,'browser-'+name+'.wav'))
  return {raw,seconds}
 }
 const first=await generate('en0'),repeat=await generate('en0-repeat')
 assert.deepEqual(first.raw,repeat.raw,'Fixed seed should repeat identical PCM')
 await page.getByRole('combobox',{name:'Speaker',exact:true}).selectOption('9')
 const other=await generate('en9')
 assert.notDeepEqual(other.raw,first.raw)
 await page.getByRole('combobox',{name:'Speaker',exact:true}).selectOption('0')
 await page.getByRole('slider',{name:/Speed/}).fill('1.5')
 const fast=await generate('en-fast')
 assert.ok(fast.seconds<first.seconds*.9,'Faster speed must shorten utterance')
 await page.getByRole('slider',{name:/Speed/}).fill('1')
 await page.getByRole('slider',{name:/Denoising steps/}).fill('3')
 const steps=await generate('en-steps3')
 assert.notDeepEqual(steps.raw,first.raw)
 await page.getByRole('slider',{name:/Denoising steps/}).fill('5')
 await page.getByRole('spinbutton',{name:/Seed/}).fill('43')
 const seeded=await generate('en-seed43');assert.notDeepEqual(seeded.raw,first.raw)
 await page.getByRole('combobox',{name:'Language',exact:true}).selectOption('es')
 await page.getByLabel('Speech prompt').fill('Hola, hoy hace un día precioso.')
 await generate('es0')
 await page.getByLabel('Speech prompt').fill('The weather is lovely today. '.repeat(7).trim())
 await page.getByRole('button',{name:'Generate speech',exact:true}).click()
 await page.getByRole('button',{name:'Cancel',exact:true}).click()
 await page.getByText('Cancelled. Reload to continue.',{exact:true}).waitFor()
 assert.equal(await page.getByTestId('supertonic-output').count(),0)
 await page.getByRole('button',{name:'Load local Supertonic · WASM'}).click()
 await page.getByText('Ready · local WASM',{exact:true}).waitFor({timeout:125000})
 await page.getByRole('button',{name:'Unload',exact:true}).click()
 await page.getByText('Runtime released.',{exact:true}).waitFor()
 assert.equal(await page.getByTestId('supertonic-output').count(),0)
 assert.deepEqual(errors,[]);assert.deepEqual(external,[])
 console.log('SUPERTONIC_REAL_BROWSER_PASS',JSON.stringify({repeat:true,speaker:true,speed:true,steps:true,seed:true,spanish:true,cancel:true,reload:true,external:external.length}))
}finally{await browser?.close();await new Promise(r=>server.httpServer.close(r))}
