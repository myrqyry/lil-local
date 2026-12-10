import assert from 'node:assert/strict'
import {preview} from 'vite'
import {chromium} from 'playwright'
import {resolve} from 'node:path'
import {readFile} from 'node:fs/promises'
const file=process.argv[2]
assert.ok(file,'Provide a local synthetic noisy speech WAV')
const server=await preview({root:resolve('apps/playground'),configFile:false,preview:{host:'127.0.0.1',port:0,strictPort:true}})
let browser
try{
 const origin='http://127.0.0.1:'+server.httpServer.address().port
 browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||'/usr/bin/chromium',args:['--disable-dev-shm-usage']})
 const page=await browser.newPage({acceptDownloads:true})
 const errors=[],external=[]
 page.on('pageerror',e=>errors.push(e.message))
 page.on('console',m=>{if(m.type()==='error')console.log('BROWSER_CONSOLE',m.text().slice(0,350))})
 await page.route('**/*',async route=>{
  const url=route.request().url()
  if(url.startsWith(origin+'/')||url.startsWith('blob:')||url.startsWith('data:'))await route.continue()
  else{external.push(url);await route.abort()}
 })
 await page.goto(origin)
 await page.getByRole('searchbox',{name:'Search models'}).fill('GTCRN')
 await page.getByRole('button',{name:/Open GTCRN/}).click()
 await page.getByLabel('Speech WAV',{exact:true}).setInputFiles(resolve(file))
 await page.getByRole('button',{name:'Load local GTCRN · WASM'}).click()
 await page.getByText('Ready · local WASM',{exact:true}).waitFor({timeout:65000})
 await page.getByRole('button',{name:'Enhance speech',exact:true}).click()
 await page.getByTestId('gtcrn-output').waitFor({timeout:65000})
 const download=page.waitForEvent('download')
 await page.getByRole('button',{name:'Download enhanced WAV'}).click()
 const out=await download
 const raw=await readFile(await out.path())
 const input=await readFile(file)
 assert.equal(raw.toString('ascii',0,4),'RIFF')
 assert.equal(raw.readUInt32LE(24),16000)
 assert.equal(raw.readUInt16LE(22),1)
 assert.ok(Math.abs(raw.length-input.length)<3200)
 const samples=(b)=>Array.from({length:(b.length-44)/2},(_,i)=>b.readInt16LE(44+i*2)/32768)
 const x=samples(input),y=samples(raw)
 const rms=(v)=>Math.sqrt(v.reduce((s,x)=>s+x*x,0)/v.length)
 const before=rms(x.slice(8000,14000)),after=rms(y.slice(8000,14000))
 assert.ok(after<before*.8,{before,after})
 assert.ok(rms(y.slice(16000,-16000))>.001)
 assert.notDeepEqual(raw,input)
 assert.deepEqual(errors,[])
 assert.deepEqual(external,[])
 if(process.env.GTCRN_EVIDENCE)await out.saveAs(process.env.GTCRN_EVIDENCE+'/gtcrn-browser.wav')
 await page.getByRole('button',{name:'Unload',exact:true}).click()
 await page.getByText('Runtime released.',{exact:true}).waitFor()
 assert.equal(await page.getByTestId('gtcrn-output').count(),0)
 console.log('GTCRN_REAL_BROWSER_PASS',JSON.stringify({inputSeconds:x.length/16000,outputSeconds:y.length/16000,noiseRmsBefore:before,noiseRmsAfter:after,external:external.length}))
}finally{await browser?.close();await new Promise(r=>server.httpServer.close(r))}
