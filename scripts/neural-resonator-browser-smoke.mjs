import assert from 'node:assert/strict'
import {preview} from 'vite'
import {chromium} from 'playwright'
import {resolve} from 'node:path'
import {readFile} from 'node:fs/promises'
const dir=process.argv[2]
assert.ok(dir,'Provide local converted neural resonator models directory')
const server=await preview({root:resolve('apps/playground'),configFile:false,preview:{host:'127.0.0.1',port:0,strictPort:true}})
let browser
try{
 const origin='http://127.0.0.1:'+server.httpServer.address().port
 browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||'/usr/bin/chromium',args:['--disable-dev-shm-usage']})
 const page=await browser.newPage({acceptDownloads:true})
 const errors=[],external=[]
 page.on('pageerror',e=>errors.push(e.message))
 await page.route('**/*',async route=>{
  const url=route.request().url()
  if(url.startsWith(origin)||url.startsWith('blob:')||url.startsWith('data:'))await route.continue()
  else{external.push(url);await route.abort()}
 })
 await page.goto(origin)
 await page.getByRole('searchbox',{name:'Search models'}).fill('Neural Resonator')
 const button=page.getByRole('button',{name:/Open Neural Resonator/})
 await button.click()
 await page.getByLabel('Encoder ONNX').setInputFiles(resolve(dir,'encoder.onnx'))
 await page.getByLabel('Decoder ONNX').setInputFiles(resolve(dir,'decoder.onnx'))
 await page.getByRole('button',{name:'Load local models · WASM'}).click()
 await page.getByText('Ready · local WASM',{exact:true}).waitFor({timeout:60000})
 await page.getByRole('button',{name:'Predict & generate strike'}).click()
 await page.getByTestId('resonator-output').waitFor({timeout:60000})
 const first=await page.getByTestId('resonator-output').textContent()
 console.log('BROWSER_FIRST',first)
 assert.match(first,/Impulse energy:/)
 const sample=await page.locator('[data-testid=resonator-output] audio').evaluate(async a=>{
   const bytes=await (await fetch(a.src)).arrayBuffer(),v=new DataView(bytes)
   let energy=0,nonzero=0
   for(let i=44;i+1<bytes.byteLength;i+=2){const x=v.getInt16(i,true)/32768;energy+=x*x;if(x)nonzero++}
   return {energy,nonzero,bytes:bytes.byteLength}
 })
 assert.ok(sample.energy>1e-7&&sample.nonzero>100&&sample.bytes>96000)
 await page.getByRole('slider',{name:/Density/}).fill('0.5')
 await page.getByRole('button',{name:'Predict & generate strike'}).click()
 await page.getByTestId('resonator-output').waitFor({timeout:60000})
 const second=await page.getByTestId('resonator-output').textContent()
 assert.notEqual(first,second)
 const pending=page.waitForEvent('download')
 await page.getByRole('button',{name:'Export PGM'}).click()
 const d=await pending
 const mask=await readFile(await d.path())
 assert.equal(mask.length,4109);assert.equal(mask.subarray(0,13).toString(),'P5\n64 64\n255\n')
 if(process.env.RESONATOR_EVIDENCE){await d.saveAs(process.env.RESONATOR_EVIDENCE+'/browser-mask.pgm');await page.screenshot({path:process.env.RESONATOR_EVIDENCE+'/browser-instrument.png',fullPage:true})}
 assert.deepEqual(errors,[])
 assert.deepEqual(external,[])
 console.log('RESONATOR_REAL_BROWSER_PASS',JSON.stringify({sample,first,second,external:external.length}))
}finally{await browser?.close();await new Promise(r=>server.httpServer.close(r))}
