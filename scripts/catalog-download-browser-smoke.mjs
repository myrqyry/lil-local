#!/usr/bin/env node
// Real Chromium + Cache Storage. Network intercepted with tiny test bytes;
// never start actual inference or fetch multi-GB model checkpoints.
import assert from 'node:assert/strict'
import {chromium} from 'playwright'
const origin=process.env.LIL_LOCAL_STYLE_URL??'http://127.0.0.1:5195/'
const browser=await chromium.launch({executablePath:process.env.CHROMIUM_PATH||'/usr/bin/chromium',headless:true,args:['--no-sandbox']})
try{
 const page=await browser.newPage({viewport:{width:1440,height:900},reducedMotion:'reduce'}),requests=[],errors=[]
 page.on('pageerror',e=>errors.push(e.message))
 await page.route('https://huggingface.co/**',async route=>{
  const url=route.request().url();requests.push(url)
  if(url.includes('DINOv2-ViT-S14-LiteRT/resolve/main/dinov2_s_fp16.tflite'))return route.fulfill({body:Buffer.from([0,0,0,0,84,70,76,51]),headers:{'access-control-allow-origin':'*','content-type':'application/octet-stream','content-length':'8'}})
  if(url.includes('/Jeveration-int8-ONNX/resolve/'))return route.fulfill({body:Buffer.from('incorrect model bytes'),headers:{'access-control-allow-origin':'*','content-type':'application/octet-stream'}})
  return route.abort('blockedbyclient')
 })
 await page.goto(origin);await page.locator('.compact-model').first().waitFor();const total=await page.locator('.compact-model').count();const supported=await page.locator('.compact-action').filter({hasText:/^Download$/}).count();assert.ok(supported>80)
 assert.equal(requests.length,0)
 const search=page.getByRole('searchbox',{name:'Search models'});await search.fill('DINOv2 ViT-S/14')
 const row=page.locator('.compact-model').first();await row.getByRole('button',{name:/^Download DINOv2/}).click();await row.getByRole('button',{name:/^Load DINOv2/}).waitFor()
 assert.equal(await page.locator('#model-tool').isVisible(),false);assert.equal(requests.length,1)
 await page.reload();await search.fill('DINOv2 ViT-S/14');await row.getByRole('button',{name:/^Load DINOv2/}).waitFor()
 await page.getByRole('button',{name:'Downloaded',exact:true}).click();assert.equal(await page.locator('.compact-model').count(),1);assert.equal(requests.length,1)
 await page.getByRole('button',{name:'All models',exact:true}).click();await search.fill('Jeveration');await row.getByRole('button',{name:/^Download Jeveration/}).waitFor();await row.getByRole('button',{name:/^Open Jeveration/}).waitFor()
 page.once('dialog',d=>d.dismiss());await row.getByRole('button',{name:/^Download Jeveration/}).click();assert.equal(requests.length,1)
 page.once('dialog',d=>d.accept());await row.getByRole('button',{name:/^Download Jeveration/}).click();await page.getByText(/Download failed:/).waitFor();await row.getByRole('button',{name:/^Download Jeveration/}).waitFor()
 assert.equal(requests.length,2);assert.ok(requests[1].includes('/resolve/687b4fe9993ade3525b54056708406152333bd27/assets/codebook_std.bin'))
 await row.getByRole('button',{name:/^Open Jeveration/}).click();await page.getByLabel('Jeveration model directory').waitFor();assert.equal(requests.length,2);assert.deepEqual(errors,[])
 console.log(`PASS: ${supported}/${total} entries expose managed Download, real Cache Storage persistence/reload, no inference, pinned Jeveration rejection and local import preserved`)
}finally{await browser.close()}
