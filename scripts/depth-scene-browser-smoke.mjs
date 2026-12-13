#!/usr/bin/env node
/** Actual still-image model -> visible-surface viewer -> GLB. Model bytes supplied locally. */
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync, mkdirSync, writeFileSync, existsSync } from 'node:fs'
import { resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { spawn } from 'node:child_process'
import { createServer } from 'node:net'
import { setTimeout as delay } from 'node:timers/promises'
import { chromium } from 'playwright'

const root=fileURLToPath(new URL('../',import.meta.url))
const [modelDir,outputDir]=process.argv.slice(2)
assert(modelDir&&outputDir&&process.argv.length===4,'Usage: depth-scene-browser-smoke.mjs PINNED_Q8_MODEL_DIR OUTPUT_DIR')
const output=resolve(outputDir)
mkdirSync(output,{recursive:true})
const catalog=JSON.parse(readFileSync(resolve(root,'packages/depth-estimation/src/asset-catalog.json'),'utf8'))
const entry=catalog.find(x=>x.repo==='onnx-community/depth-anything-v2-small')
const manifest=entry.variants.find(x=>x.id==='q8').files
const prefix='https://huggingface.co/'+entry.repo+'/resolve/'+entry.revision+'/'
const pinned=new Map()
for(const asset of manifest){
  const path=resolve(modelDir,asset.name),data=readFileSync(path)
  assert.equal(data.length,asset.bytes)
  assert.equal(createHash('sha256').update(data).digest('hex'),asset.sha256)
  pinned.set(prefix+asset.name,{path,type:asset.name.endsWith('.json')?'application/json':'application/octet-stream'})
}
const port=await new Promise((ok,fail)=>{
  const socket=createServer().on('error',fail)
  socket.listen(0,'127.0.0.1',()=>{const p=socket.address().port;socket.close(()=>ok(p))})
})
const origin='http://127.0.0.1:'+port
const server=spawn('pnpm',['--filter','playground','exec','vite','preview','--host','127.0.0.1','--port',String(port),'--strictPort'],{cwd:root,detached:true,stdio:'ignore'})
let browser
function inspectGlb(path,expectedMode){
  const b=readFileSync(path)
  assert.equal(b.readUInt32LE(0),0x46546c67)
  assert.equal(b.readUInt32LE(4),2)
  assert.equal(b.readUInt32LE(8),b.length)
  const jsonSize=b.readUInt32LE(12)
  assert.equal(b.readUInt32LE(16),0x4e4f534a)
  const doc=JSON.parse(b.subarray(20,20+jsonSize).toString())
  const start=28+jsonSize
  assert.equal(b.readUInt32LE(start-4),0x004e4942)
  assert.equal(b.readUInt32LE(start-8),b.length-start)
  assert.equal(doc.meshes[0].primitives[0].mode,expectedMode)
  assert.equal(doc.extras.geometry,'relative-depth-visible-surface')
  assert.equal(doc.extras.units,'arbitrary')
  assert.equal(doc.extras.sourceWidth,384)
  assert.equal(doc.extras.sourceHeight,256)
  assert.equal(doc.extras.orderingAssumed,true)
  const pos=doc.accessors[0],col=doc.accessors[1]
  assert(pos.count>100 && pos.count===col.count)
  assert(pos.max[2]>pos.min[2],'Real inference must produce nonconstant depth geometry')
  for(const acc of doc.accessors){
    const view=doc.bufferViews[acc.bufferView],n=acc.type==='VEC3'?3:1
    assert.equal(view.byteLength,acc.count*n*4)
    assert(view.byteOffset+view.byteLength<=b.length-start)
    for(let i=0;i<acc.count*n;i++){
      const at=start+view.byteOffset+4*i
      if(acc.componentType===5125)assert(b.readUInt32LE(at)<pos.count)
      else{
        const v=b.readFloatLE(at)
        assert(Number.isFinite(v))
        if(acc===col)assert(v>=0&&v<=1)
      }
    }
  }
  return {bytes:b.length,points:pos.count,triangles:expectedMode===4?doc.accessors[2].count/3:0,depthRange:[pos.min[2],pos.max[2]],model:doc.extras.modelId,backend:doc.extras.backend}
}
try{
  for(let i=0;i<120;i++){
    if(server.exitCode!==null)throw Error('Preview exited')
    try{if((await fetch(origin,{signal:AbortSignal.timeout(500)})).ok)break}catch{}
    if(i===119)throw Error('Preview did not become ready')
    await delay(250)
  }
  browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_PATH||'/usr/bin/chromium',args:['--disable-dev-shm-usage','--enable-unsafe-swiftshader']})
  const page=await browser.newPage({acceptDownloads:true,viewport:{width:1440,height:1000}})
  const errors=[],requested=[],blocked=[]
  page.on('pageerror',e=>errors.push(e.message))
  await page.route('**/*',async route=>{
    const url=route.request().url()
    if(url.startsWith(origin+'/'))return route.continue()
    if(pinned.has(url)){
      const asset=pinned.get(url)
      requested.push(url)
      return route.fulfill({status:200,path:asset.path,contentType:asset.type,headers:{'access-control-allow-origin':'*'}})
    }
    blocked.push(url);return route.abort()
  })
  await page.goto(origin,{waitUntil:'domcontentloaded'})
  await page.getByRole('button',{name:'Open Depth Anything V2 Small',exact:true}).click({timeout:30000})
  // Generated scene fixture, no personal photos or remote image uploads.
  const png=await page.evaluate(()=>{
    const canvas=document.createElement('canvas');canvas.width=384;canvas.height=256
    const g=canvas.getContext('2d')
    const grad=g.createLinearGradient(0,0,0,256)
    grad.addColorStop(0,'#91b7d3');grad.addColorStop(.58,'#e3d7b8');grad.addColorStop(.59,'#5d7550');grad.addColorStop(1,'#343b29')
    g.fillStyle=grad;g.fillRect(0,0,384,256)
    g.fillStyle='#6c5245';g.fillRect(34,100,132,103);g.fillStyle='#b68d58';g.fillRect(42,107,117,78)
    for(let i=0;i<6;i++){g.fillStyle='#443a30';g.fillRect(47+i*19,114,11,60)}
    g.fillStyle='#363e46';g.beginPath();g.ellipse(263,218,80,14,0,0,Math.PI*2);g.fill()
    const ball=g.createRadialGradient(240,122,3,267,158,72);ball.addColorStop(0,'#fff2d9');ball.addColorStop(.5,'#e36f4b');ball.addColorStop(1,'#603724')
    g.fillStyle=ball;g.beginPath();g.arc(267,158,65,0,Math.PI*2);g.fill()
    return canvas.toDataURL('image/png').split(',')[1]
  })
  const bytes=Buffer.from(png,'base64')
  writeFileSync(resolve(output,'source.png'),bytes)
  const input=page.getByLabel('Image for local vision analysis')
  await input.setInputFiles({name:'synthetic-room.png',mimeType:'image/png',buffer:bytes})
  await page.getByRole('button',{name:'Analyze selected image locally',exact:true}).click()
  await page.waitForFunction(()=>[...document.querySelectorAll('[role=status]')].some(e=>['Image analyzed locally','Image analysis failed'].includes(e.textContent)),null,{timeout:90000})
  assert(await page.getByText('Image analyzed locally',{exact:true}).count(),await page.locator('[role=alert]').allTextContents())
  const section=page.getByLabel('Local depth scene',{exact:true})
  await section.waitFor()
  assert(await section.getByRole('button',{name:'Build 3D surface'}).isDisabled(),'Unknown ordering must be explicit')
  await section.getByLabel('Depth ordering',{exact:true}).selectOption('higher-near')
  await section.getByRole('button',{name:'Build 3D surface'}).click()
  const canvas=section.getByLabel('Depth scene 3D preview')
  await canvas.waitFor()
  assert.equal(await section.locator('[role=alert]').count(),0)
  await delay(200)
  const front=await canvas.screenshot({path:resolve(output,'surface-front.png')})
  await section.getByLabel('Scene orbit').focus()
  await section.getByLabel('Scene orbit').press('End')
  await delay(200)
  const orbit=await canvas.screenshot({path:resolve(output,'surface-orbit.png')})
  assert(!front.equals(orbit),'Orbit did not change rendered canvas')
  let download=page.waitForEvent('download')
  await section.getByRole('button',{name:'Download mesh GLB'}).click()
  await (await download).saveAs(resolve(output,'surface.glb'))
  const mesh=inspectGlb(resolve(output,'surface.glb'),4)
  await section.getByRole('button',{name:'Point cloud',exact:true}).click()
  await delay(150)
  const points=await canvas.screenshot({path:resolve(output,'points-orbit.png')})
  assert(!orbit.equals(points),'Point mode did not change rendered canvas')
  download=page.waitForEvent('download')
  await section.getByRole('button',{name:'Download point cloud GLB'}).click()
  await (await download).saveAs(resolve(output,'points.glb'))
  const point=inspectGlb(resolve(output,'points.glb'),0)
  assert.equal(mesh.points,point.points)
  await input.setInputFiles({name:'different.png',mimeType:'image/png',buffer:bytes})
  assert.equal(await section.count(),0,'Changing image must clear prior geometry')
  assert.equal(errors.length,0,errors.join('; '))
  for(const key of pinned.keys())assert(requested.includes(key),'Pinned model asset not consumed: '+key)
  const result={mesh,point,actualInference:true,orbitChanged:true,pointModeChanged:true,staleSceneCleared:true,blockedExternalRequests:blocked,localModelAssets:requested}
  writeFileSync(resolve(output,'receipt.json'),JSON.stringify(result,null,2)+'\n')
  console.log(JSON.stringify(result,null,2))
}finally{
  await browser?.close()
  try{process.kill(-server.pid,'SIGTERM')}catch{}
}
