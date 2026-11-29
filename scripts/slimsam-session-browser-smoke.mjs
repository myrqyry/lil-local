#!/usr/bin/env node
/** Opt-in real Chromium comparison of reusable SlimSAM sessions and one-shot inference. */
import { spawn } from 'node:child_process'
import { existsSync } from 'node:fs'
import { createServer } from 'node:net'
import { resolve } from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright'

const root = fileURLToPath(new URL('../', import.meta.url))
const port = await new Promise((ok, fail) => {
  const socket = createServer().on('error', fail)
  socket.listen(0, '127.0.0.1', () => {
    const chosen = socket.address().port
    socket.close(() => ok(chosen))
  })
})
const base = `http://127.0.0.1:${port}`
const server = spawn('pnpm', ['--filter', 'playground', 'exec', 'vite', '--host', '127.0.0.1', '--port', String(port), '--strictPort'], {
  cwd: root, detached: true, stdio: 'ignore',
})
let browser
try {
  let ready = false
  for (let attempt = 0; attempt < 120; attempt++) {
    if (server.exitCode !== null) throw new Error('Vite exited before becoming available')
    try { ready = (await fetch(base, { signal: AbortSignal.timeout(500) })).ok } catch { /* startup */ }
    if (ready) break
    await delay(250)
  }
  if (!ready) throw new Error('Vite did not start')
  const binary = [process.env.CHROME_PATH, '/usr/bin/chromium', '/usr/bin/google-chrome-beta', chromium.executablePath()]
    .find(candidate => candidate && existsSync(candidate))
  if (!binary) throw new Error('Chromium not installed; set CHROME_PATH to a Chromium executable')
  browser = await chromium.launch({
    headless: true, executablePath: binary,
    args: ['--no-sandbox', '--disable-dev-shm-usage', '--enable-unsafe-swiftshader', '--use-gl=angle', '--use-angle=swiftshader'],
  })
  const page = await browser.newPage()
  const errors = []
  page.on('pageerror', err => errors.push(err.message))
  page.on('console', message => { if (message.type() === 'error') errors.push(message.text()) })
  await page.goto(base, { waitUntil: 'domcontentloaded' })
  const runtimeModule = '/@fs' + resolve(root, 'packages/image-segmentation/src/runtime.ts')
  const result = await page.evaluate(async (url)=>{
   const {createSlimSamSession,selectSlimSamPoint}=await import(url);
   const canvas=document.createElement('canvas');canvas.width=128;canvas.height=128;
   const ctx=canvas.getContext('2d');ctx.fillStyle='#eee';ctx.fillRect(0,0,128,128);ctx.fillStyle='#b32735';ctx.fillRect(24,24,80,80);
   const a=await new Promise(r=>canvas.toBlob(r,'image/png'));
   ctx.fillStyle='#2377ac';ctx.fillRect(24,24,80,80);
   const b=await new Promise(r=>canvas.toBlob(r,'image/png'));
   async function run(fn){
    const start=performance.now(),regions=await fn(),ms=Math.round(performance.now()-start);
    const masks=[];
    for(const r of regions){const digest=await crypto.subtle.digest('SHA-256',r.data);masks.push({width:r.width,height:r.height,score:r.score,nonzero:r.data.filter(x=>x>0).length,sha256:Array.from(new Uint8Array(digest),x=>x.toString(16).padStart(2,'0')).join('')});}
    return {ms,masks};
   }
   const point={x:64,y:64}, other={x:40,y:50},session=createSlimSamSession(),result={};
   try {
    result.first=await run(()=>session.select(a,point));
    result.repeat=await run(()=>session.select(a,point));
    result.otherPoint=await run(()=>session.select(a,other));
    result.changedImage=await run(()=>session.select(b,point));
    result.replacedRepeat=await run(()=>session.select(b,point));
   }finally{await session.dispose();}
   result.oneShot=await run(()=>selectSlimSamPoint(a,point));
   result.oneShotOther=await run(()=>selectSlimSamPoint(a,other));
   result.oneShotChanged=await run(()=>selectSlimSamPoint(b,point));
   return result;
  }, runtimeModule)
  const same = (a,b) => JSON.stringify(result[a].masks) === JSON.stringify(result[b].masks)
  if (!same('first','repeat') || !same('first','oneShot') ||
      !same('otherPoint','oneShotOther') || !same('changedImage','replacedRepeat') ||
      !same('changedImage','oneShotChanged')) throw new Error('Session and independent masks differ')
  if (Object.values(result).some(r=>!r.masks.length||!r.masks.some(m=>m.nonzero>0))) throw new Error('No nonempty mask')
  if (errors.length) throw new Error('Browser errors: ' + JSON.stringify(errors))
  console.log(JSON.stringify(result,null,2))
} finally {
  await browser?.close()
  try { process.kill(-server.pid, 'SIGTERM') } catch { /* exited already */ }
}
