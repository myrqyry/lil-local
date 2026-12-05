// Explicit local browser qualification; requires a compatible Symphonia WASM and Ogg fixture.
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { createServer } from 'vite'
import { chromium } from 'playwright'

const [wasmPath, fixturePath, referencePath] = process.argv.slice(2)
assert.ok(wasmPath && fixturePath, 'provide WASM and an Ogg Vorbis fixture')
const wasm = Array.from(await readFile(wasmPath))
const audio = Array.from(await readFile(fixturePath))
const reference = referencePath ? Array.from(await readFile(referencePath)) : null
const server = await createServer({
  configFile: false,
  server: {host:'127.0.0.1', port:0},
  plugins:[{name:'portable-audio-test-page',configureServer(server){
    server.middlewares.use('/portable-audio-test',(_req,res)=>{
      res.setHeader('Content-Type','text/html')
      res.end('<!doctype html><title>Local PCM test</title>')
    })
  }}],
})
let browser
try {
  await server.listen()
  const origin='http://127.0.0.1:'+server.httpServer.address().port
  browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined})
  const page=await browser.newPage()
  const errors=[]
  const external=[]
  page.on('pageerror',e=>errors.push(String(e)))
  await page.route('**/*',route=>{
    if(route.request().url().startsWith(origin+'/'))return route.continue()
    external.push(route.request().url());return route.abort()
  })
  await page.goto(origin+'/portable-audio-test')
  const result=await page.evaluate(async({wasm,audio,reference})=>{
    const {decodePortablePcm,decodeAudioFile,downmixToMono,logMelSpectrogram}=await import('/packages/nemotron-asr/src/index.ts')
    const module=new Uint8Array(wasm), bytes=new Uint8Array(audio)
    const native=await decodePortablePcm(bytes,module)
    if(bytes.length!==audio.length || module.length!==wasm.length)throw new Error('caller buffers detached')
    const browser=await new OfflineAudioContext(1,1,native.rate).decodeAudioData(bytes.slice().buffer)
    const frames=native.pcm.length/native.channels
    if(native.channels!==browser.numberOfChannels || (!reference && frames!==browser.length))throw new Error('format mismatch: '+JSON.stringify({frames,browserFrames:browser.length,channels:native.channels,browserChannels:browser.numberOfChannels,rate:native.rate}))
    const ref=reference?new DataView(new Uint8Array(reference).buffer):null
    if(ref&&ref.byteLength!==native.pcm.length*2)throw new Error('independent reference frame mismatch')
    let max=0
    const channels=Array.from({length:native.channels},(_,c)=>{
      const data=new Float32Array(frames)
      for(let i=0;i<frames;i++){
        data[i]=native.pcm[i*native.channels+c]
        max=Math.max(max,Math.abs(data[i]-(ref?ref.getInt16((i*native.channels+c)*2,true)/32768:browser.getChannelData(c)[i])))
      }
      return data
    })
    for(const [bad,budget] of [[new Uint8Array([1,2,3]),undefined],[bytes,1]]){
      let rejected=false
      try{await decodePortablePcm(bad,module,{maxSamples:budget})}catch{rejected=true}
      if(!rejected)throw new Error('invalid or oversized input accepted')
    }
    const controller=new AbortController()
    const pending=decodePortablePcm(bytes,module,{signal:controller.signal})
    controller.abort()
    let aborted=false
    try{await pending}catch(e){aborted=e.name==='AbortError'}
    if(!aborted)throw new Error('abort not propagated')
    const again=await decodePortablePcm(bytes,module)
    if(again.pcm.length!==native.pcm.length)throw new Error('retry failed')
    const file=new File([bytes], 'tone.ogg', {type:'audio/ogg'})
    const pcm=await decodeAudioFile(file,{moduleBytes:module})
    if(Math.abs(pcm.length-frames*16000/native.rate)>=1)throw new Error('ASR frame mismatch: '+JSON.stringify({actual:pcm.length,expected:frames*16000/native.rate}))
    if(native.rate===16000){const mono=downmixToMono(channels);if(pcm.some((v,i)=>v!==mono[i]))throw new Error('ASR downmix mismatch')}
    const mel=logMelSpectrogram(pcm)
    const webPcm=await decodeAudioFile(file)
    let resampleRms=null,melRms=null
    if(native.rate!==16000){
      if(webPcm.length!==pcm.length)throw new Error('resampling reference frame mismatch')
      let sum=0
      for(let i=0;i<pcm.length;i++)sum+=(pcm[i]-webPcm[i])**2
      resampleRms=Math.sqrt(sum/pcm.length)
      const webMel=logMelSpectrogram(webPcm)
      if(webMel.data.length!==mel.data.length)throw new Error('mel shape mismatch')
      sum=0
      for(let i=0;i<mel.data.length;i++)sum+=(mel.data[i]-webMel.data[i])**2
      melRms=Math.sqrt(sum/mel.data.length)
    }
    if(!mel.data.every(Number.isFinite))throw new Error('nonfinite mel')
    return {frames,browserFrames:browser.length,channels:native.channels,rate:native.rate,maxAbs:max,asrSamples:pcm.length,melFrames:mel.frames,resampleRms,melRms}
  },{wasm,audio,reference})
  assert.deepEqual(errors,[])
  assert.deepEqual(external,[])
  assert.ok(result.maxAbs<=(reference?1.6e-5:3.1e-5),JSON.stringify(result))
  console.log(JSON.stringify(result))
  if(result.resampleRms!==null){assert.ok(result.resampleRms<=1e-4,'resampler drift');assert.ok(result.melRms<=0.01,'mel drift')}
  console.log('Local worker PCM, input ownership, invalid/budget rejection, abort and retry passed')
}finally{await browser?.close();await server.close()}
