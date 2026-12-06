import { P2LPlayer } from './assets/p2l.js'

export const MAX_MODEL_BYTES = 64 * 1024 * 1024
export function validateModelBytes(bytes) {
  if (!(bytes instanceof Uint8Array) || bytes.length < 32 || bytes.length > MAX_MODEL_BYTES ||
      ![80, 50, 76, 82, 84, 0, 0, 0].every((v,i) => bytes[i] === v))
    throw new Error('Choose a valid local .p2lrt model (64 MiB maximum)')
  return bytes
}
export function modelLocation(value, base) {
  const url = new URL(value, base)
  if (!['http:', 'https:'].includes(url.protocol) || url.origin !== new URL(base).origin ||
      url.username || url.password || !url.pathname.toLowerCase().endsWith('.p2lrt'))
    throw new Error('Model URL must be a same-origin .p2lrt file')
  return url.href
}
export const normalizeLevel = value => Number.isFinite(value) ? Math.min(1, Math.max(0, value)) : 0
const vowelIds = {aa:'ParamA',ih:'ParamI',ou:'ParamU',ee:'ParamE',oh:'ParamO'}
export function vowelTargets(ranges,lips,shape,weight) {
  const selected=Object.hasOwn(vowelIds,shape)?vowelIds[shape]:null
  return ranges.filter(p=>Object.values(vowelIds).includes(p.id)&&!lips.includes(p.id)&&
    [p.min,p.max,p.default].every(Number.isFinite)&&p.min<=p.default&&p.default<=p.max)
    .map(p=>({id:p.id,value:p.default+(p.id===selected?normalizeLevel(weight)*(p.max-p.default):0)}))
}
export function speechTargets(ranges,lips,active,level) {
  const ids=lips.length?lips:['ParamMouthOpenY']
  return ranges.filter(p=>ids.includes(p.id)&&[p.min,p.max,p.default].every(Number.isFinite)&&p.min<=p.default&&p.default<=p.max)
    .map(p=>({id:p.id,value:p.default+(active?normalizeLevel(level)*(p.max-p.default):0),weight:active?1:0}))
}
function describeClipInfo(rt,rig,clips){
  const out=rt.p2l_alloc(12)
  try{
    return clips.map((clip,i)=>{
      if(!rt.p2l_clip_info(rig,i,out,0,out+4,0,0))return clip
      const duration=new Float32Array(rt.memory.buffer,out,1)[0]
      return {...clip,duration:Number.isFinite(duration)&&duration>0?duration:0,looping:new Uint8Array(rt.memory.buffer,out+4,1)[0]!==0}
    })
  }finally{rt.p2l_dealloc(out,12)}
}
function lipRoles(rt,rig,ids) {
  const name=new TextEncoder().encode('LipSync\0'),at=rt.p2l_alloc(name.length)
  try {
    new Uint8Array(rt.memory.buffer,at,name.length).set(name)
    const count=rt.p2l_role_parameters(rig,at,0,0)
    if(count>ids.length)throw new Error('Invalid LipSync role')
    if(!count)return []
    const out=rt.p2l_alloc(count*4)
    try{
      if(rt.p2l_role_parameters(rig,at,out,count)!==count)throw new Error('Invalid LipSync role')
      const indices=Array.from(new Uint32Array(rt.memory.buffer,out,count))
      if(indices.some(i=>i>=ids.length))throw new Error('Invalid LipSync index')
      return indices.map(i=>ids[i])
    }finally{rt.p2l_dealloc(out,count*4)}
  }finally{rt.p2l_dealloc(at,name.length)}
}
export async function readModelResponse(response) {
  if (!response.ok || !response.body) throw new Error('Model could not be read')
  const reader = response.body.getReader()
  const chunks = []
  let total = 0
  try {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      total += value.length
      if (total > MAX_MODEL_BYTES) throw new Error('Model exceeds 64 MiB')
      chunks.push(value)
    }
  } finally { await reader.cancel().catch(() => {}); reader.releaseLock() }
  const bytes = new Uint8Array(total)
  let offset = 0
  for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.length }
  return validateModelBytes(bytes)
}
export async function openPlayer(canvas, bytes, { signal } = {}) {
  validateModelBytes(bytes)
  const response = await fetch(new URL('./assets/p2l_runtime.wasm', import.meta.url), { signal, credentials:'same-origin' })
  if (!response.ok) throw new Error('Local PSD2Live runtime is unavailable')
  const { instance } = await WebAssembly.instantiate(await response.arrayBuffer(), {})
  const rt = instance.exports
  if (rt.p2l_abi_version() !== 0x10004) throw new Error('Unexpected PSD2Live ABI')
  if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')
  let player
  try {
    player = await P2LPlayer.fromBytes(canvas, rt, bytes)
    if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')
    if (!player.width || !player.height || !Number.isFinite(player.width + player.height)) throw new Error('Invalid character canvas')
    const describe = (ids, label) => ids.map((id,i) => ({id, name:player.string(label(player.rig,i)) || id}))
    const clips = describeClipInfo(rt,player.rig,describe(player.clips, rt.p2l_clip_name))
    const expressions = describe(player.expressions, rt.p2l_expression_name)
    const ranges=player.parameterRanges()
    const lips=lipRoles(rt,player.rig,player.parameters)
    const indices=new Map(player.parameters.map((id,i)=>[id,i]))
    const lipRanges=ranges.filter(p=>(lips.length?lips:['ParamMouthOpenY']).includes(p.id))
    let repeatedClip=null,gestureClip=null
    const gestureState=rt.p2l_alloc(4)
    let disposed = false, running = false, raf = 0, last = 0, hostVisible=true
    const pause = () => { running=false; cancelAnimationFrame(raf); raf=0; last=0 }
    const draw = now => {
      if (!running || disposed) return
      try {
        if(repeatedClip&&rt.p2l_clip_finished(player.rig))player.play(repeatedClip)
        if(gestureClip!==null){
          // A one-shot must release the layer rather than hold its final pose.
          // Only layer 1 is reserved for host gestures.
          const finished=rt.p2l_layer_state(player.rig,1,0,0,0,gestureState)&&new Uint8Array(rt.memory.buffer,gestureState,1)[0]!==0
          if(finished){rt.p2l_play_layer(player.rig,1,-1,0);gestureClip=null}
        }
        player.update(last ? Math.min(.1,(now-last)/1000) : 0)
        player.draw()
        if (rt.p2l_rig_failure(player.rig)) throw new Error('PSD2Live rig evaluation failed')
        last=now
        raf=requestAnimationFrame(draw)
      } catch (error) { pause(); canvas.dispatchEvent(new CustomEvent('p2l-error',{detail:String(error)})) }
    }
    const resume = () => { hostVisible=true; if(!disposed && !running && !document.hidden){running=true;raf=requestAnimationFrame(draw)} }
    const onVisibility = () => document.hidden ? pause() : hostVisible && resume()
    const contextLost = event => { event.preventDefault(); pause(); canvas.dispatchEvent(new CustomEvent('p2l-error',{detail:'WebGL context lost; reopen the model'})) }
    document.addEventListener('visibilitychange',onVisibility)
    canvas.addEventListener('webglcontextlost',contextLost)
    const dispose = () => {
      if(disposed)return
      disposed=true;pause()
      document.removeEventListener('visibilitychange',onVisibility)
      canvas.removeEventListener('webglcontextlost',contextLost)
      rt.p2l_dealloc(gestureState,4)
      player.dispose()
      player.gl.getExtension('WEBGL_lose_context')?.loseContext()
    }
    if(!document.hidden)resume()
    return { clips, expressions, pause:()=>{hostVisible=false;pause()}, resume, dispose,
      play:(id,repeat=false)=>{
        if(disposed)return
        const clip=clips.find(x=>x.id===id)
        repeatedClip=repeat&&clip&&!clip.looping&&clip.duration>=.25?clip.id:null
        player.play(clip?.id??null)
      },
      gesture:(id,weight)=>{
        if(disposed)return
        const clip=clips.find(x=>x.id===id&&!x.looping&&x.duration>0&&x.duration<=8)
        const strength=normalizeLevel(weight)
        if(!clip||!strength){rt.p2l_play_layer(player.rig,1,-1,0);gestureClip=null;return}
        rt.p2l_set_layer_weight(player.rig,1,strength)
        if(rt.p2l_play_layer(player.rig,1,player.clips.indexOf(clip.id),1))gestureClip=clip.id
      },
      speech:(active,level)=>{
        if(disposed)return
        // Disable the upstream max-composed lip behaviour. Clip and expression
        // values now yield to the host only while speech owns the aperture.
        rt.p2l_behaviors(player.rig,7)
        if(!lipRanges.length)return
        for(const {id,value,weight} of speechTargets(lipRanges,lips,active===true,level))
          rt.p2l_set_parameter_override(player.rig,indices.get(id),value,weight)
      },
      expression:id=>{if(!disposed)player.expression(id && expressions.some(x=>x.id===id)?id:null)},
      mouth:value=>{if(!disposed)player.lipSync(normalizeLevel(value))},
      articulation:(shape,weight)=>{
        if(disposed)return
        const active=Object.hasOwn(vowelIds,shape)&&normalizeLevel(weight)>0
        for(const {id,value} of vowelTargets(ranges,lips,shape,weight))
          rt.p2l_set_parameter_override(player.rig,indices.get(id),value,active?1:0)
      },
      look:(x,y)=>{if(!disposed)player.lookAt(normalizeLevel((x+1)/2)*2-1,normalizeLevel((y+1)/2)*2-1)},
    }
  } catch(error) {
    if(player?.rig)player.dispose()
    canvas.getContext('webgl')?.getExtension('WEBGL_lose_context')?.loseContext()
    throw error
  }
}
