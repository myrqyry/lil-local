import { openPlayer, readModelResponse, modelLocation, MAX_MODEL_BYTES, validateModelBytes } from './player.mjs'
const $ = id => document.getElementById(id)
const stage=$('stage'),status=$('status'),motion=$('motion'),expression=$('expression'),mouth=$('mouth')
const controls=$('controls'),input=$('model'),close=$('close'),show=$('show')
const params=new URLSearchParams(location.search)
const embedded=params.get('embed')==='1' && window.parent!==window
const performanceMode=embedded&&params.get('performance')==='1'
let lastExpression=null,lastMotion=null,lastMotionToken=null,lastRepeat=false,lastGesture=null,lastGestureWeight=0
const clean=params.get('clean')==='1'
let player=null,abort=null,serial=0,retired=false
const setStatus=text=>{status.textContent=text;stage.dataset.status=text;if(embedded)window.parent.postMessage({type:'p2l:status',text},location.origin)}
function choices(select,values){select.replaceChildren(new Option('None',''));for(const item of values)select.add(new Option(item.name,item.id))}
function retire(){
  serial++;abort?.abort();abort=null
  player?.dispose();player=null;lastExpression=null;lastMotion=null;lastMotionToken=null;lastRepeat=false;lastGesture=null;lastGestureWeight=0
  stage.replaceChildren()
  choices(motion,[]);choices(expression,[]);mouth.value='0'
  motion.disabled=expression.disabled=mouth.disabled=close.disabled=true
  input.disabled=false
}
async function load(read){
  retire();const id=serial,controller=new AbortController();abort=controller
  setStatus('Loading local character…');input.disabled=true
  const canvas=document.createElement('canvas');stage.replaceChildren(canvas)
  canvas.addEventListener('p2l-error',e=>{if(id===serial){const message=e.detail;retire();setStatus(message)}})
  let candidate
  try{
    const bytes=validateModelBytes(await read(controller.signal))
    if(id!==serial||retired)return
    candidate=await openPlayer(canvas,bytes,{signal:controller.signal})
    if(id!==serial||retired){candidate.dispose();return}
    player=candidate
    choices(motion,player.clips);choices(expression,player.expressions)
    motion.disabled=expression.disabled=mouth.disabled=close.disabled=false
    canvas.addEventListener('pointermove',e=>{
      const r=canvas.getBoundingClientRect()
      if(r.width&&r.height)player?.look((e.clientX-r.left)/r.width*2-1,1-(e.clientY-r.top)/r.height*2)
    })
    canvas.addEventListener('pointerleave',()=>player?.look(0,0))
    if(params.get('motion')){const clip=player.clips.find(x=>x.id===params.get('motion')||x.name===params.get('motion'));if(clip){motion.value=clip.id;player.play(clip.id)}}
    if(params.get('expression')){const expr=player.expressions.find(x=>x.id===params.get('expression')||x.name===params.get('expression'));if(expr){expression.value=expr.id;player.expression(expr.id)}}
    setStatus('Ready · '+player.clips.length+' motions · '+player.expressions.length+' expressions')
    if(embedded)window.parent.postMessage({type:'p2l:loaded',expressions:player.expressions,clips:player.clips},location.origin)
  }catch(error){
    if(id===serial&&!retired){retire();setStatus(String(error))}
  }finally{if(id===serial){input.disabled=false;abort=null}}
}
input.onchange=()=>{
  const file=input.files?.[0];input.value=''
  if(!file)return
  void load(async()=>{if(file.size>MAX_MODEL_BYTES)throw new Error('Model exceeds 64 MiB');return new Uint8Array(await file.arrayBuffer())})
}
motion.onchange=()=>player?.play(motion.value||null)
expression.onchange=()=>player?.expression(expression.value||null)
mouth.oninput=()=>player?.mouth(Number(mouth.value))
close.onclick=()=>{retire();setStatus('Character unloaded')}
$('hide').onclick=()=>{controls.hidden=true;show.hidden=false}
show.onclick=()=>{show.hidden=true;controls.hidden=false}
if(clean){controls.hidden=true;show.hidden=true}
if(embedded){
  input.hidden=true
  window.addEventListener('message',event=>{
    if(event.source!==window.parent||event.origin!==location.origin)return
    if(event.data?.type==='p2l:model'&&event.data.bytes instanceof ArrayBuffer){
      void load(async()=>new Uint8Array(event.data.bytes))
    }else if(performanceMode&&player&&event.data?.type==='p2l:cue'){
      const {mouth:level,expression:id}=event.data
      if(typeof event.data.speechActive==='boolean')player.speech(event.data.speechActive,typeof level==='number'?level:0)
      else player.mouth(typeof level==='number'?level:0)
      player.articulation(typeof event.data.vowel==='string'?event.data.vowel:null, typeof event.data.vowelWeight==='number'?event.data.vowelWeight:0)
      if(Object.hasOwn(event.data,'motion')){
        const clip=typeof event.data.motion==='string'&&player.clips.some(c=>c.id===event.data.motion)?event.data.motion:null
        const token=Number.isSafeInteger(event.data.motionToken)?event.data.motionToken:null
        const repeat=event.data.repeatMotion===true
        if(clip!==lastMotion||token!==lastMotionToken||repeat!==lastRepeat){
          lastMotion=clip;lastMotionToken=token;lastRepeat=repeat;player.play(clip,repeat)
        }
      }
      if(Object.hasOwn(event.data,'gesture')){
        const id=typeof event.data.gesture==='string'?event.data.gesture:null
        const weight=typeof event.data.gestureWeight==='number'&&Number.isFinite(event.data.gestureWeight)?Math.max(0,Math.min(1,event.data.gestureWeight)):0
        if(id!==lastGesture||weight!==lastGestureWeight){lastGesture=id;lastGestureWeight=weight;player.gesture(id,weight)}
      }
      if(Array.isArray(event.data.gaze)&&event.data.gaze.length===2)
        player.look(...event.data.gaze.map(n=>typeof n==='number'&&Number.isFinite(n)?Math.max(-1,Math.min(1,n)):0))
      if(id!==lastExpression){
        lastExpression=typeof id==='string'?id:null
        player.expression(lastExpression)
      }
    }else if(performanceMode&&player&&event.data?.type==='p2l:visibility'){
      if(event.data.visible===true)player.resume()
      else player.pause()
    }
  })
  window.parent.postMessage({type:'p2l:ready'},location.origin)
}else if(params.has('model')){
  void load(async signal=>readModelResponse(await fetch(modelLocation(params.get('model'),location.href),{signal,redirect:'error',credentials:'same-origin'})))
}
window.addEventListener('pagehide',()=>{retired=true;retire()})
