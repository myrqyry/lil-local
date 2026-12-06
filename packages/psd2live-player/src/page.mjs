import { openPlayer, readModelResponse, modelLocation, MAX_MODEL_BYTES, validateModelBytes } from './player.mjs'
const $ = id => document.getElementById(id)
const stage=$('stage'),status=$('status'),motion=$('motion'),expression=$('expression'),mouth=$('mouth')
const controls=$('controls'),input=$('model'),close=$('close'),show=$('show')
const params=new URLSearchParams(location.search)
const embedded=params.get('embed')==='1' && window.parent!==window
const clean=params.get('clean')==='1'
let player=null,abort=null,serial=0,retired=false
const setStatus=text=>{status.textContent=text;stage.dataset.status=text}
function choices(select,values){select.replaceChildren(new Option('None',''));for(const item of values)select.add(new Option(item.name,item.id))}
function retire(){
  serial++;abort?.abort();abort=null
  player?.dispose();player=null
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
    if(event.source!==window.parent||event.origin!==location.origin||event.data?.type!=='p2l:model')return
    if(!(event.data.bytes instanceof ArrayBuffer))return
    void load(async()=>new Uint8Array(event.data.bytes))
  })
  window.parent.postMessage({type:'p2l:ready'},location.origin)
}else if(params.has('model')){
  void load(async signal=>readModelResponse(await fetch(modelLocation(params.get('model'),location.href),{signal,redirect:'error',credentials:'same-origin'})))
}
window.addEventListener('pagehide',()=>{retired=true;retire()})
