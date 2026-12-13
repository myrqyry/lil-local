import { useEffect, useRef, useState } from 'react'
import type { DepthFrame } from '@lil-local/inference-core'
import { buildDepthScene, encodeDepthSceneGlb, type DepthScene } from './depthScene'

const VERTEX = `#version 300 es
in vec3 position;
in vec3 color;
uniform vec3 camera;
uniform float aspect;
uniform float sourceAspect;
out vec3 rgb;
void main(){
  vec3 p=position+vec3(0.,0.,2.);
  float c=cos(camera.x),s=sin(camera.x);
  p=vec3(c*p.x+s*p.z,p.y,-s*p.x+c*p.z);
  c=cos(camera.y);s=sin(camera.y);
  p=vec3(p.x,c*p.y-s*p.z,s*p.y+c*p.z)-vec3(0.,0.,2.);
  float f=1.7320508*camera.z*min(1.,aspect/sourceAspect);
  gl_Position=vec4(p.x*f/aspect,p.y*f,-1.020202*p.z-.2020202,-p.z);
  gl_PointSize=3.;
  rgb=color;
}`
const FRAGMENT = `#version 300 es
precision mediump float;
in vec3 rgb;
out vec4 pixel;
void main(){pixel=vec4(rgb,1.);}`

type Draw = (yaw:number,pitch:number,zoom:number,mode:'mesh'|'points')=>void
function renderer(canvas: HTMLCanvasElement, scene: DepthScene): { draw: Draw; dispose:()=>void } {
  const gl=canvas.getContext('webgl2',{alpha:false,antialias:true})
  if(!gl)throw new Error('WebGL 2 preview unavailable; GLB export is still available')
  const shaders: WebGLShader[]=[]
  const buffers: WebGLBuffer[]=[]
  const program=gl.createProgram()
  if(!program)throw new Error('Could not create preview program')
  const dispose=()=>{
    for(const b of buffers)gl.deleteBuffer(b)
    for(const s of shaders)gl.deleteShader(s)
    gl.deleteProgram(program)
  }
  try {
    for(const [type,source] of [[gl.VERTEX_SHADER,VERTEX],[gl.FRAGMENT_SHADER,FRAGMENT]] as const){
      const shader=gl.createShader(type)
      if(!shader)throw new Error('Could not create preview shader')
      shaders.push(shader);gl.shaderSource(shader,source);gl.compileShader(shader)
      if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS))throw new Error('Preview shader: '+gl.getShaderInfoLog(shader))
      gl.attachShader(program,shader)
    }
    gl.linkProgram(program)
    if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw new Error('Could not link preview')
    const makeBuffer=()=>{
      const b=gl.createBuffer()
      if(!b)throw new Error('Could not allocate preview buffer')
      buffers.push(b);return b
    }
    const positions=makeBuffer(),colors=makeBuffer(),indices=makeBuffer()
    gl.bindBuffer(gl.ARRAY_BUFFER,positions);gl.bufferData(gl.ARRAY_BUFFER,scene.positions,gl.STATIC_DRAW)
    gl.bindBuffer(gl.ARRAY_BUFFER,colors);gl.bufferData(gl.ARRAY_BUFFER,scene.colors,gl.STATIC_DRAW)
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,indices);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,scene.indices,gl.STATIC_DRAW)
    const position=gl.getAttribLocation(program,'position'),color=gl.getAttribLocation(program,'color')
    const camera=gl.getUniformLocation(program,'camera'),aspect=gl.getUniformLocation(program,'aspect')
    const sourceAspect=gl.getUniformLocation(program,'sourceAspect')
    if(position<0||color<0||!camera||!aspect||!sourceAspect)throw new Error('Invalid preview shader interface')
    return {dispose,draw(yaw,pitch,zoom,mode){
      gl.viewport(0,0,canvas.width,canvas.height)
      gl.clearColor(.07,.08,.10,1);gl.clearDepth(1)
      gl.enable(gl.DEPTH_TEST);gl.disable(gl.BLEND)
      gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT)
      gl.useProgram(program)
      gl.uniform3f(camera,yaw*Math.PI/180,pitch*Math.PI/180,zoom)
      gl.uniform1f(aspect,canvas.width/canvas.height)
      gl.uniform1f(sourceAspect,scene.provenance.sourceWidth/scene.provenance.sourceHeight)
      gl.bindBuffer(gl.ARRAY_BUFFER,positions)
      gl.enableVertexAttribArray(position);gl.vertexAttribPointer(position,3,gl.FLOAT,false,0,0)
      gl.bindBuffer(gl.ARRAY_BUFFER,colors)
      gl.enableVertexAttribArray(color);gl.vertexAttribPointer(color,3,gl.UNSIGNED_BYTE,true,0,0)
      if(mode==='mesh'&&scene.indices.length){
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,indices)
        gl.drawElements(gl.TRIANGLES,scene.indices.length,gl.UNSIGNED_INT,0)
      }else gl.drawArrays(gl.POINTS,0,scene.positions.length/3)
      gl.flush()
    }}
  }catch(error){dispose();throw error}
}

/** Explicit still-image postprocessing, using the exact source pixels and depth result. */
export function DepthScenePanel({depth,image}:{depth:DepthFrame;image:ImageData}) {
  const canvas=useRef<HTMLCanvasElement>(null)
  const draw=useRef<Draw|null>(null)
  const [scene,setScene]=useState<DepthScene|null>(null)
  const [ordering,setOrdering]=useState<'higher-near'|'higher-far'|''>(
    depth.nearFarConvention==='unknown'?'':depth.nearFarConvention)
  const [edge,setEdge]=useState(.2)
  const [mode,setMode]=useState<'mesh'|'points'>('mesh')
  const [yaw,setYaw]=useState(0),[pitch,setPitch]=useState(0),[zoom,setZoom]=useState(1)
  const [error,setError]=useState(''),[previewError,setPreviewError]=useState('')
  useEffect(()=>{
    if(!scene||!canvas.current)return
    const element=canvas.current
    let r: ReturnType<typeof renderer>|undefined
    const lost=(event:Event)=>{event.preventDefault();draw.current=null;setPreviewError('Preview context lost; rebuild the surface or export GLB')}
    try{
      r=renderer(element,scene)
      draw.current=r.draw
      setPreviewError('')
    }catch(issue){setPreviewError(issue instanceof Error?issue.message:String(issue))}
    element.addEventListener('webglcontextlost',lost)
    return ()=>{element.removeEventListener('webglcontextlost',lost);draw.current=null;r?.dispose()}
  },[scene])
  useEffect(()=>{draw.current?.(yaw,pitch,zoom,mode)},[scene,yaw,pitch,zoom,mode])
  const build=()=>{
    setError('')
    try{
      if(!ordering)throw new Error('Select which depth values are nearer')
      const next=buildDepthScene(depth,image,{ordering,edgeThreshold:edge})
      setScene(next);setMode(next.indices.length?'mesh':'points');setYaw(0);setPitch(0);setZoom(1)
    }catch(issue){setScene(null);setError(issue instanceof Error?issue.message:String(issue))}
  }
  const download=()=>{
    if(!scene)return
    setError('')
    try{
      const bytes=encodeDepthSceneGlb(scene,mode)
      const url=URL.createObjectURL(new Blob([bytes],{type:'model/gltf-binary'}))
      const a=document.createElement('a');a.href=url;a.download='lil-local-'+mode+'.glb';a.click()
      setTimeout(()=>URL.revokeObjectURL(url),1000)
    }catch(issue){setError(issue instanceof Error?issue.message:String(issue))}
  }
  return <section aria-label="Local depth scene" className="space-y-3 rounded-xl border border-outline-variant p-4">
    <h3 className="font-semibold">Depth Scene · visible-surface 3D</h3>
    <p className="text-xs text-on-surface-variant">Local colored geometry from this image and its depth map. Relative scale and assumed camera; no reconstruction behind objects.</p>
    <label className="block text-sm">Depth ordering
      <select aria-label="Depth ordering" value={ordering} onChange={e=>{setOrdering(e.target.value as typeof ordering);setScene(null)}}
        className="mt-1 block w-full rounded-lg border border-outline-variant bg-surface p-2">
        <option value="">Choose near/far explicitly</option><option value="higher-near">Brighter is nearer</option><option value="higher-far">Brighter is farther</option>
      </select>
    </label>
    <label className="block text-sm">Depth edge threshold · {edge.toFixed(2)}
      <input aria-label="Depth edge threshold" className="block w-full" type="range" min=".02" max="1" step=".01" value={edge}
        onChange={e=>{setEdge(Number(e.target.value));setScene(null)}}/>
    </label>
    <button disabled={!ordering} onClick={build} type="button" className="rounded-xl bg-primary px-4 py-2 text-on-primary disabled:opacity-50">Build 3D surface</button>
    {error&&<p role="alert" className="text-sm text-error">{error}</p>}
    {scene&&<>
      <p role="status" className="text-xs text-on-surface-variant">{scene.positions.length/3} points · {scene.indices.length/3} triangles · arbitrary units</p>
      <canvas ref={canvas} width={640} height={420} aria-label="Depth scene 3D preview" className="w-full rounded-lg bg-black"/>
      {previewError&&<p role="alert" className="text-sm text-error">{previewError}</p>}
      <div className="flex flex-wrap gap-2">
        {(['mesh','points'] as const).map(value=><button key={value} type="button" aria-pressed={mode===value}
          disabled={value==='mesh'&&!scene.indices.length} onClick={()=>setMode(value)}
          className="rounded-lg border border-outline-variant px-3 py-2 disabled:opacity-50">{value==='mesh'?'Surface mesh':'Point cloud'}</button>)}
        <button type="button" onClick={()=>{setYaw(0);setPitch(0);setZoom(1)}} className="rounded-lg border border-outline-variant px-3 py-2">Reset view</button>
      </div>
      <div className="grid gap-2 sm:grid-cols-3">
        <label className="text-sm">Orbit · {yaw}°<input aria-label="Scene orbit" className="block w-full" type="range" min="-60" max="60" value={yaw} onChange={e=>setYaw(Number(e.target.value))}/></label>
        <label className="text-sm">Pitch · {pitch}°<input aria-label="Scene pitch" className="block w-full" type="range" min="-35" max="35" value={pitch} onChange={e=>setPitch(Number(e.target.value))}/></label>
        <label className="text-sm">Zoom · {zoom.toFixed(2)}<input aria-label="Scene zoom" className="block w-full" type="range" min=".4" max="1.5" step=".05" value={zoom} onChange={e=>setZoom(Number(e.target.value))}/></label>
      </div>
      <button type="button" onClick={download} className="rounded-xl border border-outline-variant px-4 py-2">Download {mode==='mesh'?'mesh':'point cloud'} GLB</button>
    </>}
  </section>
}
