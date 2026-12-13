import type { DepthFrame } from '@lil-local/inference-core'

type Ordering = 'higher-near' | 'higher-far'
type ImagePixels = { width: number; height: number; data: Uint8ClampedArray }
export type DepthScene = {
  positions: Float32Array
  colors: Uint8Array
  indices: Uint32Array
  provenance: {
    geometry: 'relative-depth-visible-surface'
    units: 'arbitrary'
    modelId: string
    backend: DepthFrame['backend']
    sourceWidth: number
    sourceHeight: number
    timestampMs: number
    ordering: Ordering
    orderingAssumed: boolean
    edgeThreshold: number
    verticalFovDegrees: number
  }
}

const dimension = (v: number) => Number.isSafeInteger(v) && v > 0
const finiteUnit = (v: number) => Number.isFinite(v) && v >= 0 && v <= 1

/** A bounded, single-view relief. No inferred hidden surfaces or metric scale. */
export function buildDepthScene(
  depth: DepthFrame, image: ImagePixels,
  options: { ordering?: Ordering; edgeThreshold?: number; maxSide?: number } = {},
): DepthScene {
  const { width, height, sourceWidth, sourceHeight, sourceToDepthUv: uv } = depth
  if (!dimension(width) || !dimension(height) || width * height > 4_194_304 ||
    depth.data.length !== width * height || !depth.data.every(finiteUnit))
    throw new Error('Invalid normalized depth data')
  if (!dimension(image.width) || !dimension(image.height) || image.width * image.height > 4_194_304 ||
    image.width !== sourceWidth || image.height !== sourceHeight || image.data.length !== sourceWidth * sourceHeight * 4)
    throw new Error('Depth and source image dimensions must match')
  if (![uv.scaleX, uv.scaleY, uv.offsetX, uv.offsetY].every(Number.isFinite) ||
      uv.scaleX <= 0 || uv.scaleY <= 0 || uv.offsetX < 0 || uv.offsetY < 0 ||
      uv.offsetX + uv.scaleX > 1.000001 || uv.offsetY + uv.scaleY > 1.000001)
    throw new Error('Unsupported source-to-depth coverage')
  const ordering = options.ordering ?? depth.nearFarConvention
  if (ordering !== 'higher-near' && ordering !== 'higher-far')
    throw new Error('Choose an explicit depth ordering')
  const edgeThreshold = options.edgeThreshold ?? .2
  const maxSide = options.maxSide ?? 128
  if (!finiteUnit(edgeThreshold) || !dimension(maxSide) || maxSide < 2 || maxSide > 256)
    throw new Error('Invalid geometry sampling options')
  const ratio = Math.min(1, maxSide / Math.max(sourceWidth, sourceHeight))
  const cols = Math.max(1, Math.round(sourceWidth * ratio))
  const rows = Math.max(1, Math.round(sourceHeight * ratio))
  const positions: number[] = [], colors: number[] = [], indices: number[] = []
  const ids = new Int32Array(cols * rows).fill(-1)
  const samples = new Float32Array(cols * rows)
  const tangent = Math.tan(Math.PI / 6)
  for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) {
    const u = (x + .5) / cols, v = (y + .5) / rows
    const color = (Math.floor(v * sourceHeight) * sourceWidth + Math.floor(u * sourceWidth)) * 4
    if (image.data[color + 3] < 255) continue // do not invent opaque geometry for transparency
    const dx = Math.min(width - 1, Math.floor((u * uv.scaleX + uv.offsetX) * width))
    const dy = Math.min(height - 1, Math.floor((v * uv.scaleY + uv.offsetY) * height))
    const value = depth.data[dy * width + dx]
    const distance = 1 + 2 * (ordering === 'higher-near' ? 1 - value : value)
    const slot = y * cols + x
    ids[slot] = positions.length / 3
    samples[slot] = value
    positions.push((2*u-1)*tangent*sourceWidth/sourceHeight*distance, (1-2*v)*tangent*distance, -distance)
    colors.push(image.data[color], image.data[color+1], image.data[color+2])
  }
  if (!positions.length) throw new Error('No opaque source samples for geometry')
  const triangle = (a: number, b: number, c: number) => {
    if ([a,b,c].some(i=>ids[i]<0)) return
    const values = [samples[a],samples[b],samples[c]]
    if (Math.max(...values)-Math.min(...values) <= edgeThreshold) indices.push(ids[a],ids[b],ids[c])
  }
  for (let y=0;y<rows-1;y++) for (let x=0;x<cols-1;x++) {
    const a=y*cols+x,b=a+1,c=a+cols,d=c+1
    triangle(a,c,b); triangle(b,c,d)
  }
  return {
    positions: new Float32Array(positions), colors: new Uint8Array(colors), indices: new Uint32Array(indices),
    provenance: {geometry:'relative-depth-visible-surface', units:'arbitrary', modelId:depth.modelId,
      backend:depth.backend, sourceWidth, sourceHeight, timestampMs:depth.timestampMs, ordering,
      orderingAssumed:depth.nearFarConvention !== ordering, edgeThreshold, verticalFovDegrees:60},
  }
}

/** Self-contained GLB with linear vertex colors and unlit material. */
export function encodeDepthSceneGlb(scene: DepthScene, mode: 'mesh' | 'points'): Uint8Array<ArrayBuffer> {
  if (mode !== 'mesh' && mode !== 'points') throw new Error('Invalid export mode')
  const count = scene.positions.length / 3
  if (!Number.isInteger(count) || count < 1 || scene.colors.length !== count*3 ||
      !scene.positions.every(Number.isFinite) ||
      (mode==='mesh' && (!scene.indices.length || scene.indices.length%3 || scene.indices.some(i=>i>=count))))
    throw new Error('Invalid or empty geometry for export')
  const min=[Infinity,Infinity,Infinity],max=[-Infinity,-Infinity,-Infinity]
  for(let i=0;i<scene.positions.length;i++) {
    const c=i%3
    min[c]=Math.min(min[c],scene.positions[i]);max[c]=Math.max(max[c],scene.positions[i])
  }
  const posBytes=count*12, colorBytes=count*12, indexBytes=mode==='mesh'?scene.indices.byteLength:0
  const views=[{buffer:0,byteOffset:0,byteLength:posBytes,target:34962},
    {buffer:0,byteOffset:posBytes,byteLength:colorBytes,target:34962}]
  const accessors: object[]=[
    {bufferView:0,componentType:5126,count,type:'VEC3',min,max},
    {bufferView:1,componentType:5126,count,type:'VEC3'}]
  if(mode==='mesh'){
    views.push({buffer:0,byteOffset:posBytes+colorBytes,byteLength:indexBytes,target:34963})
    accessors.push({bufferView:2,componentType:5125,count:scene.indices.length,type:'SCALAR'})
  }
  const primitive={attributes:{POSITION:0,COLOR_0:1},mode:mode==='mesh'?4:0,material:0,
    ...(mode==='mesh'?{indices:2}:{})}
  const document={asset:{version:'2.0',generator:'Lil Local visible-surface export'},
    extensionsUsed:['KHR_materials_unlit'],extensionsRequired:['KHR_materials_unlit'],
    scene:0,scenes:[{nodes:[0]}],nodes:[{mesh:0}],meshes:[{primitives:[primitive]}],
    materials:[{doubleSided:true,pbrMetallicRoughness:{baseColorFactor:[1,1,1,1]},extensions:{KHR_materials_unlit:{}}}],
    buffers:[{byteLength:posBytes+colorBytes+indexBytes}],bufferViews:views,accessors,extras:scene.provenance}
  const json=new TextEncoder().encode(JSON.stringify(document)), padded=(json.length+3)&~3
  const total=28+padded+posBytes+colorBytes+indexBytes
  const bytes=new Uint8Array(total), view=new DataView(bytes.buffer)
  view.setUint32(0,0x46546c67,true);view.setUint32(4,2,true);view.setUint32(8,total,true)
  view.setUint32(12,padded,true);view.setUint32(16,0x4e4f534a,true)
  bytes.fill(32,20,20+padded);bytes.set(json,20)
  view.setUint32(20+padded,posBytes+colorBytes+indexBytes,true);view.setUint32(24+padded,0x004e4942,true)
  let offset=28+padded
  for(const n of scene.positions){view.setFloat32(offset,n,true);offset+=4}
  for(const byte of scene.colors){
    const s=byte/255
    view.setFloat32(offset,s<=.04045?s/12.92:((s+.055)/1.055)**2.4,true);offset+=4
  }
  if(mode==='mesh')for(const i of scene.indices){view.setUint32(offset,i,true);offset+=4}
  return bytes
}
