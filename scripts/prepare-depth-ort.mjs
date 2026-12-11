#!/usr/bin/env node
/** Self-host the ORT pair from the exact Transformers.js dependency used by Lil Local depth. */
import {createRequire} from 'node:module'
import {createHash} from 'node:crypto'
import {mkdir,copyFile,readFile} from 'node:fs/promises'
import {dirname,resolve,join} from 'node:path'
import {fileURLToPath} from 'node:url'

const root=fileURLToPath(new URL('../',import.meta.url))
const require=createRequire(resolve(root,'packages/depth-estimation/package.json'))
const transformersEntry=require.resolve('@huggingface/transformers')
const viaTransformers=createRequire(transformersEntry)
const distribution=dirname(viaTransformers.resolve('onnxruntime-web/webgpu'))
const destination=join(root,'apps/playground/public/ort')
await mkdir(destination,{recursive:true})
for(const name of ['ort-wasm-simd-threaded.asyncify.mjs','ort-wasm-simd-threaded.asyncify.wasm']){
  const original=join(distribution,name)
  const local=join(destination,name)
  await copyFile(original,local)
  const src=createHash('sha256').update(await readFile(original)).digest('hex')
  const dst=createHash('sha256').update(await readFile(local)).digest('hex')
  if(src!==dst)throw new Error('ONNX runtime asset copy verification failed: '+name)
  console.log('Verified local ONNX runtime',name,(await readFile(local)).byteLength,'bytes')
}

// Neural resonator uses the playground's explicit WASM-only entry point.
const playgroundRequire=createRequire(resolve(root,'apps/playground/package.json'))
const resonatorDistribution=dirname(playgroundRequire.resolve('onnxruntime-web/wasm'))
const resonatorDestination=join(root,'apps/playground/public/resonator-ort')
await mkdir(resonatorDestination,{recursive:true})
for(const name of ['ort-wasm-simd-threaded.mjs','ort-wasm-simd-threaded.wasm']){
  const original=join(resonatorDistribution,name),local=join(resonatorDestination,name)
  await copyFile(original,local)
  if(createHash('sha256').update(await readFile(original)).digest('hex')!==createHash('sha256').update(await readFile(local)).digest('hex'))throw new Error('Resonator runtime asset copy verification failed')
}

// Jeveration uses the playground's exact WebGPU ORT distribution, isolated
// from the Transformers.js runtime version used by depth.
const jeverationDistribution=dirname(playgroundRequire.resolve('onnxruntime-web/webgpu'))
const jeverationDestination=join(root,'apps/playground/public/jeveration-ort')
await mkdir(jeverationDestination,{recursive:true})
for(const variant of ['jsep','asyncify','jspi']){
 for(const ext of ['mjs','wasm']){
  const name='ort-wasm-simd-threaded.'+variant+'.'+ext
  const original=join(jeverationDistribution,name),local=join(jeverationDestination,name)
  await copyFile(original,local)
  if(createHash('sha256').update(await readFile(original)).digest('hex')!==createHash('sha256').update(await readFile(local)).digest('hex'))throw new Error('Jeveration runtime asset copy verification failed')
 }
}
