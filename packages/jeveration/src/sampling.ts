// Sampling algorithm adapted from the Apache-2.0 Jeveration-WebGPU Space,
// linoyts/Jeveration-WebGPU @ 58726ce39396d4ea1f3d516c62319e6c441cb7e3.
// The browser RNG is intentionally not the PyTorch RNG.
export const N_CODES = 128, CODE_DIM = 64, K = 8192, HIDDEN = 2560, CLIP_LEN = 77
export class Rng {
  private a: number; private b: number; private c: number; private d: number
  constructor(seed: number) {
    if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) throw new Error('Seed must be uint32')
    let s = (seed >>> 0) || 1
    const sm = () => {
      s = (s + 0x9e3779b9) >>> 0
      let z = Math.imul(s ^ (s >>> 16), 0x85ebca6b) >>> 0
      z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35) >>> 0
      return (z ^ (z >>> 16)) >>> 0
    }
    this.a = sm(); this.b = sm(); this.c = sm(); this.d = sm()
  }
  u32() {
    const r = Math.imul(((Math.imul(this.b,5)<<7)|(Math.imul(this.b,5)>>>25)),9)>>>0, t=this.b<<9
    this.c^=this.a; this.d^=this.b; this.b^=this.c; this.a^=this.d; this.c^=t
    this.d=(this.d<<11)|(this.d>>>21)
    return r
  }
  uniform() { return (this.u32()+.5)/4294967296 }
  normal() { return Math.sqrt(-2*Math.log(this.uniform()))*Math.cos(2*Math.PI*this.uniform()) }
}
export function randomState(rng: Rng, codebook: Float32Array, mask: Float32Array, rho: number, sigma: number) {
  if (codebook.length!==K*CODE_DIM || mask.length!==CODE_DIM || !(rho>=0&&rho<=1&&sigma>=0&&sigma<=1))
    throw new Error('Invalid random-state assets')
  const state = new Float32Array(N_CODES*CODE_DIM)
  const masked = Array.from({length:N_CODES},()=>rng.uniform()<rho)
  const codes = Array.from({length:N_CODES},()=>rng.u32()%K)
  const a=Math.sqrt(1-sigma*sigma)
  let count=0
  for(let i=0;i<N_CODES;i++){
    if(masked[i])count++
    for(let j=0;j<CODE_DIM;j++)state[i*CODE_DIM+j]=a*(masked[i]?mask[j]:codebook[codes[i]*CODE_DIM+j])+sigma*rng.normal()
  }
  return {state,t:new Float32Array([count/N_CODES])}
}
export function gumbel(rng: Rng) {
  return Float32Array.from({length:N_CODES*K},()=>-Math.log(-Math.log(rng.uniform())))
}
export function sampleCodes(logits: Float32Array, noise: Float32Array) {
  if(logits.length!==N_CODES*K||noise.length!==logits.length)throw new Error('Unexpected image logits shape')
  const codes=new BigInt64Array(N_CODES)
  for(let i=0;i<N_CODES;i++){
    let best=-Infinity,arg=0
    for(let k=0;k<K;k++){
      const v=logits[i*K+k]+noise[i*K+k]
      if(!Number.isFinite(v))throw new Error('Image logits must be finite')
      if(v>best){best=v;arg=k}
    }
    codes[i]=BigInt(arg)
  }
  return codes
}
