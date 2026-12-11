// Reuse the browser package's exact RNG and tokenizer for native qualification.
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {createReadStream,readFileSync,statSync,writeFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {Rng,randomState,gumbel,CLIP_LEN} from '../packages/jeveration/src/sampling.ts'
import {sourcePromptIds} from './jeveration-source-prompt.mjs'
import {Tokenizer} from '../packages/jeveration/node_modules/@huggingface/tokenizers/dist/tokenizers.mjs'
const [directory,out,prompt='a small red cabin beside a turquoise lake, mountains and pine trees, digital illustration',mode]=process.argv.slice(2)
assert(directory&&out&&prompt.trim()&&prompt.length<=8192)
assert(mode===undefined||mode==='--source','Invalid input mode')
const manifest=JSON.parse(readFileSync(new URL('../packages/jeveration/src/assets.json',import.meta.url),'utf8'))
for(const a of manifest.assets){
 const path=resolve(directory,a.path),hash=createHash(a.sha256?'sha256':'sha1')
 assert.equal(statSync(path).size,a.bytes)
 if(!a.sha256)hash.update('blob '+a.bytes+'\0')
 for await(const bytes of createReadStream(path))hash.update(bytes)
 assert.equal(hash.digest('hex'),a.sha256??a.gitBlobSha1,a.path)
}
const bytes=n=>readFileSync(resolve(directory,n))
const json=n=>JSON.parse(bytes(n).toString('utf8'))
const floats=n=>{const b=bytes(n);return Float32Array.from({length:b.length/4},(_,i)=>b.readFloatLE(i*4))}
const tpl=json('assets/prompt_template.json'),sampling=json('assets/sampling.json')
const tokenizer=n=>new Tokenizer(json('tokenizer/'+n+'/tokenizer.json'),json('tokenizer/'+n+'/tokenizer_config.json'))
const qwen=tokenizer('qwen'),encode=s=>qwen.encode(s,{add_special_tokens:false}).ids
const ids=mode==='--source'?sourcePromptIds(encode,prompt).ids:[...tpl.head_ids,...encode(prompt).slice(0,tpl.max_prompt_tokens),...tpl.tail_ids]
const rng=new Rng(42),{state,t}=randomState(rng,floats('assets/codebook_std.bin'),floats('assets/mask_emb.bin'),sampling.mask_prob,sampling.state_noise)
const noise=gumbel(rng)
const clipIds=tokenizer('clip').encode(prompt.toLowerCase().trim().replace(/\s+/g,' ')).ids
const body=clipIds.slice(0,CLIP_LEN)
if(body.length===CLIP_LEN)body[CLIP_LEN-1]=clipIds[clipIds.length-1]
const clip=new BigInt64Array(CLIP_LEN);body.forEach((v,i)=>clip[i]=BigInt(v))
const header=Buffer.alloc(4);header.writeUInt32LE(ids.length)
const buffer=a=>Buffer.from(a.buffer,a.byteOffset,a.byteLength)
writeFileSync(out,Buffer.concat([header,buffer(BigInt64Array.from(ids.map(BigInt))),buffer(state),buffer(t),buffer(noise),buffer(clip)]),{flag:'wx'})
console.log('Verified all 35 assets; input tokens:',ids.length)
