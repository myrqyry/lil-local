// Official decoder text is distinct from the generator instruction.
import assert from 'node:assert/strict'
import {readFileSync,writeFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {Tokenizer} from '../packages/jeveration/node_modules/@huggingface/tokenizers/dist/tokenizers.mjs'
const [root,out,caption]=process.argv.slice(2)
assert(root&&out&&caption?.trim(),'Usage: guidance MODEL_DIR NEW_CLIP_IDS.bin DECODER_TEXT')
const tok=new Tokenizer(...['tokenizer.json','tokenizer_config.json'].map(f=>JSON.parse(readFileSync(resolve(root,'tokenizer/clip',f)))))
const all=tok.encode(caption.toLowerCase().trim().replace(/\s+/g,' ')).ids
const ids=all.slice(0,77)
if(ids.length===77)ids[76]=all.at(-1)
const buf=Buffer.alloc(77*8)
ids.forEach((v,i)=>buf.writeBigInt64LE(BigInt(v),i*8))
writeFileSync(out,buf,{flag:'wx'})
