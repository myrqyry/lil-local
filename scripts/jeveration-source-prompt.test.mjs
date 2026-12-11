import {test} from 'node:test'
import assert from 'node:assert/strict'
import {sourcePromptIds} from './jeveration-source-prompt.mjs'
const head=[248045,846,198,248053],mid=[248054],tail=[248046,198,248045,74455,198,248068,271,248069,271]
const pieces=new Map([['<|im_start|>user\n<|vision_start|>',head],['<|vision_end|>',mid],['<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',tail]])
const tokenize=(instruction,n)=>s=>pieces.get(s)??(s===instruction?Array(n).fill(42):[])
test('image placeholder replaced by feature span, not a text token',()=>{
 const {ids,headCount}=sourcePromptIds(tokenize('edit',3),'edit')
 assert.deepEqual(ids,[...head,...mid,42,42,42,...tail])
 assert.equal(headCount,4)
})
test('enforces 512-token budget including actual vision and decision tokens',()=>{
 assert.equal(sourcePromptIds(tokenize('edit',114),'edit').ids.length,128)
 assert.throws(()=>sourcePromptIds(tokenize('edit',115),'edit'),/512/)
})
test('rejects malformed template or empty instruction',()=>{
 assert.throws(()=>sourcePromptIds(()=>[7],'edit'),/template/)
 assert.throws(()=>sourcePromptIds(tokenize('',0),' '),/instruction/)
})
