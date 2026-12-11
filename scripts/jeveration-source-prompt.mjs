// Official SourcePromptTokenizer layout, pinned Qwen3.5 chat template.
// Single image, no padding, thinking disabled. Experimental 512-token limit.
import assert from 'node:assert/strict'
export function sourcePromptIds(encode,instruction){
 assert(typeof instruction==='string'&&instruction.trim()&&instruction.length<=8192,'Invalid instruction')
 const head=encode('<|im_start|>user\n<|vision_start|>')
 const mid=encode('<|vision_end|>')
 const tail=encode('<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
 assert.deepEqual(head,[248045,846,198,248053],'Unexpected source template head')
 assert.deepEqual(mid,[248054],'Unexpected source template mid')
 assert.deepEqual(tail,[248046,198,248045,74455,198,248068,271,248069,271],'Unexpected source template tail')
 const body=encode(instruction)
 assert(body.length>0,'Empty tokenized instruction')
 assert(head.length+mid.length+tail.length+body.length+256+128<=512,'Instruction exceeds 512-token conditional sequence budget')
 return {ids:[...head,...mid,...body,...tail],headCount:head.length}
}
