// Bundled with resolveDir pointing at the actual shared worker/client source.
import { LiteRtLmWorkerClient } from './client';
import type { LiteRtLmWorkerTool } from './protocol';

const tools: LiteRtLmWorkerTool[] = [
  {type:'function',function:{name:'speak',description:'Say a short answer to the viewer.',parameters:{type:'object',properties:{text:{type:'string'}},required:['text']}}},
  {type:'function',function:{name:'pause_youtube_video',description:'Pause the current video when requested.',parameters:{type:'object',properties:{}}}},
];

Object.assign(window,{probe:async()=>{
  const client=new LiteRtLmWorkerClient(()=>new Worker('/worker.js'));
  const rows=[];
  try {
    const file=document.querySelector<HTMLInputElement>('input')!.files![0];
    await client.load(file,{engine:'litert-lm',wasmBase:location.origin+'/wasm/',visionBackend:'gpu',audioBackend:'cpu',maxNumImages:1});
    console.log('READY');
    for(const [id,input] of [['math','What is 17 times 19?'],['pause','Pause the YouTube video now.']]){
      for(const constrained of [true,false]){
        const start=performance.now();
        const result=await client.generateWithTools(input,tools,undefined,{
          enableConstrainedDecoding:constrained,
          systemPrompt:'You are a helpful video companion. Use the provided tools to fulfill user requests. Call only the relevant tool. Never invent actions.',
          enableThinking:false,maxOutputTokens:256,temperature:.2,topK:64,topP:.95,seed:7,
        });
        const row={id,constrained,tools:result.toolCalls.map(call=>({type:'function',function:call})),text:result.text,ms:Math.round(performance.now()-start)};
        rows.push(row);
        console.log('CASE',JSON.stringify(row));
      }
    }
    // A normal text turn after the structured turns must not retain tool declarations.
    const ordinary=await client.generate('What is the capital of France? Answer one word.',()=>{},undefined,{enableThinking:false,maxOutputTokens:64,temperature:.1});
    if(!/Paris/i.test(ordinary))throw new Error('Ordinary text generation failed after tools: '+ordinary);
    console.log('ORDINARY',ordinary);
    return rows;
  } finally {
    client.dispose();
  }
}});
