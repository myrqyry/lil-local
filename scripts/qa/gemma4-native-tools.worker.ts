import {Engine, getOrLoadGlobalLiteRtLm} from '@litert-lm/core';
self.onmessage=async({data:file})=>{
 let engine;
 const rows=[];
 try{
 const wasmBase=self.location.origin+'/wasm/';
 self.Module={locateFile:f=>wasmBase+f};
 await getOrLoadGlobalLiteRtLm(wasmBase);
 engine=await Engine.create({model:file,mainExecutorSettings:{maxNumTokens:8192}});
 console.log('READY');
 const tools=[
 {type:'function',function:{name:'speak',description:'Say a short answer to the viewer.',parameters:{type:'object',properties:{text:{type:'string'}},required:['text']}}},
 {type:'function',function:{name:'pause_youtube_video',description:'Pause the current video when requested.',parameters:{type:'object',properties:{}}}}
 ];
 for(const [id,input] of [['math','What is 17 times 19?'],['pause','Pause the YouTube video now.']]){
 for(const constrained of [true,false]){
 let c;
 const start=performance.now();
 try{
 c=await engine.createConversation({enableConstrainedDecoding:constrained,sessionConfig:{maxOutputTokens:256,samplerParams:{temperature:.2,k:64,p:.95,seed:7}},preface:{messages:[{role:'system',content:'You are a helpful video companion. Use the provided tools to fulfill user requests. Call only the relevant tool. Never invent actions.'}],tools,extra_context:{enable_thinking:false}}});
 const result=await c.sendMessage({role:'user',content:input});
 const row={id,constrained,tools:result.tool_calls??[],text:typeof result.content==='string'?result.content:result.content?.filter(p=>p.type==='text').map(p=>p.text),ms:Math.round(performance.now()-start)};
 rows.push(row);console.log('CASE',JSON.stringify(row));
 }catch(e){const row={id,constrained,error:String(e)};rows.push(row);console.log('CASE',JSON.stringify(row))}
 finally{await c?.delete()}
 }
 }
 }catch(e){rows.push({error:String(e)})}
 finally{await engine?.delete();self.postMessage(rows)}
};
