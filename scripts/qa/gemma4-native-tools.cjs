const fs=require('node:fs'),path=require('node:path'),http=require('node:http'),assert=require('node:assert/strict');
const esbuild=require(process.env.ESBUILD_PATH || 'esbuild');
const {chromium}=require(process.env.PLAYWRIGHT_PATH || 'playwright');
const os=require('node:os');
const crypto=require('node:crypto');
const root=path.resolve(__dirname,'../..');
const dir=fs.mkdtempSync(path.join(os.tmpdir(),'gemma-native-tools-'));
const sdk=fs.realpathSync(root+'/packages/text-gen/node_modules/@litert-lm/core');
const model=process.argv[2];
const artifacts={
 'gemma-4-E2B-it.litertlm':'181938105e0eefd105961417e8da75903eacda102c4fce9ce90f50b97139a63c',
 'gemma-4-E4B-it-gpu.litertlm':'ea168f5a601b543e02712f9381f26b06ddc7d4cbe2406410387c82d69b995a60',
};
const shared=process.argv.includes('--shared');
const version=JSON.parse(fs.readFileSync(sdk+'/package.json')).version;
const wasmUtils=fs.realpathSync(path.join(sdk,'../../@litertjs/wasm-utils'));
const source=root+'/packages/text-gen/src/worker';
const alias={'@litert-lm/core':sdk+'/dist/index.js','@litertjs/wasm-utils':wasmUtils};
(async()=>{
 assert.ok(model && artifacts[path.basename(model)],'Supply the verified local full E2B or E4B GPU checkpoint');
 const hash=crypto.createHash('sha256');
 for await (const chunk of fs.createReadStream(model)) hash.update(chunk);
 assert.equal(hash.digest('hex'),artifacts[path.basename(model)]);
 if(shared){
   await esbuild.build({entryPoints:[source+'/litertlm.worker.ts'],bundle:true,format:'iife',platform:'browser',alias,outfile:dir+'/worker.js'});
   await esbuild.build({stdin:{contents:fs.readFileSync(path.join(__dirname,'gemma4-shared-tools.client.ts'),'utf8'),resolveDir:source,loader:'ts'},bundle:true,format:'iife',platform:'browser',outfile:dir+'/main.js'});
 }else{
 await esbuild.build({stdin:{contents:fs.readFileSync(path.join(__dirname,'gemma4-native-tools.worker.ts'),'utf8'),resolveDir:source,loader:'ts'},bundle:true,format:'iife',platform:'browser',alias,outfile:dir+'/worker.js'});
 fs.writeFileSync(dir+'/main.js',"window.probe=()=>new Promise((resolve,reject)=>{const w=new Worker('/worker.js'); w.onmessage=e=>{w.terminate();resolve(e.data)};w.onerror=e=>{w.terminate();reject(Error(e.message))};w.postMessage(document.querySelector('input').files[0]);});");
 }
 const server=http.createServer((req,res)=>{
 const url=req.url;
 if(url==='/'){res.setHeader('Content-Type','text/html');res.end('<input type="file"><script src="/main.js"></script>');return}
 const p=url.startsWith('/wasm/')?path.join(sdk,'wasm',path.basename(url)):path.join(dir,path.basename(url));
 if(!fs.existsSync(p)){res.writeHead(404);res.end();return}
 res.setHeader('Content-Type',p.endsWith('.wasm')?'application/wasm':p.endsWith('.wav')?'audio/wav':'text/javascript');fs.createReadStream(p).pipe(res);
 });
 await new Promise(r=>server.listen(0,'127.0.0.1',r));
 let b;
 try{
 const origin='http://127.0.0.1:'+server.address().port;
 b=await chromium.launch({headless:false,executablePath:process.env.CHROME_PATH||'/usr/bin/google-chrome-beta',args:['--no-sandbox','--disable-dev-shm-usage','--ozone-platform=x11','--enable-experimental-web-platform-features','--enable-unsafe-webgpu','--enable-dawn-features=allow_unsafe_apis','--enable-features=Vulkan,WebGPUDeveloperFeatures','--window-position=-1900,0']});
 const p=await b.newPage();
 p.on('console',m=>console.log(m.type(),m.text().slice(0,2000)));
 p.on('pageerror',e=>console.error('PAGE ERROR',e.message));
 await p.route('**/*',r=>r.request().url().startsWith(origin+'/')?r.continue():r.abort());
 await p.goto(origin);
 const a=await p.evaluate(async()=>{const a=await navigator.gpu?.requestAdapter();return a?{vendor:a.info.vendor,architecture:a.info.architecture}:null});console.log('ADAPTER',a);assert.equal(a?.vendor,'nvidia');
 const cdp=await p.context().newCDPSession(p);const {root}=await cdp.send('DOM.getDocument');const {nodeId}=await cdp.send('DOM.querySelector',{nodeId:root.nodeId,selector:'input'});await cdp.send('DOM.setFileInputFiles',{nodeId,files:[path.resolve(model)]});
 const report=await p.evaluate(mode=>window.probe(mode),'native-tools');
 console.log('REPORT',JSON.stringify({version,shared,model:path.basename(model),cases:report}));
 assert.equal(report.length,4);
 for(const row of report){
   assert.equal(row.error,undefined);
   assert.equal(row.tools.length,1);
   const call=row.tools[0].function;
   if(row.id==='math'){
     assert.equal(call.name,'speak');
     assert.match(call.arguments.text,/\b323\b/);
     assert.deepEqual(Object.keys(call.arguments),['text']);
   }else{
     assert.equal(call.name,'pause_youtube_video');
     assert.deepEqual(call.arguments,{});
   }
 }
 }finally{await b?.close();await new Promise(r=>server.close(r));}
})().catch(e=>{console.error(e);process.exitCode=1}).finally(()=>fs.rmSync(dir,{recursive:true,force:true}));
