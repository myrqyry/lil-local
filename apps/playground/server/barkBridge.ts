import {request} from 'node:http'
import type {IncomingMessage,ServerResponse} from 'node:http'
import type {Plugin} from 'vite'
type Admission={host?:string;remote?:string;url?:string;method?:string;origin?:string;contentType?:string;site?:string}
export function barkBridgeRoute(a:Admission):string|null{
 if(!['127.0.0.1','::ffff:127.0.0.1','::1'].includes(a.remote??'')||
 !/^(?:127\.0\.0\.1|localhost):[0-9]{1,5}$/.test(a.host??'')||
 (a.site&&a.site!=='same-origin'&&a.site!=='none')||
 (a.origin&&a.origin!=='http://'+a.host))return null
 if(a.method==='GET'&&a.url==='/api/lil-local/bark/status')return '/api/bark-tts/status'
 if(a.method==='POST'&&a.url==='/api/lil-local/bark/speech'&&a.origin==='http://'+a.host&&a.contentType?.split(';')[0]==='application/json')return '/api/bark-tts'
 return null
}
function handle(req:IncomingMessage,res:ServerResponse,next:()=>void){
 if(!req.url?.startsWith('/api/lil-local/bark/'))return next()
 const reject=(code:number)=>{if(!res.headersSent&&!res.destroyed){res.writeHead(code,{'Content-Type':'application/json','Cache-Control':'no-store'});res.end(JSON.stringify({available:false}))}}
 const route=barkBridgeRoute({host:req.headers.host,remote:req.socket.remoteAddress,url:req.url,method:req.method,origin:req.headers.origin,contentType:req.headers['content-type'],site:typeof req.headers['sec-fetch-site']==='string'?req.headers['sec-fetch-site']:undefined})
 if(!route){reject(403);return}
 let size=0
 const chunks:Buffer[]=[]
 req.on('error',()=>reject(400))
 req.on('data',(chunk:Buffer)=>{
  size+=chunk.length
  if(size<=4096)chunks.push(chunk)
  else{reject(413);req.destroy()}
 })
 req.on('end',()=>{
  if(size>4096||res.destroyed)return
  const body=Buffer.concat(chunks)
  const upstream=request({hostname:'127.0.0.1',port:8000,path:route,method:req.method,headers:req.method==='POST'?{'Content-Type':'application/json','Content-Length':body.length}:{},timeout:45000},response=>{
   const limit=route.endsWith('/status')?4096:768044
   const parts:Buffer[]=[];let count=0
   response.on('data',(chunk:Buffer)=>{count+=chunk.length;if(count>limit){response.destroy();reject(502)}else parts.push(chunk)})
   response.on('error',()=>reject(502))
   response.on('end',()=>{
    if(res.destroyed||res.headersSent)return
    const code=response.statusCode??502
    if(code!==200){reject(code>=400&&code<=599?code:502);return}
    const contentType=route.endsWith('/status')?'application/json':'audio/wav'
    if(response.headers['content-type']?.split(';')[0]!==contentType){reject(502);return}
    res.writeHead(200,{'Content-Type':contentType,'Content-Length':count,'Cache-Control':'no-store','X-Content-Type-Options':'nosniff'})
    res.end(Buffer.concat(parts))
   })
  })
  upstream.on('timeout',()=>upstream.destroy())
  upstream.on('error',()=>reject(503))
  res.on('close',()=>upstream.destroy())
  upstream.end(body)
 })
}
export function barkBridge():Plugin{
 return {name:'local-bark-bridge',
  configureServer(server){if(process.env.LIL_LOCAL_BARK==='1')server.middlewares.use(handle)},
  configurePreviewServer(server){if(process.env.LIL_LOCAL_BARK==='1')server.middlewares.use(handle)},
 }
}
