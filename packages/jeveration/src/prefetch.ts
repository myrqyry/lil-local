import {jeverationAssetManifest} from './assets'

export function nextBackboneGraph(name:string):string|undefined {
  if(name==='embed_tokens_q4f16.onnx')return 'backbone_int8/chunk_0.onnx'
  const index=/^backbone_int8\/chunk_([0-6])\.onnx$/.exec(name)?.[1]
  return index===undefined?undefined:'backbone_int8/chunk_'+(Number(index)+1)+'.onnx'
}
type GraphBytes={graph:Uint8Array<ArrayBuffer>;data:Uint8Array<ArrayBuffer>}
type Outcome={ok:true;value:GraphBytes}|{ok:false;error:unknown}

/** At most one extra verified graph in host memory. Never creates a GPU session. */
export class GraphAssetReader {
  private pending?: {name:string;result:Promise<Outcome>}
  constructor(private readonly bytes:(path:string)=>Promise<Uint8Array<ArrayBuffer>>,private readonly enabled:boolean){}
  private async load(name:string):Promise<GraphBytes>{
    const graph=await this.bytes(name),data=await this.bytes(name+'_data')
    return {graph,data}
  }
  prefetch(current:string):void{
    if(!this.enabled||this.pending)return
    const name=nextBackboneGraph(current)
    if(!name)return
    const size=jeverationAssetManifest.filter(a=>a.path===name||a.path===name+'_data').reduce((sum,a)=>sum+a.bytes,0)
    if(size<=0||size>512*1024*1024)return
    const result=this.load(name).then<Outcome,Outcome>(value=>({ok:true,value}),error=>({ok:false,error}))
    this.pending={name,result}
  }
  async read(name:string):Promise<GraphBytes>{
    const pending=this.pending
    if(!pending)return this.load(name)
    if(pending.name!==name)throw Error('Unexpected Jeveration prefetch order')
    try{
      const result=await pending.result
      if(!result.ok)throw result.error
      return result.value
    }finally{if(this.pending===pending)this.pending=undefined}
  }
  async drain():Promise<void>{
    const pending=this.pending
    if(pending)await pending.result
    if(this.pending===pending)this.pending=undefined
  }
}
