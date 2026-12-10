import {BrowserSubstrateRunner,type BrowserSubstrate} from '@lil-local/inference-core'

export interface WorkspaceLease {
  releaseAfter(completion:Promise<unknown>):Promise<void>
}
type Waiter={grant:()=>void;fail:(reason:unknown)=>void}

/** Exclusive residency for explicitly loaded playground workspaces. Independent
 * from the per-invocation LiteRT queue: teardown may itself await that queue. */
export class WorkspaceAdmission {
  private held=false
  private failure:Error|undefined
  private queue:Waiter[]=[]
  acquire(label:string,signal?:AbortSignal):Promise<WorkspaceLease> {
    if(signal?.aborted)return Promise.reject(new DOMException('Workspace load aborted','AbortError'))
    if(this.failure)return Promise.reject(this.failure)
    return new Promise((resolve,reject)=>{
      const detach=()=>signal?.removeEventListener('abort',abort)
      const waiter:Waiter={
        grant:()=>{
          detach()
          this.held=true
          let retirement:Promise<void>|undefined
          resolve({releaseAfter:completion=>retirement??=completion.then(
            ()=>{this.held=false;this.next()},
            error=>{
              this.failure=new Error('Previous workspace cleanup failed ('+label+'); reload the page before loading another model.')
              this.held=false
              this.next()
              throw error
            },
          )})
        },
        fail:reason=>{detach();reject(reason)},
      }
      const abort=()=>{
        const index=this.queue.indexOf(waiter)
        if(index>=0){this.queue.splice(index,1);waiter.fail(new DOMException('Workspace load aborted','AbortError'))}
      }
      this.queue.push(waiter)
      signal?.addEventListener('abort',abort,{once:true})
      this.next()
    })
  }
  private next(){
    if(this.failure){for(const waiter of this.queue.splice(0))waiter.fail(this.failure);return}
    if(!this.held)this.queue.shift()?.grant()
  }
}
export const workspaceAdmission=new WorkspaceAdmission()

/** Application-scoped wrapper; public package consumers remain unconstrained. */
export class AdmittedSubstrateRunner<I,O,P=never> extends BrowserSubstrateRunner<I,O,P> {
  private admissionAbort=new AbortController()
  private acquisition:Promise<WorkspaceLease>|undefined
  private retirement:Promise<void>|undefined
  constructor(substrate:BrowserSubstrate<I,O,P>,private readonly admission=workspaceAdmission){super(substrate)}
  override async load(onProgress?:(progress:P)=>void,signal?:AbortSignal):Promise<void>{
    if(this.acquisition || this.status!=='idle')throw new Error('Workspace already loading or disposed')
    const abort=()=>this.admissionAbort.abort()
    if(signal?.aborted)abort()
    signal?.addEventListener('abort',abort,{once:true})
    try{
      this.acquisition=this.admission.acquire(this.substrate.id,this.admissionAbort.signal)
      await this.acquisition
      this.admissionAbort.signal.throwIfAborted()
      await super.load(onProgress,this.admissionAbort.signal)
    }catch(error){
      await this.retire()
      throw error
    }finally{signal?.removeEventListener('abort',abort)}
  }
  private retire():Promise<void>{
    return this.retirement??=(async()=>{
      const completion=super.dispose()
      const lease=await this.acquisition?.catch(()=>undefined)
      if(lease)await lease.releaseAfter(completion)
      else await completion
    })()
  }
  override dispose():Promise<void>{
    this.admissionAbort.abort()
    return this.retire()
  }
}
