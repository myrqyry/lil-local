import {useEffect, useState} from 'react'
import {downloadSessionEvidenceReceipt, getSessionEnvironment, type SessionEnvironment, type SessionEvidenceReceipt} from '../runtimePathReceipt'

/** Mounted only for an actual successful inference, never a catalog entry. */
export function SessionReceiptBar({receipt}: {receipt:SessionEvidenceReceipt}) {
  const [environment,setEnvironment]=useState<SessionEnvironment>()
  const [captured,setCaptured]=useState(false)
  useEffect(()=>{
    let active=true
    void getSessionEnvironment().then(value=>{if(active)setEnvironment(value)}).finally(()=>{if(active)setCaptured(true)})
    return ()=>{active=false}
  },[])
  const snapshot=receipt.environment ?? environment
  return <div className="space-y-1 text-xs text-on-surface-variant">
    <p>{receipt.substrateId} · requested {receipt.requestedBackend ?? 'unknown'} · resolved {receipt.resolvedBackend ?? 'unknown'}{receipt.timings.inferenceMs !== undefined ? ` · ${receipt.timings.inferenceMs.toFixed(1)} ms` : ''}</p>
    <button type="button" disabled={!snapshot && !captured}
      className="expressive-secondary-button px-2.5 py-1.5 text-[11px] font-semibold text-on-surface disabled:opacity-50"
      onClick={()=>downloadSessionEvidenceReceipt({...receipt,environment:snapshot})}>Download unified session proof JSON</button>
  </div>
}
