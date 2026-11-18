import { Grid2Regular, RouteRegular, StorageRegular, Search2Regular } from '@mingcute/react/core-regular'
export type LabView = 'library' | 'workbench' | 'community' | 'storage'
const destinations = [
  {id:'library', label:'Library', Icon:Grid2Regular},
  {id:'workbench', label:'Workbench', Icon:RouteRegular},
  {id:'community', label:'Community', Icon:Search2Regular},
  {id:'storage', label:'Storage', Icon:StorageRegular},
] as const

export default function LabHeader({view,onNavigate,sessionLabel,busy=false,pipeline=false}:{
  view:LabView
  onNavigate:(view:LabView)=>void
  sessionLabel?:string
  busy?:boolean
  pipeline?:boolean
}) {
  return <header className="lab-header">
    <div className="lab-header__inner">
      <button className="lab-brand" onClick={()=>onNavigate('library')} aria-label="Lil Local library">
        <span className="lab-brand__mark" aria-hidden="true"><img src="./favicon.svg" alt=""/></span>
        <span><strong>Lil Local</strong><small>On-device model lab</small></span>
      </button>
      <nav className="lab-nav" aria-label="Workspace navigation">
        {destinations.filter(item=>!pipeline || item.id==='library' || item.id==='workbench').map(({id,label,Icon})=>
          <button key={id} type="button" aria-current={view===id?'page':undefined}
            onClick={()=>onNavigate(id)} disabled={pipeline && id==='workbench'}
            className={view===id?'is-current':''}>
            <Icon aria-hidden="true" className="h-[18px] w-[18px]"/><span>{label}</span>
          </button>)}
      </nav>
      <div className="lab-session" aria-live="polite"><span className={busy?'session-dot is-busy':sessionLabel?'session-dot is-ready':'session-dot'}/>
        <span>{sessionLabel ?? 'Local inference'}</span>
      </div>
    </div>
  </header>
}
