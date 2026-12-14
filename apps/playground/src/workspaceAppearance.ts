import type {CSSProperties} from 'react'
import {MODEL_FAMILIES,type ModelFamily} from './catalogNavigation'
import {readContextInk,type ContextInk} from './styles/expressive-ui/context-ink.mjs'

export const DENSITIES=['compact','normal','comfortable'] as const
export type Density=typeof DENSITIES[number]
export const TEXT_SIZES=['1','1.1','1.2'] as const
export type TextSize=typeof TEXT_SIZES[number]
const KEY='lil-local-workspace-appearance-v1'
export function readAppearance():{density:Density;textSize:TextSize} {
  try {
    const saved=JSON.parse(localStorage.getItem(KEY)??'{}')
    return {density:DENSITIES.includes(saved.density)?saved.density:'normal',textSize:TEXT_SIZES.includes(saved.textSize)?saved.textSize:'1'}
  }catch{return {density:'normal',textSize:'1'}}
}
export function saveAppearance(density:Density,textSize:TextSize) {
  try{localStorage.setItem(KEY,JSON.stringify({density,textSize}))}catch{/* storage unavailable */}
}
const familyTokens:Record<ModelFamily,string>={Language:'language','Speech & audio':'audio','Vision & image':'vision',Other:'other'}
const style=(roles:ContextInk):CSSProperties=>Object.fromEntries(Object.entries(roles).map(([key,value])=>['--eui-ink-context-'+key,value])) as CSSProperties
export function measureWorkspaceInk(root:HTMLElement) {
  const base=style(readContextInk(root))
  const families:Partial<Record<ModelFamily,CSSProperties>>={}
  // Four fixed family palettes, computed once per appearance palette, not per card.
  for(const family of MODEL_FAMILIES){
    const probe=root.ownerDocument.createElement('div')
    probe.hidden=true;probe.dataset.euiContext='';probe.style.setProperty('--eui-context-accent',`var(--color-type-${familyTokens[family]})`)
    root.append(probe)
    try{families[family]=style(readContextInk(probe))}finally{probe.remove()}
  }
  return {base,families}
}
