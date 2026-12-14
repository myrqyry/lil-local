/* Synced from myrqyry/neumorphic-ui web contract. Keep app-specific overrides outside this directory. */
export type ContextInkRole = 'text'|'muted'|'accent'|'link'|'icon'|'button'|'composer'|'focus';
export type ContextInk = Record<ContextInkRole,string>;
export type ContextSurface = 'surface'|'hover'|'selected'|'high'|'strong'|'canvas'|'composer';
export function contrastRatio(a:string,b:string):number;
export function fitInk(seed:string,surfaces:string[],minimum?:number):string;
export function deriveContextInk(input:{text:string;muted:string;accent:string;link:string;surfaces:Record<ContextSurface,string>},options?:{textMinimum?:number;glyphMinimum?:number}):ContextInk;
export function readContextInk(scope:HTMLElement):ContextInk;
