export function pixelize(
 source:{width:number;height:number;data:Uint8Array;has_alpha:boolean},
 options?:{target_size?:[number,number]},
):{image:{width:number;height:number;data:Uint8Array};grid:{source:string;stylized:boolean;estimated:boolean;native_preserved:boolean;fixed_size?:boolean};confidence:number;diagnostics:{warnings:string[]}}
