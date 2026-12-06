export const MAX_MODEL_BYTES:number
export function validateModelBytes(bytes:Uint8Array):Uint8Array
export function modelLocation(value:string,base:string):string
export function normalizeLevel(value:number):number
export function readModelResponse(response:Response):Promise<Uint8Array>
export type Choice={id:string;name:string;duration?:number;looping?:boolean}
export interface PortablePlayer {
  clips:Choice[];expressions:Choice[]
  pause():void;resume():void;dispose():void
  play(id:string|null,repeat?:boolean):void;
  gesture(id:string|null,weight:number):void
  speech(active:boolean,level:number):void;expression(id:string|null):void
  articulation(shape:string|null,weight:number):void
  mouth(value:number):void;look(x:number,y:number):void
}
export function openPlayer(canvas:HTMLCanvasElement,bytes:Uint8Array,options?:{signal?:AbortSignal}):Promise<PortablePlayer>
