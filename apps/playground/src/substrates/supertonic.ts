export const SUPER_SAMPLE_RATE=44100
export const SUPER_LANGUAGES=['en','ko','ja','ar','bg','cs','da','de','el','es','et','fi','fr','hi','hr','hu','id','it','lt','lv','nl','pl','pt','ro','ru','sk','sl','sv','tr','uk','vi','na'] as const
export type SupertonicRequest={text:string;speaker:number;language:string;speed:number;steps:number;seed:number}
export function validateSupertonic(request:SupertonicRequest):SupertonicRequest{
 const text=request.text.trim()
 if(!text||text.length>256||text.includes('\0'))throw Error('Enter 1–256 characters of speech text')
 if(!Number.isInteger(request.speaker)||request.speaker<0||request.speaker>=10||
    !SUPER_LANGUAGES.some(v=>v===request.language)||!Number.isFinite(request.speed)||request.speed<.5||request.speed>2||
    !Number.isInteger(request.steps)||request.steps<1||request.steps>10||
    !Number.isInteger(request.seed)||request.seed< -1||request.seed>2147483647)throw Error('Invalid Supertonic voice or synthesis controls')
 return {...request,text}
}
export function conditionSupertonic(samples:Float32Array,rate:number):Float32Array<ArrayBuffer>{
 if(!(samples instanceof Float32Array)||rate!==SUPER_SAMPLE_RATE||!samples.length||samples.length>rate*90)throw Error('Unexpected Supertonic output')
 let peak=0
 for(const v of samples){if(!Number.isFinite(v))throw Error('Nonfinite Supertonic output');peak=Math.max(peak,Math.abs(v))}
 if(peak<.001)throw Error('Silent Supertonic output')
 const gain=Math.min(1,.8912509/peak)
 return Float32Array.from(samples,v=>v*gain)
}
