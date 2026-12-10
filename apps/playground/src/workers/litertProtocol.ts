import type {BackendPreference,LiteRtModelInfo,LiteRtTelemetryRecord,LiteRtPreflightResult} from '@lil-local/runtime-litert'
import type {SessionAssetProvenance} from '../runtimePathReceipt'
export type Progress={loadedBytes:number;totalBytes?:number}
export type RawTensor={data:Float32Array;shape:number[]}
export type RunnerState={info:LiteRtModelInfo|null;backend:string;telemetry:readonly LiteRtTelemetryRecord[];assetProvenance:readonly SessionAssetProvenance[]}
export type RunResult=RunnerState & {parsed:Record<string,unknown>;raw:Record<string,RawTensor>|null;telemetryStart:number;telemetryPossiblyTruncated:boolean}
export type PreflightResult=RunnerState & {preflight:LiteRtPreflightResult}
export type RunnerRequest=({id:number}&(
 {type:'load';base:string;modelId:string;backend:BackendPreference}|
 {type:'run';values:Record<string,unknown>}|
 {type:'preflight'}|{type:'dispose'}))|{type:'cancel-load';id:number}
export type RunnerResponse={id:number}&(
 {type:'progress';progress:Progress}|{type:'result';value:unknown}|{type:'error';message:string})
