export const D1_LOCAL_BUILD:boolean;
export interface D1Reply { ok:boolean; error?:string; choices?:Record<string,string> }
export function requestD1(input:unknown,signal?:AbortSignal):Promise<D1Reply>;
export function listenD1(allow:(sender:{url?:string;tab?:{id?:number}})=>boolean,run:(input:unknown,signal:AbortSignal)=>Promise<D1Reply>,ready?:()=>void):Promise<void>;
