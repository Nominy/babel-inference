export const D1_LOCAL_BUILD:boolean;
export interface D1Reply { ok:boolean; error?:string; choices?:Record<string,string>; probabilities?:Record<string,Record<string,number>> }
interface Sender {url?:string;tab?:{id?:number}}
export function requestD1(input:unknown,signal?:AbortSignal):Promise<D1Reply>;
export function listenD1(allow:(sender:Sender)=>boolean,run:(input:unknown,signal:AbortSignal,sender:Sender)=>Promise<D1Reply>,ready?:()=>void):Promise<void>;
