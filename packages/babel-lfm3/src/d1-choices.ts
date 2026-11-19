import { Tokenizer } from '@huggingface/tokenizers';

export interface D1Question { type: 'choice'; instructions: string; criteria: Readonly<Record<string, unknown>> }
export type D1Questions = Readonly<Record<string, D1Question>>;
export interface D1Answer { type: 'choice'; choice: string; probabilities: Record<string, number> }
export interface PackedChoices {
  ids: number[]; groups: number[]; slots: number[];
  questions: { id: string; options: { label: string; forms: number[] }[] }[];
}
// LiquidAI/d1-Omni-2B-ONNX @ 1b702520: prompt.py (scheme 2) and attention.pack_set.
const letters = Array.from({length:26}, (_,i) => String.fromCharCode(65+i));
const codes = [...letters, ...letters.flatMap(a => letters.map(b => a+b))];
const fallback = [...letters, ...Array.from({length:100},(_,i)=>String(i).padStart(2,'0')), ...letters.map(a=>a.toLowerCase()), ...Array.from({length:200},(_,i)=>`#${i}`), ...codes.slice(26)];
export class D1Packer {
  private readonly special: RegExp;
  constructor(private readonly tokenizer: Tokenizer) {
    const names = [...tokenizer.get_added_tokens_decoder().values()].filter(t=>t.special && t.content.length>1).map(t=>t.content).sort((a,b)=>b.length-a.length);
    this.special = new RegExp(names.map(s=>s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|'),'gu');
  }
  private plain(text: string) {
    for (;;) { const next = text.replace(this.special, token=>token[0]+'\u200b'+token.slice(1)); if (next===text) return text; text=next; }
  }
  private encode(text: string) { return this.tokenizer.encode(text, {add_special_tokens:false}).ids; }
  pack(state: unknown, input: D1Questions, audioRows=0): PackedChoices {
    const entries = Object.entries(input);
    if (!entries.length || entries.length>16) throw Error('D1 needs 1–16 questions per packed row.');
    if (!Number.isInteger(audioRows)||audioRows<0||audioRows>8191) throw Error('Invalid D1 audio length.');
    const media = audioRows ? '<|vision_start|>'+'<|audio|>'.repeat(audioRows)+'<|vision_end|>' : '';
    const header = state===null ? '' : 'QUESTION:\n';
    const prefix = '<|startoftext|><|im_start|>user\n'+media+(state===null?'':this.plain(typeof state==='string'?state:JSON.stringify(state,null,2))+'\n\n\n'+header);
    const packed: PackedChoices = {ids:[],groups:[],slots:[],questions:[]};
    for (const [index,[id,q]] of entries.entries()) {
      const labels=Object.keys(q.criteria);
      if(q.type!=='choice'||!q.instructions.trim()||!labels.length||labels.length>codes.length) throw Error(`Invalid D1 choice ${id}.`);
      const useLabels=labels.every(l=>/^\p{L}$/u.test(l.trim()));
      const used=new Set<number>(), lines:string[]=[];
      const options=labels.map((label,i)=>{
        const take=(code:string)=>{const ids=this.encode(code);return ids.length===1&&!used.has(ids[0])?ids[0]:undefined;};
        let code=useLabels?label.trim():codes[i], token=take(code);
        if(token===undefined){for(const candidate of fallback){token=take(candidate);if(token!==undefined){code=candidate;break;}}}
        if(token===undefined) throw Error(`No unique D1 answer token for ${id}.`);
        used.add(token);
        const spaced=this.encode(' '+code), desc=q.criteria[label];
        lines.push(code+' '+(typeof desc==='string'?desc||label.replaceAll('_',' '):JSON.stringify(desc)));
        return {label,forms:spaced.length===1&&spaced[0]!==token?[token,spaced[0]]:[token]};
      });
      const suffix=this.plain(q.instructions+'\n\nOptions:\n'+lines.join('\n')+'\n\nReply with the option code only.')+'<|im_end|>\n<|im_start|>assistant\n<think></think>';
      const tokens=this.encode((index===0?prefix:header)+suffix);
      const stateEnd=index===0?tokens.length-this.encode(suffix).length:0;
      for(let i=0;i<tokens.length;i++){packed.ids.push(tokens[i]);packed.groups.push(i<stateEnd?-1:index+1);}
      packed.questions.push({id,options});packed.slots.push(packed.ids.length-1);
    }
    if(packed.ids.filter(id=>id===125031).length!==audioRows)throw Error('D1 audio placeholder count mismatch.');
    return packed;
  }
}
export function readD1Choices(row: PackedChoices, logits: Float32Array, temperature: number): Record<string,D1Answer> {
  const width=128000;
  if(logits.length!==row.slots.length*width||!(temperature>0&&Number.isFinite(temperature)))throw Error('Invalid D1 choice readout shape or calibration.');
  return Object.fromEntries(row.questions.map(({id,options},k)=>{
    const scores=options.map(({forms})=>Math.max(...forms.map(t=>logits[k*width+t]))/temperature);
    if(scores.some(x=>!Number.isFinite(x)))throw Error(`Non-finite D1 answer for ${id}.`);
    const max=Math.max(...scores), exps=scores.map(x=>Math.exp(x-max)), sum=exps.reduce((a,b)=>a+b,0);
    return [id,{type:'choice',choice:options[scores.indexOf(max)].label,probabilities:Object.fromEntries(options.map(({label},i)=>[label,exps[i]/sum]))}];
  }));
}
