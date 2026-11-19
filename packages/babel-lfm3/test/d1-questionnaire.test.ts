import test from 'node:test';
import assert from 'node:assert/strict';
import { decisionState } from '../src/d1-questionnaire';
import { decisionBatches, poolChoice } from '../bench/d1-balanced-readout';
import type { D1Answer } from '../src/d1-choices';

test('cyclic readout cancels an additive answer-code preference without forcing a positive finding',()=>{
  const item={id:'edit',balanceCodes:true,evidence:{before:'a',after:'b'},question:{type:'choice' as const,instructions:'Classify the change',criteria:{none:'not listed',comma:'comma',end:'end mark'}}};
  const [batch]=decisionBatches([item]);
  for(const trueChoice of ['comma','none','__unresolved']){
    const answers:Record<string,D1Answer>={};
    for(const [slot,q] of Object.entries(batch.questions)){
      const keys=Object.keys(q.criteria),scores=keys.map((k,i)=>Math.exp((k===trueChoice?1:0)+(i===0?4:0))),sum=scores.reduce((a,b)=>a+b,0);
      answers[slot]={type:'choice',choice:keys[scores.indexOf(Math.max(...scores))],probabilities:Object.fromEntries(keys.map((k,i)=>[k,scores[i]/sum]))};
    }
    const slots=batch.items[0].slots;
    assert.equal(answers[slots[0]].choice,'none','the biased first slot is not a robust classifier');
    assert.equal(poolChoice(slots,answers).choice,trueChoice);
    assert.throws(()=>poolChoice(slots.slice(1),answers),/Incomplete/);
  }
});

test('a full rotation stays in one packed row and its evidence does not leak into the next batch',()=>{
  const items=Array.from({length:5},(_,i)=>({id:`edit_${i}`,balanceCodes:true,evidence:`pair ${i}`,question:{type:'choice' as const,instructions:'compare',criteria:{none:'no match',x:'first',y:'second'}}}));
  const batches=[...decisionBatches(items)];assert.deepEqual(batches.map(b=>Object.keys(b.questions).length),[16,4]);
  assert.deepEqual(decisionState('all rules',batches[1].items.map(x=>x.item)),{reference:'all rules',evidence:{edit_4:'pair 4'}});
  assert.deepEqual(batches[1].items[0].slots.map(k=>Object.keys(batches[1].questions[k].criteria)[0]),['none','x','y','__unresolved']);
});
