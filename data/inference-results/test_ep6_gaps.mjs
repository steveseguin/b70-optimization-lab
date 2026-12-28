// Offline negative controls using the published Wave 44 Balanced intervals.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {stageGaps} from '../ideal-profiles/ep6-gaps-v2.mjs';

const read=file=>JSON.parse(fs.readFileSync(new URL('./ep6/b095947ca93c26d7/'+file,import.meta.url)));
const {diagnostic,logFields}=read('source.json').modes.balanced;
const rates=read('rates.json'), request=read('balanced.request.json');
const replay=lines=>stageGaps(rates,request,diagnostic,lines.join('\n')+'\n');
const result=replay(logFields);
assert.deepEqual(result,read('balanced.gaps.json'));
assert.equal(result.intervals,1);
const wo=row=>row.stages.find(s=>s.stage==='wo_ab');
assert.equal(wo(result).observedMs,120.311);
assert.equal(wo(result).gapMs,31.2099);

for(const [index,row] of logFields.entries()){
    if(!row.startsWith('[DeepSeek41] block_profile:'))continue;
    const changed=line=>logFields.map((item,i)=>i===index?line:item);
    const replace=value=>row.replace(/wo_ab_s=\S+/,'wo_ab_s='+value);
    const number=index-logFields.length+3;
    for(const [bad,field] of [
        [row+' wo_ab_s=0','wo_ab_s'],
        [row+' '+row.match(/wo_ab_s=\S+/)[0],'wo_ab_s'],
        [row.replace('tokens=', 'tokens=999 tokens='),'tokens'],
        [row+' chunks=10','chunks'],
        [row.replace(' tokens=2079',''),'tokens'],
        [row.replace(' chunks=10',''),'chunks'],
        [row.replace('forward_calls=10','forward_calls=10.0'),'forward_calls'],
        [row.replace(/ wo_ab_s=\S+/,''),'wo_ab_s'],
        [row+' optional=0 optional=1','optional'],
        [row+' optional','optional'],
        ...['','-0.1','1.2.3','Infinity','NaN','9'.repeat(400),'0=1'].map(x=>[replace(x),'wo_ab_s'])
    ]){
        assert.throws(()=>replay(changed(bad)),new RegExp('row '+number+': .*'+field));
    }
    assert.throws(()=>replay(changed(row.replace(' tokens=2079',' tokens=999'))),/row 2: different tokens/);
    assert.deepEqual(replay(changed(row+' optional=1.5')).stages,result.stages);
    assert.equal(wo(replay(changed(replace('0')))).observedMs,number===1?120.311:0);
}
console.log('EP6 validated warmup and timed input, including duplicate fields and frozen replay');
