// Validate every interval before sending the original bytes to the frozen v1 calculator.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {stageGaps as calculate} from './ep6.mjs';

const prefix='[DeepSeek41] block_profile:';
const counts=['chunks','tokens','forward_calls'];
const timers=['handoff_engram_s','hc_norm_s','qkv_proj_s','commit_src_s','select_topk_s',
    'mla_attn_s','wo_ab_s','router_top6_s','shexp_s','ep_moe_s','head_s'];

export function validateBlocks(log){
    const rows=log.split(/\r?\n/).filter(s=>s.startsWith(prefix));
    assert(rows.length,'Missing block_profile rows');
    let first;
    for(const [i,row] of rows.entries()){
        const label='block_profile row '+(i+1)+': ';
        const fields=new Map();
        assert(row.startsWith(prefix+' '),label+'invalid prefix');
        for(const pair of row.slice(prefix.length+1).split(' ')){
            const [key,value,...extra]=pair.split('=');
            assert(/^[a-z0-9_]+$/.test(key),label+'invalid field name');
            assert(!fields.has(key),label+'duplicate '+key);
            // Optional fields use the same unsigned decimal syntax and never enter rankings.
            assert(!extra.length&&/^[0-9]+(?:\.[0-9]+)?$/.test(value)&&Number.isFinite(Number(value)),
                label+'invalid '+key);
            fields.set(key,Number(value));
            if(counts.includes(key)){
                assert(/^[0-9]+$/.test(value)&&Number.isSafeInteger(Number(value))&&Number(value)>0,
                    label+'invalid count '+key);
            }
        }
        for(const key of [...counts,...timers])assert(fields.has(key),label+'missing '+key);
        first??=fields;
        for(const key of counts)assert.equal(fields.get(key),first.get(key),label+'different '+key);
    }
}

export function stageGaps(rates,request,diag,log){
    validateBlocks(log);
    return calculate(rates,request,diag,log);
}

if(process.argv[1]&&path.resolve(process.argv[1])===fileURLToPath(import.meta.url)){
    const [cmd,rates,request,diag,dest,...extra]=process.argv.slice(2);
    const read=file=>JSON.parse(fs.readFileSync(file));
    if(cmd==='validate'&&!rates){
        validateBlocks(fs.readFileSync(0,'utf8'));
    }else if(cmd==='gaps'&&dest&&!extra.length&&diag.endsWith('.json')){
        const log=fs.readFileSync(diag.slice(0,-5)+'.stderr.log','utf8');
        const result=stageGaps(read(rates),read(request),read(diag),log);
        fs.writeFileSync(dest,JSON.stringify(result,null,2)+'\n',{flag:'wx'});
        console.table(result.stages);
    }else throw Error('Use validate < LOG | gaps RATES.json REQUEST.json DIAG.json NEW.json');
}
