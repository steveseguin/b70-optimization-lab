// Versioned EP6 physical-v1 calibrated cost-model calculator (#699).
// Separate from frozen data/ideal-profiles/ep6.mjs so historical replay bytes,
// feedback.py, and data/ideal-profiles/SHA256SUMS remain 100% byte-identical.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {fileURLToPath} from 'node:url';

const selfPath=fileURLToPath(import.meta.url);
const root=path.dirname(selfPath);
const read=f=>fs.readFileSync(path.join(root,f));
const json=f=>JSON.parse(read(f));
const digest=x=>createHash('sha256').update(x).digest('hex');
const selfSha256=digest(fs.readFileSync(selfPath));
const baselineCalculatorSha256=digest(read('ep6.mjs'));

const entry=json('index.json').systems.find(p=>p.case==='dsf41-1214');
const layout=json(entry.layout), meta=json(entry.model), cfg=meta.config.text_config;
const proxy=json(entry.rateProxy).device;
const ranks=[0,1,2,3,4,5], sum=a=>a.reduce((x,y)=>x+y,0), zeros=()=>ranks.map(()=>0);
const hidden=cfg.hidden_size, windowSize=cfg.sliding_window, row=hidden*4, page=layout.blockBytes;
const owner=i=>layout.owners.findIndex(end=>end>i)-1;
const round=x=>Number(x.toFixed(4)), encode=x=>JSON.stringify(x,null,2)+'\n';
const engramRows=cfg.engram_layer_ids.length*(cfg.engram_max_ngram_size-1)*cfg.engram_n_heads;

export const FORMULA_VERSION='physical-v1';

export const DEFAULT_CALIBRATION=Object.freeze({
    name:'physical-v1',
    formulaVersion:FORMULA_VERSION,
    m1:true,
    m2:true,
    m3:true,
    m4:true,
    hcStreamMinM:160,
    hcStreamRwPasses:3,
    l2ReadGBs:7000,
    l2BudgetBytes:16*1024*1024,
    pullRowBytes:6400,
    losslessFpi:Object.freeze({Q8_0:1.0,Q6_K:1.6,Q5_K:1.33,mla:1.0}),
});

export function calibrationPreset(name='physical-v1'){
    if(name==='physical-v1'||name==='all4')return {...DEFAULT_CALIBRATION,name:'physical-v1'};
    if(name==='before')return {...DEFAULT_CALIBRATION,name:'before',m1:false,m2:false,m3:false,m4:false};
    if(name==='m1'||name==='m1_hc_streams')return {...DEFAULT_CALIBRATION,name:'m1_hc_streams',m1:true,m2:false,m3:false,m4:false};
    if(name==='m2'||name==='m2_flop_instr')return {...DEFAULT_CALIBRATION,name:'m2_flop_instr',m1:false,m2:true,m3:false,m4:false};
    if(name==='m3'||name==='m3_l2_kv')return {...DEFAULT_CALIBRATION,name:'m3_l2_kv',m1:false,m2:false,m3:true,m4:false};
    if(name==='m4'||name==='m4_pull_6400')return {...DEFAULT_CALIBRATION,name:'m4_pull_6400',m1:false,m2:false,m3:false,m4:true};
    throw new Error('Unknown EP6 physical-v1 calibration preset: '+name);
}

function normalizeCalibration(cal){
    if(cal===null||cal===undefined)return calibrationPreset('physical-v1');
    if(typeof cal==='string')return calibrationPreset(cal);
    assert(cal&&typeof cal==='object','Invalid calibration object');
    const merged={...DEFAULT_CALIBRATION,...cal,losslessFpi:{...DEFAULT_CALIBRATION.losslessFpi,...(cal.losslessFpi||{})}};
    for(const k of ['m1','m2','m3','m4'])assert(typeof merged[k]==='boolean','calibration.'+k+' must be boolean');
    for(const k of ['hcStreamMinM','hcStreamRwPasses','l2ReadGBs','l2BudgetBytes','pullRowBytes']){
        assert(Number.isFinite(merged[k])&&merged[k]>0,'calibration.'+k+' must be positive finite');
    }
    for(const [k,v] of Object.entries(merged.losslessFpi)){
        assert(Number.isFinite(v)&&v>0&&v<=2.0,'calibration.losslessFpi.'+k+' must be in (0,2]');
    }
    return merged;
}

function inventory(){
    const rows=[], target=zeros(), draft=zeros(), tpCopies=zeros();
    for(const [fileIndex,file] of meta.files.entries()){
        const align=n=>Math.ceil(n/32)*32;
        let end=file.headerBytes;
        for(const t of file.tensors){
            const [block,size]=meta.blockElementsAndBytes[t.type];
            const elements=t.shape.reduce((x,y)=>x*y,1), bytes=elements/block*size;
            assert.equal(t.shape.at(-1)%block,0);
            assert.equal(t.offset,align(end));
            end=t.offset+bytes;
            const layer=t.name.startsWith('blk.')?Number(t.name.split('.')[1]):-1;
            const isDraft=file.role==='draft', expert=t.name.endsWith('_exps.weight');
            const devices=isDraft?draft:target;
            let placement='NVMe';
            if(expert){
                const counts=isDraft?layout.draftExperts:layout.targetExperts;
                assert.equal(sum(counts),t.shape[0]);
                for(const r of ranks)devices[r]+=bytes/t.shape[0]*counts[r];
                placement='EP6';
            }else if(file.role!=='engram'){
                placement=isDraft?layout.head:layer>=0?owner(layer):t.name==='token_embd.weight'?layout.embedding:layout.head;
                devices[placement]+=bytes;
                if(['output.weight','markov_w2.weight'].includes(t.name)){
                    assert.equal(sum(layout.draftHeadRows),t.shape[0]);
                    for(const r of ranks)if(r!==layout.head)tpCopies[r]+=bytes/t.shape[0]*layout.draftHeadRows[r];
                }
            }
            rows.push({role:file.role,fileIndex,name:t.name,layer,shape:t.shape.join('x'),type:t.type,
                elements,offset:t.offset,bytes,placement});
        }
        assert(end===file.size||align(end)===file.size);
    }
    const table=rows.find(x=>x.role==='engram'), tableRows=sum(cfg.engram_num_embeddings);
    const rowBytes=table.bytes/tableRows;
    assert.equal(rowBytes,264);
    assert.equal(new Set(rows.map(t=>t.role+'/'+t.name)).size,1121);
    assert.equal(sum(target)+sum(draft)+table.bytes,sum(rows.map(x=>x.bytes)));
    let crossings=0;
    for(let i=0;i<512;i++){
        if((table.offset+i*rowBytes)%page+rowBytes>page)crossings+=Math.ceil((tableRows-i)/512);
    }
    const storage={tableRows,rowBytes,tableBytes:table.bytes,rowsPerTargetToken:engramRows,
        packedBytesPerTargetToken:engramRows*rowBytes,straddleFraction:crossings/tableRows,
        coldBytesPerTargetToken:engramRows*page*(1+crossings/tableRows)};
    return {rows,storage};
}
const {rows,storage}=inventory();
const byName=(role,name)=>rows.find(t=>t.role===role&&t.name===name);
const blocks=Object.fromEntries(['target','draft'].map(role=>[role,Array.from(
    {length:role==='target'?cfg.num_hidden_layers:cfg.num_nextn_predict_layers},
    (_,i)=>rows.filter(t=>t.role===role&&t.layer===i))]));
const head=byName('target','output.weight'), embedding=byName('target','token_embd.weight');
const w1=byName('draft','markov_w1.weight'), w2=byName('draft','markov_w2.weight');
const project=byName('draft','fc.weight');
const defaultRates={...layout.assumptions,memoryGBs:ranks.map(()=>proxy.bandwidth),
    vectorTF:ranks.map(()=>proxy.vector),matrixTF:ranks.map(()=>proxy.matrix),links:[]};

function checkRates(rates){
    assert.deepEqual(Object.keys(rates).sort(),Object.keys(defaultRates).sort());
    const positive=x=>Number.isFinite(x)&&x>0;
    for(const k of ['memoryGBs','vectorTF','matrixTF']){
        assert(Array.isArray(rates[k])&&rates[k].length===6&&rates[k].every(positive),k);
    }
    for(const k of ['peerGBs','peerUs','hostGBs','hostUs','sharedGBs','randomReadIOPS','storageGBs','readUs']){
        assert(positive(rates[k]),k);
    }
    assert(Number.isFinite(rates.hitFraction)&&rates.hitFraction>=0&&rates.hitFraction<=1);
    assert([2,4].includes(rates.pullBytes)&&[264,1024].includes(rates.uploadBytes));
    assert(['direct','staged'].includes(rates.route));
    assert(Array.isArray(rates.links));
    const keys=new Set();
    for(const link of rates.links){
        const {src,dst,GBs,us,route}=link, key=src+'-'+dst;
        assert(ranks.includes(src)&&ranks.includes(dst)&&src!==dst&&!keys.has(key));
        assert(positive(GBs)&&positive(us)&&['direct','staged'].includes(route));
        keys.add(key);
    }
}

export const stageNames=['handoff_engram','hc_norm','qkv_proj','commit_src','select_topk',
    'mla_attn','wo_ab','router_top6','shexp','ep_moe','head'];
const stageForGroup={
    'target-embedding':'handoff_engram',streams:'handoff_engram',lookup:'handoff_engram',
    'target-hc-act':'hc_norm',
    'target-KV':'mla_attn','index-search':'select_topk',mirror:'select_topk',
    'target-experts':'ep_moe','target-pull':'ep_moe','target-return':'ep_moe','target-head':'head'
};
function tensorStage(name){
    if(name.includes('.engram_'))return 'handoff_engram';
    if(name.includes('.hc_')||/\.(attn|ffn)_norm\./.test(name))return 'hc_norm';
    if(name.includes('.attn_output_'))return 'wo_ab';
    if(name.includes('.attn_compressor_')||/\.indexer\.(attn_k|k_norm)\./.test(name))return 'commit_src';
    if(name.includes('.indexer.'))return 'select_topk';
    if(name.includes('_shexp.'))return 'shexp';
    if(name.includes('.ffn_gate_inp.')||name.includes('.exp_probs_'))return 'router_top6';
    if(name.includes('.attn_sinks.'))return 'mla_attn';
    assert(/\.attn_(q_|kv)/.test(name),'Unmapped target tensor '+name);
    return 'qkv_proj';
}

function losslessVscaleForType(type,cal){
    const fpi=cal.losslessFpi[type];
    return fpi?fpi/2.0:1.0;
}

export function budget(rates,mode,phase,context,m,accepted,skew=false,detail=false,chunk=null,calibration=null){
    const cal=normalizeCalibration(calibration);
    const draft=phase==='dspark', prefill=phase.startsWith('prefill'), tp=draft&&rates.route==='direct'&&
        !rates.links.some(l=>l.route==='staged');
    const operations=[],links=[],rankBytes=zeros(),rankFlops=zeros(),rankIn=zeros(),rankOut=zeros();
    const vectorUs=zeros(),matrixUs=zeros();
    const counters={expertCalls:0,expertOutputBytes:0,remoteExpertBytes:0,mirrorBytes:0,
        ownerTransfers:0,ownerBytes:0,embeddingTransfers:0,embeddingBytes:0};
    let gpuUs=0,fabricUs=0,hostUs=0,peerBytes=0,fabricBytes=0;
    const id=[mode,phase,context,m,skew?'skew':'spread'].join('-');
    const attribution=new Map();
    function allocate(stage,group,layer,us){
        chunk.stages[stage]+=us;
        if(!detail||!us)return;
        const key=[stage,group,layer].join('/');
        const row=attribution.get(key)??{stage,group,layer,modeledUs:0};
        row.modeledUs+=us;
        attribution.set(key,row);
    }
    function charge(group,layer,us){
        if(!chunk?.stages)return;
        const name=stageForGroup[group];
        if(name)allocate(name,group,layer,us);
        else if(group==='draft-taps'||group==='draft-ring')allocate('inject',group,layer,us);
        else if(group.startsWith('draft-')||['markov','markov-column','argmax','head-input'].includes(group))
            allocate('draft',group,layer,us);
        else throw Error('Unmapped group '+group);
    }
    function work(group,layer,job,matrix=false,parts=null,bwOverride=null){
        const times=zeros();
        let limiting=0;
        for(const r of ranks){
            const spec=job(r);
            if(!spec)continue;
            const useMatrix=matrix&&mode==='balanced'&&(prefill||!!chunk);
            const [bytes,flops,vscale=1.0]=spec;
            const rate=useMatrix?rates.matrixTF[r]:(rates.vectorTF[r]*vscale);
            const bw=bwOverride??rates.memoryGBs[r];
            (useMatrix?matrixUs:vectorUs)[r]+=flops/(1e6*rate);
            rankBytes[r]+=bytes;
            rankFlops[r]+=flops;
            const memory=bytes/(1000*bw),compute=flops/(1e6*rate);
            times[r]=Math.max(memory,compute);
            if(parts)limiting=Number(compute>memory);
            if(detail)operations.push({id,group,layer,rank:r,bytes:round(bytes),flops:round(flops),
                localUs:round(times[r]),compute:useMatrix?'matrix':'vector',rateTF:rate});
        }
        const duration=Math.max(...times);
        gpuUs+=duration;
        if(parts){
            // M2 splits compute-bound fused groups by scaled FLOPs (p[3] = flops / vscale_t)
            // so slower-quant instruction time never leaks into F32/BF16 stages (commit_src, router_top6).
            const weightIdx=limiting===1?3:0;
            const total=sum(parts.map(p=>p[weightIdx]));
            if(total)for(const p of parts)allocate(p[2],group,layer,duration*p[weightIdx]/total);
        }else charge(group,layer,duration);
    }
    function local(group,layer,rank,bytes,flops,matrix=false,parts=null,vscale=1.0,bwOverride=null){
        work(group,layer,r=>rank===r?[bytes,flops,vscale]:null,matrix,parts,bwOverride);
    }
    function move(group,layer,edges){
        let slowest=0,total=0,sharedPort=0,maxLatency=0;
        for(const [src,dst,bytes] of edges){
            if(!bytes||src===dst)continue;
            const host=src==='host';
            const override=rates.links.find(l=>l.src===src&&l.dst===dst);
            const route=host?'upload':override?.route??rates.route;
            const staged=route==='staged', legs=staged?2:1;
            const bandwidth=override?.GBs??(host||staged?rates.hostGBs:rates.peerGBs);
            const latency=override?.us??(host||staged?rates.hostUs:rates.peerUs);
            const hops=override?1:legs;
            const transfer=bytes*hops/(1000*bandwidth);
            slowest=Math.max(slowest,transfer+latency*hops);
            sharedPort+=transfer;
            maxLatency=Math.max(maxLatency,latency*hops);
            total+=bytes*legs;
            if(!host){
                peerBytes+=bytes;
                fabricBytes+=bytes*legs;
                rankOut[src]+=bytes;
            }
            rankIn[dst]+=bytes;
            if(detail)links.push({id,group,layer,src,dst,route,bytes,fabricBytes:bytes*legs,
                isolatedUs:round(transfer+latency*hops)});
        }
        const duration=Math.max(slowest,sharedPort+maxLatency,total/(1000*rates.sharedGBs)+maxLatency);
        charge(group,layer,duration);
        if(edges[0]?.[0]==='host')hostUs+=duration;
        else fabricUs+=duration;
    }
    function embed(role,n,dst){
        if(dst!==layout.embedding){
            counters.embeddingTransfers++;
            counters.embeddingBytes+=n*row;
        }
        local(role+'-embedding',-1,layout.embedding,embedding.bytes*n/cfg.vocab_size,0);
        move(role+'-embedding',-1,[[layout.embedding,dst,n*row]]);
    }
    function transformer(role,n){
        const isDraft=role==='draft', k=isDraft?cfg.dspark_num_experts_per_tok:cfg.num_experts_per_tok;
        const counts=isDraft?layout.draftExperts:layout.targetExperts;
        let prev=isDraft?layout.head:0;
        for(const [i,tensors] of blocks[role].entries()){
            if(!isDraft&&chunk&&i>=chunk.layers)break;
            const r=isDraft?layout.head:owner(i);
            if(prev!==r){
                const bytes=n*(row+4)*cfg.hc_mult;
                counters.ownerTransfers++;
                counters.ownerBytes+=bytes;
                move('streams',i,[[prev,r,bytes]]);
            }
            prev=r;
            let expertBytes=0,expertCells=0;
            const parts=new Map();
            for(const t of tensors){
                if(t.placement==='EP6'){
                    expertBytes+=t.bytes/sum(counts);
                    expertCells+=t.elements/sum(counts);
                    continue;
                }
                const group=t.name.includes('.engram_')?'engram':t.name.includes('.ffn_')?'shared-router':
                    t.name.includes('.indexer.')?'index':t.name.includes('.hc_')?'hc':'attention';
                const part=parts.get(group)??{bytes:0,flops:0,scaledFlops:0,split:chunk?.stages&&!isDraft?[]:null};
                const flops=t.shape.includes('x')?2*t.elements*n:0;
                const vscaleT=(cal.m2&&mode==='lossless'&&!isDraft)?losslessVscaleForType(t.type,cal):1.0;
                const scaledFlops=flops/vscaleT;
                part.bytes+=t.bytes;
                part.flops+=flops;
                part.scaledFlops+=scaledFlops;
                if(part.split)part.split.push([t.bytes,flops,tensorStage(t.name),scaledFlops]);
                parts.set(group,part);
            }
            for(const [group,{bytes,flops,scaledFlops,split}] of parts){
                const vscaleG=(cal.m2&&mode==='lossless'&&!isDraft&&flops>0&&scaledFlops>0)?(flops/scaledFlops):1.0;
                local(role+'-'+group,i,r,bytes,flops,!chunk||group!=='hc',split,vscaleG);
            }
            // M1: HC stream activation R/W DRAM traffic when n >= hcStreamMinM (160).
            if(cal.m1&&!isDraft&&n>=cal.hcStreamMinM){
                const streamBytes=2*cal.hcStreamRwPasses*n*cfg.hc_mult*hidden*4;
                local('target-hc-act',i,r,streamBytes,0,false);
            }
            const ratio=isDraft?0:cfg.compress_ratios[i];
            const compressed=ratio?Math.floor((context+n)/ratio):0;
            const window=isDraft?Math.min(windowSize,context)+n:Math.min(windowSize,context+n);
            const keys=window+Math.min(compressed,cfg.index_topk);
            // M2: Lossless MLA separate mul+add ceiling (vscale = fpi.mla / 2.0 = 0.5).
            const kvVscale=(cal.m2&&mode==='lossless'&&!isDraft)?(cal.losslessFpi.mla/2.0):1.0;
            // M3: L2-resident KV traffic in Balanced when active KV+index cache fits <= l2BudgetBytes (16 MiB).
            const kvWorkingBytes=(context+n)*(cfg.head_dim+cfg.index_head_dim)*2;
            const kvBwOverride=(cal.m3&&mode==='balanced'&&!isDraft&&kvWorkingBytes<=cal.l2BudgetBytes)?cal.l2ReadGBs:null;
            local(role+'-KV',i,r,keys*cfg.head_dim*2*n,4*cfg.num_attention_heads*cfg.head_dim*keys*n,
                !!chunk&&!isDraft,null,kvVscale,kvBwOverride);
            if(!isDraft&&cfg.index_source_layer_ids.includes(i)){
                const scanned=Math.min(compressed,cfg.candidate_topk_blocks*cfg.candidate_block_size);
                local('index-search',i,r,scanned*cfg.index_head_dim*2*n,
                    2*cfg.index_n_heads*cfg.index_head_dim*scanned*n);
            }
            if(!isDraft&&i===layout.mirrorSource){
                const candidates=Math.min(Math.ceil(compressed/cfg.candidate_block_size),cfg.candidate_topk_blocks);
                const bytes=n*((cfg.head_dim+cfg.index_head_dim)*2+candidates*4);
                counters.mirrorBytes+=bytes*layout.mirrorDestinations.length;
                move('mirror',i,layout.mirrorDestinations.map(dst=>[r,dst,bytes]));
            }
            const hits=zeros();
            for(let h=0;h<n*k;h++)hits[(r+1+(skew?0:h))%6]++;
            const peers=ranks.filter(p=>r!==p&&hits[p]);
            const half=chunk&&mode==='balanced'&&!isDraft;
            // M4: Balanced Ep6TokenRows INT8 pull (6,400 B/tok instead of FP16 10,240 B/tok).
            const pull=(cal.m4&&half)?cal.pullRowBytes:hidden*(chunk?(half?2:4):rates.pullBytes);
            const result=half&&i!==0?hidden*2:row;
            counters.expertCalls++;
            counters.expertOutputBytes+=n*k*result;
            counters.remoteExpertBytes+=sum(peers.map(p=>Math.min(hits[p],n)*pull+hits[p]*result));
            move(role+'-pull',i,peers.map(p=>[r,p,Math.min(hits[p],n)*pull]));
            work(role+'-experts',i,p=>hits[p]?
                [expertBytes*Math.min(hits[p],counts[p]),2*expertCells*hits[p]]:null,true);
            move(role+'-return',i,peers.map(p=>[p,r,hits[p]*result]));
        }
    }
    function inject(n){
        const taps=Math.min(n,windowSize);
        local('draft-taps',-1,layout.head,project.bytes,2*project.elements*taps,true);
        for(const [i,layer] of blocks.draft.entries()){
            const kv=layer.find(t=>t.name.endsWith('.attn_kv.weight'));
            local('draft-ring',i,layout.head,kv.bytes,2*kv.elements*taps,true);
        }
    }
    if(draft){
        const n=layout.spec, proposals=chunk?.proposals??n;
        embed('draft',n,layout.head);
        transformer('draft',n);
        if(tp)move('head-input',-1,ranks.map(r=>[layout.head,r,row*proposals]));
        work('draft-head',-1,r=>{
            const fraction=tp?layout.draftHeadRows[r]/cfg.vocab_size:Number(r===layout.head);
            return fraction?[(head.bytes+w2.bytes*(chunk?proposals:1))*fraction,
                2*(head.elements+w2.elements)*proposals*fraction]:null;
        },!!chunk);
        local('markov',-1,layout.head,w1.bytes*proposals/cfg.vocab_size,0);
        if(tp)for(let j=0;j<proposals;j++){
            move('markov-column',j,ranks.map(r=>[layout.head,r,cfg.dspark_markov_rank*2]));
            move('argmax',j,ranks.map(r=>[r,layout.head,8]));
        }
    }
    embed('target',m,0);
    for(const i of cfg.engram_layer_ids){
        move('lookup',i,[['host',owner(i),rates.uploadBytes*engramRows*m/cfg.engram_layer_ids.length]]);
    }
    transformer('target',m);
    if(!chunk||chunk.head)local('target-head',-1,layout.head,head.bytes,2*head.elements*(prefill?1:m),true);
    const committed=prefill?m:accepted+1;
    if(chunk){
        if(chunk.taps)inject(chunk.taps);
    }else if(draft||phase==='prefill-dspark')inject(committed);
    const misses=m*engramRows*(1-rates.hitFraction);
    const diskBytes=misses*storage.coldBytesPerTargetToken/engramRows;
    const ioUs=misses?Math.max(rates.readUs,misses*1e6/rates.randomReadIOPS,diskBytes/(rates.storageGBs*1000)):0;
    const serial=gpuUs+fabricUs+hostUs+ioUs;
    if(chunk?.stages){
        chunk.stages.disk=0;
        allocate('disk','engram-reads',-1,ioUs);
        assert(Math.abs(sum(Object.values(chunk.stages))-serial)<1e-5,'Stage totals differ from the call');
    }
    const resources={
        localMemory:Math.max(...ranks.map(r=>rankBytes[r]/(rates.memoryGBs[r]*1000))),
        vector:Math.max(...vectorUs),matrix:Math.max(...matrixUs),
        sharedFabric:fabricBytes/(1000*rates.sharedGBs),upload:hostUs,lookup:ioUs};
    const resourceUs=Math.max(...Object.values(resources));
    const summary={id,mode,phase,context,rows:m,committed,headTP:tp,peerBytes,fabricBytes,
        lookupBytes:m*storage.packedBytesPerTargetToken,expectedReadBytes:round(diskBytes),
        gpuUs:round(gpuUs),fabricUs:round(fabricUs),uploadUs:round(hostUs),ioUs:round(ioUs),
        serialUs:round(serial),serialTokS:round(committed*1e6/serial),
        limitingResource:Object.keys(resources).find(k=>resources[k]===resourceUs),
        resourceTokS:round(committed*1e6/resourceUs),
        overlapTokS:round(committed*1e6/Math.max(gpuUs+fabricUs,ioUs+hostUs))};
    const usage=ranks.map(rank=>({id,rank,localBytes:round(rankBytes[rank]),flops:round(rankFlops[rank]),
        incomingBytes:rankIn[rank],outgoingBytes:rankOut[rank]}));
    const layers=Array.from(attribution.values(),r=>({...r,modeledUs:round(r.modeledUs)}));
    return {summary,counters,operations,links,usage,layers,resources:{id,...Object.fromEntries(
        Object.entries(resources).map(([k,v])=>[k+'Us',round(v)]))}};
}

export function sequenceBudget(rates,request,withStages=false,onCall=null,calibration=null){
    const cal=normalizeCalibration(calibration);
    checkRates(rates);
    const {mode,inputTokens,outputTokens,prefillChunk,rowCone,steps}=request;
    assert.deepEqual(Object.keys(request).sort(),
        ['inputTokens','mode','outputTokens','prefillChunk','rowCone','steps']);
    assert(layout.modes.includes(mode)&&typeof rowCone==='boolean');
    assert([inputTokens,outputTokens,prefillChunk].every(x=>Number.isSafeInteger(x)&&x>0));
    assert(outputTokens>=2&&inputTokens+outputTokens<=cfg.max_position_embeddings);
    assert(prefillChunk<=512&&prefillChunk>=windowSize,'Use a 128 to 512 row prefill chunk');
    assert(steps===null||Array.isArray(steps),'Use null for plain decode or a DSpark schedule');
    const speculative=steps!==null, calls=[];
    function add(phase,context,n,committed,layers,head,taps,proposals=0){
        const options={layers,head,taps,proposals};
        if(withStages)options.stages=Object.fromEntries([...stageNames,'draft','inject'].map(key=>[key,0]));
        const result=budget(rates,mode,phase,context,n,committed-1,false,!!onCall,options,cal);
        if(onCall)onCall(result,calls.length);
        const {summary,counters}=result;
        calls.push({...summary,...options,...counters});
    }
    for(let pos=0;pos<inputTokens;pos+=prefillChunk){
        const n=Math.min(prefillChunk,inputTokens-pos), future=inputTokens-pos-n;
        const taps=speculative?Math.min(n,Math.max(0,windowSize-future)):0;
        const layers=rowCone&&future&&!taps?Math.max(layout.mirrorSource+1,
            cfg.num_hidden_layers+1-Math.ceil(future/(windowSize-1))):cfg.num_hidden_layers;
        add(speculative?'prefill-dspark':'prefill',pos,n,n,layers,!future,taps);
    }
    const split=calls.length;
    let remaining=outputTokens-1;
    if(speculative)assert(steps.length<=remaining,'Too many steps');
    for(let i=0;remaining>0;i++){
        const step=speculative?steps[i]:[1,1];
        assert(Array.isArray(step)&&step.length===2&&step.every(Number.isSafeInteger),'Missing or invalid step '+i);
        const [n,committed]=step;
        assert(n>=1&&n<=Math.min(remaining,layout.spec+1)&&committed>0&&committed<=n,'Invalid width or commit count');
        assert(!speculative||n>1||remaining===1,'Empty drafts are outside the linear model');
        add(n>1?'dspark':'plain',inputTokens+outputTokens-1-remaining,n,committed,
            cfg.num_hidden_layers,true,speculative?committed:0,n>1?Math.min(remaining-1,layout.spec):0);
        remaining-=committed;
        if(speculative&&!remaining)assert.equal(i+1,steps.length,'Unused steps');
    }
    function totals(rows){
        const keys=['rows','committed','gpuUs','fabricUs','ioUs','uploadUs','serialUs','peerBytes','fabricBytes',
            'lookupBytes','expectedReadBytes','expertCalls','expertOutputBytes','remoteExpertBytes',
            'mirrorBytes','ownerTransfers','ownerBytes','embeddingTransfers','embeddingBytes','taps'];
        const result=Object.fromEntries(keys.map(k=>[k,round(sum(rows.map(c=>c[k])))]));
        result.serialTokS=round(result.committed*1e6/result.serialUs);
        result.skippedBlockRows=sum(rows.map(c=>(cfg.num_hidden_layers-c.layers)*c.rows));
        return result;
    }
    return {
        schema:'mlbottleneck.ep6-sequence.physical-v1',
        formulaVersion:FORMULA_VERSION,
        calibration:cal,
        status:'unmeasured',
        revision:meta.revision,
        ratesSha256:digest(encode(rates)),
        requestSha256:digest(encode(request)),
        calculatorSha256:selfSha256,
        baselineCalculatorSha256,
        request,
        prefill:totals(calls.slice(0,split)),
        decode:totals(calls.slice(split)),
        calls,
    };
}

export function stageGaps(rates,request,diag,log,calibration=null){
    const cal=normalizeCalibration(calibration);
    const sequence=sequenceBudget(rates,request,true,null,cal);
    const {mode,inputTokens,outputTokens,prefillChunk,steps}=request;
    assert.equal(diag.mode,mode);
    assert.equal(diag.spec,steps?layout.spec:0);
    assert.equal(diag.env?.B70_DSV41_BLOCK_PROFILE,'1','Need a separate block-profile run');
    assert.equal(diag.stderrFaults,0);
    assert.equal(diag.journalFaultDelta,0);
    assert(Number.isInteger(diag.warmups)&&diag.warmups>=1&&diag.warmupRuns.length===diag.warmups);
    assert(log.includes('Loaded DeepSeek-V4.1-Flash-1214 ')&&
        log.includes('6 cards,')&&log.includes('prefill_chunk='+prefillChunk+' ')&&
        log.includes('kv=f16 ')&&log.includes('p2p_edges=30/30'),'Check model, chunk size, KV and layout');
    assert.equal(diag.info.ready.split(' ').includes('mode='+mode),true);
    assert(rates.route==='direct'&&rates.links.every(l=>l.route==='direct'),'Expected direct EP6 rates');
    const rows=log.split(/\r?\n/).filter(s=>s.startsWith('[DeepSeek41] block_profile:'));
    assert(diag.runs.length>0&&rows.length===diag.warmups+diag.runs.length,'Need one interval per reset');
    const skipped=log.match(/causal_cone_pf skipped \d+ block passes, (\d+) block rows/);
    assert.equal(Number(skipped?.[1]??0),sequence.prefill.skippedBlockRows*rows.length,'Different layer schedule');
    if(steps){
        const spec=log.match(/spec dspark\(k=5\): (\d+) verify steps, (\d+) drafted, (\d+) accepted/);
        const calls=sequence.calls.filter(c=>c.phase==='dspark');
        const counts=[calls.length,sum(calls.map(c=>c.rows-1)),sum(calls.map(c=>c.committed-1))];
        assert(!/[1-9]\d* branched,/.test(log),'Branched verification needs a separate model');
        assert.deepEqual(spec?.slice(1).map(Number),counts.map(n=>n*rows.length),'Different DSpark counters');
    }
    const intervals=rows.slice(diag.warmups).map((row,i)=>{
        const run=diag.runs[i];
        assert.equal(run.tokens,outputTokens);
        assert.equal(run.outputSha256,diag.runs[0].outputSha256,'Outputs differ between repetitions');
        assert(run.fedLine.startsWith('@@FED '+inputTokens+' ')&&run.fedLine.includes('restored=0 eval='+inputTokens+' '),
            'Expected a fresh matching prompt');
        assert([run.firstMs,run.decodeMs].every(v=>Number.isFinite(v)&&v>0));
        const fields=Object.fromEntries(row.split(' ').filter(v=>v.includes('=')).map(v=>v.split('=')));
        assert.equal(Number(fields.tokens),sequence.prefill.rows+sequence.decode.rows,'Target row count differs');
        assert.equal(Number(fields.forward_calls),sequence.calls.length,'Target call count differs');
        const times=Object.fromEntries(stageNames.map(key=>{
            const value=fields[key+'_s'];
            assert(value&&Number.isFinite(+value)&&+value>=0,'Invalid '+key);
            return [key,round(1000*value)];
        }));
        assert(sum(Object.values(times))<=run.firstMs+run.decodeMs+0.1,'Counters exceed diagnostic wall time');
        return times;
    });
    const median=values=>{
        values.sort((a,b)=>a-b);
        const half=Math.floor(values.length/2);
        return values.length%2?values[half]:(values[half-1]+values[half])/2;
    };
    const ms=(key,phase)=>sum(sequence.calls.filter(c=>c.phase.startsWith(phase)).map(c=>c.stages[key]))/1000;
    const stages=stageNames.map(stage=>{
        const observedMs=median(intervals.map(row=>row[stage]));
        const prefill=ms(stage,'prefill'),verify=ms(stage,'dspark'),single=ms(stage,'plain');
        const modeledMs=prefill+verify+single;
        return {stage,observedMs:round(observedMs),modeledMs:round(modeledMs),gapMs:round(observedMs-modeledMs),
            modelPrefillMs:round(prefill),modelVerifyMs:round(verify),modelSingleMs:round(single)};
    }).sort((a,b)=>b.gapMs-a.gapMs);
    const maeMs=round(sum(stages.map(s=>Math.abs(s.gapMs)))/stages.length);
    return {
        schema:'mlbottleneck.ep6-stage-gaps.physical-v1',
        formulaVersion:FORMULA_VERSION,
        calibration:cal,
        scope:'profiled target, prefill and decode combined',
        mode,inputTokens,outputTokens,intervals:intervals.length,warmupsExcluded:diag.warmups,
        ratesSha256:sequence.ratesSha256,
        calculatorSha256:selfSha256,
        baselineCalculatorSha256,
        requestSha256:digest(encode(request)),
        stderrSha256:digest(log),
        maeMs,
        stages,
        outsideTargetModelMs:Object.fromEntries(['draft','inject','disk'].map(key=>
            [key,round(ms(key,''))])),
    };
}

function writeReplayCalibrated(replayDir,outDir,presetName='physical-v1'){
    const cal=calibrationPreset(presetName);
    const ratesPath=path.join(replayDir,'rates.json');
    const sourcePath=path.join(replayDir,'source.json');
    const rates=JSON.parse(fs.readFileSync(ratesPath,'utf8'));
    const source=JSON.parse(fs.readFileSync(sourcePath,'utf8'));
    assert.equal(source.schema,'mlbottleneck.ep6-full-accept.v1','Unsupported replay schema');
    const outNamespace=path.resolve(outDir);
    assert(path.resolve(replayDir)!==outNamespace,'Calibrated outputs must go to a separate namespace, not over frozen replays');
    fs.mkdirSync(outNamespace,{recursive:true});
    const manifest={
        schema:'mlbottleneck.ep6-calibrated-manifest.v1',
        formulaVersion:FORMULA_VERSION,
        calibration:cal,
        calculatorSha256:selfSha256,
        baselineCalculatorSha256,
        replayId:path.basename(path.resolve(replayDir)),
        sourceSha256:digest(fs.readFileSync(sourcePath)),
        ratesSha256:digest(encode(rates)),
        files:{},
    };
    for(const mode of ['lossless','balanced']){
        const item=source.modes[mode];
        const reqPath=path.join(replayDir,mode+'.request.json');
        const request=JSON.parse(fs.readFileSync(reqPath,'utf8'));
        const log=item.logFields.join('\n')+'\n';
        const seq=sequenceBudget(rates,request,true,null,cal);
        const gaps=stageGaps(rates,request,item.diagnostic,log,cal);
        const seqFile=mode+'.physical-v1.sequence.json';
        const gapsFile=mode+'.physical-v1.gaps.json';
        const seqBytes=Buffer.from(encode(seq),'utf8');
        const gapsBytes=Buffer.from(encode(gaps),'utf8');
        fs.writeFileSync(path.join(outNamespace,seqFile),seqBytes);
        fs.writeFileSync(path.join(outNamespace,gapsFile),gapsBytes);
        manifest.files[seqFile]={sha256:digest(seqBytes),bytes:seqBytes.length};
        manifest.files[gapsFile]={sha256:digest(gapsBytes),bytes:gapsBytes.length};
    }
    const manifestBytes=Buffer.from(encode(manifest),'utf8');
    fs.writeFileSync(path.join(outNamespace,'manifest.physical-v1.json'),manifestBytes);
    return manifest;
}

if(process.argv[1]&&path.resolve(process.argv[1])===selfPath){
    const args=process.argv.slice(2);
    let preset='physical-v1';
    const pos=[];
    for(let i=0;i<args.length;i++){
        if(args[i]==='--variant'&&i+1<args.length){
            preset=args[++i];
        }else{
            pos.push(args[i]);
        }
    }
    const [cmd,a1,a2,a3,a4]=pos;
    if(cmd==='sequence'&&a1&&a2&&a3&&!a4){
        const result=sequenceBudget(JSON.parse(fs.readFileSync(a1,'utf8')),
            JSON.parse(fs.readFileSync(a2,'utf8')),true,null,calibrationPreset(preset));
        fs.writeFileSync(a3,encode(result),{flag:'wx'});
    }else if(cmd==='gaps'&&a1&&a2&&a3&&a4&&a3.endsWith('.json')){
        const log=fs.readFileSync(a3.slice(0,-5)+'.stderr.log','utf8');
        const result=stageGaps(JSON.parse(fs.readFileSync(a1,'utf8')),
            JSON.parse(fs.readFileSync(a2,'utf8')),JSON.parse(fs.readFileSync(a3,'utf8')),
            log,calibrationPreset(preset));
        fs.writeFileSync(a4,encode(result),{flag:'wx'});
    }else if(cmd==='replay'&&a1&&a2&&!a3){
        const manifest=writeReplayCalibrated(a1,a2,preset);
        console.log(JSON.stringify({replayId:manifest.replayId,preset,calculatorSha256:manifest.calculatorSha256,files:manifest.files}));
    }else{
        throw new Error('Use [--variant before|m1|m2|m3|m4|physical-v1] sequence RATES REQUEST OUT | gaps RATES REQUEST DIAG OUT | replay REPLAY_DIR OUT_DIR');
    }
}
