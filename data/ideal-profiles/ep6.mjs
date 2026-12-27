// Offline Arcane EP6 budgets. No network, GPU runtime or checkpoint payload is required.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {fileURLToPath} from 'node:url';

const root=fileURLToPath(new URL('.',import.meta.url));
const read=f=>fs.readFileSync(path.join(root,f));
const json=f=>JSON.parse(read(f));
const digest=x=>createHash('sha256').update(x).digest('hex');
const entry=json('index.json').systems.find(p=>p.case==='dsf41-1214');
const layout=json(entry.layout), meta=json(entry.model), cfg=meta.config.text_config;
const proxy=json(entry.rateProxy).device;
const ranks=[0,1,2,3,4,5], sum=a=>a.reduce((x,y)=>x+y,0), zeros=()=>ranks.map(()=>0);
const hidden=cfg.hidden_size, windowSize=cfg.sliding_window, row=hidden*4, page=layout.blockBytes;
const owner=i=>layout.owners.findIndex(end=>end>i)-1;
const round=x=>Number(x.toFixed(4)), encode=x=>JSON.stringify(x,null,2)+'\n';
const csv=rows=>[Object.keys(rows[0]),...rows.map(r=>Object.values(r))].map(r=>r.join(',')).join('\n')+'\n';
const engramRows=cfg.engram_layer_ids.length*(cfg.engram_max_ngram_size-1)*cfg.engram_n_heads;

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
    // Uniform row indices. Each unmerged miss is one 4K or 8K O_DIRECT request.
    let crossings=0;
    for(let i=0;i<512;i++){
        if((table.offset+i*rowBytes)%page+rowBytes>page)crossings+=Math.ceil((tableRows-i)/512);
    }
    const storage={tableRows,rowBytes,tableBytes:table.bytes,rowsPerTargetToken:engramRows,
        packedBytesPerTargetToken:engramRows*rowBytes,straddleFraction:crossings/tableRows,
        coldBytesPerTargetToken:engramRows*page*(1+crossings/tableRows)};
    const memory=ranks.map(rank=>({rank,firstLayer:layout.owners[rank],lastLayer:layout.owners[rank+1]-1,
        expertsPerLayer:layout.targetExperts[rank],draftExpertsPerLayer:layout.draftExperts[rank],
        targetBytes:target[rank],draftBytes:draft[rank],draftHeadCopies:tpCopies[rank],
        withDraftTPBytes:target[rank]+draft[rank]+tpCopies[rank]}));
    return {rows,memory,storage};
}
const {rows,memory,storage}=inventory();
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

// Names match Arcane's block_profile timers. Drafting, tap injection and
// asynchronous disk service are outside the target-layer comparison.
const stageNames=['handoff_engram','hc_norm','qkv_proj','commit_src','select_topk',
    'mla_attn','wo_ab','router_top6','shexp','ep_moe','head'];
const stageForGroup={
    'target-embedding':'handoff_engram',streams:'handoff_engram',lookup:'handoff_engram',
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

// Each group runs on one owner or on all ranks in parallel. Dependences between
// groups are serialized. Link fan-out shares a source and a fabric budget.
function budget(rates,mode,phase,context,m,accepted,skew=false,detail=false,chunk=null){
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
    function work(group,layer,job,matrix=false,parts=null){
        const times=zeros();
        let limiting=0;
        for(const r of ranks){
            const spec=job(r);
            if(!spec)continue;
            const useMatrix=matrix&&mode==='balanced'&&(prefill||!!chunk);
            const [bytes,flops]=spec, rate=(useMatrix?rates.matrixTF:rates.vectorTF)[r];
            (useMatrix?matrixUs:vectorUs)[r]+=flops/(1e6*rate);
            rankBytes[r]+=bytes;
            rankFlops[r]+=flops;
            const memory=bytes/(1000*rates.memoryGBs[r]),compute=flops/(1e6*rate);
            times[r]=Math.max(memory,compute);
            if(parts)limiting=Number(compute>memory);
            if(detail)operations.push({id,group,layer,rank:r,bytes:round(bytes),flops:round(flops),
                localUs:round(times[r]),compute:useMatrix?'matrix':'vector',rateTF:rate});
        }
        const duration=Math.max(...times);
        gpuUs+=duration;
        if(parts){
            // A single owner's fused budget is shared in proportion to the
            // limiting resource. Never sum separate rooflines for its tensors.
            const total=sum(parts.map(p=>p[limiting]));
            if(total)for(const p of parts)allocate(p[2],group,layer,duration*p[limiting]/total);
        }else charge(group,layer,duration);
    }
    function local(group,layer,rank,bytes,flops,matrix=false,parts=null){
        work(group,layer,r=>rank===r?[bytes,flops]:null,matrix,parts);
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
            // Overrides are measured end to end. Only an assumed staged path pays two host legs here.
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
                const part=parts.get(group)??{bytes:0,flops:0,split:chunk?.stages&&!isDraft?[]:null};
                const flops=t.shape.includes('x')?2*t.elements*n:0;
                part.bytes+=t.bytes;
                part.flops+=flops;
                if(part.split)part.split.push([t.bytes,flops,tensorStage(t.name)]);
                parts.set(group,part);
            }
            for(const [group,{bytes,flops,split}] of parts)local(role+'-'+group,i,r,bytes,flops,!chunk||group!=='hc',split);
            const ratio=isDraft?0:cfg.compress_ratios[i];
            const compressed=ratio?Math.floor((context+n)/ratio):0;
            const window=isDraft?Math.min(windowSize,context)+n:Math.min(windowSize,context+n);
            const keys=window+Math.min(compressed,cfg.index_topk);
            local(role+'-KV',i,r,keys*cfg.head_dim*2*n,4*cfg.num_attention_heads*cfg.head_dim*keys*n,!!chunk&&!isDraft);
            if(!isDraft&&cfg.index_source_layer_ids.includes(i)){
                const scanned=Math.min(compressed,cfg.candidate_topk_blocks*cfg.candidate_block_size);
                local('index-search',i,r,scanned*cfg.index_head_dim*2*n,
                    2*cfg.index_n_heads*cfg.index_head_dim*scanned*n);
            }
            if(!isDraft&&i===layout.mirrorSource){
                // select_lightning_topk emits a candidate ID even for a partial block.
                const candidates=Math.min(Math.ceil(compressed/cfg.candidate_block_size),cfg.candidate_topk_blocks);
                const bytes=n*((cfg.head_dim+cfg.index_head_dim)*2+candidates*4);
                counters.mirrorBytes+=bytes*layout.mirrorDestinations.length;
                move('mirror',i,layout.mirrorDestinations.map(dst=>[r,dst,bytes]));
            }
            // Ideal spread assigns hits cyclically across six ranks. Stress concentrates all on one remote.
            const hits=zeros();
            for(let h=0;h<n*k;h++)hits[(r+1+(skew?0:h))%6]++;
            const peers=ranks.filter(p=>r!==p&&hits[p]);
            // Arcane's resident Balanced path uses FP16 pulls. Block 0's Q2_K
            // down projection retains FP32 output. DSpark uses FP32 exchange.
            const half=chunk&&mode==='balanced'&&!isDraft;
            const pull=hidden*(chunk?(half?2:4):rates.pullBytes);
            const result=half&&i!==0?hidden*2:row;
            // dsv41_ep.hpp counts output rows on ALL ranks, including the owner.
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
        // DSpark runs its full block, then caps the Markov chain at the
        // remaining output budget before applying confidence cutoffs.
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

export function systemFiles(rates=defaultRates){
    checkRates(rates);
    const cases=[],details=[],links=[],usage=[],sensitivity=[],resources=[];
    for(const mode of layout.modes){
        for(const [phase,n,committed] of [['plain',1,1],['dspark',6,4],['prefill',128,128],['prefill-dspark',128,128]]){
            const context=phase.startsWith('prefill')?layout.prompt-n:layout.prompt;
            const result=budget(rates,mode,phase,context,n,committed-1,false,true);
            cases.push(result.summary);
            details.push(...result.operations);
            links.push(...result.links);
            usage.push(...result.usage);
            resources.push(result.resources);
            for(const [test,changes,skew] of [
                ['baseline',{}],['hit-90pct',{hitFraction:.9}],['all-hot',{hitFraction:1}],
                ['slow-random',{randomReadIOPS:50000}],['staged',{route:'staged',links:[]}],
                ['shared-x4',{sharedGBs:7.5}],['peer-19us',{peerUs:19,links:[]}],
                ['half-pull',{pullBytes:2}],['expanded-lookup',{uploadBytes:1024}],['skew',{},true]
            ]){
                sensitivity.push({test,...budget({...rates,...changes},mode,phase,context,n,committed-1,skew).summary});
            }
            if(phase==='dspark')for(const a of [0,1,2,4,5]){
                sensitivity.push({test:'accepted-'+a,...budget(rates,mode,phase,context,n,a).summary});
            }
            if(!phase.startsWith('prefill'))for(const ctx of [4096,32768,65536]){
                sensitivity.push({test:'prefix-'+ctx,...budget(rates,mode,phase,ctx,n,committed-1).summary});
            }
        }
    }
    const profile={schema:'mlbottleneck.ep6-budget.v1',model:meta.repo,revision:meta.revision,
        layout:entry.layout,inputsSha256:Object.fromEntries([entry.layout,entry.model,entry.rateProxy,'ep6.mjs'].map(f=>[f,digest(read(f))])),
        status:'unmeasured',rateSource:rates===defaultRates?'single-board proxy and assumed links':'custom scenario',
        ratesSha256:digest(encode(rates)),
        targetBytes:sum(memory.map(r=>r.targetBytes)),draftBytes:sum(memory.map(r=>r.draftBytes)),
        tpCopyBytes:sum(memory.map(r=>r.draftHeadCopies)),storage,cases};
    return {'profile.json':encode(profile),'rates.json':encode(rates),'ranks.csv':csv(memory),'tensors.csv':csv(rows),
        'operations.csv':csv(details),'links.csv':csv(links),'usage.csv':csv(usage),
        'resources.csv':csv(resources),'sensitivity.csv':csv(sensitivity)};
}

// Replay a single fresh Arcane request. The speculative schedule is an input,
// never inferred from observed wall time. The first output belongs to prefill.
export function sequenceBudget(rates,request,withStages=false,onCall=null){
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
        const result=budget(rates,mode,phase,context,n,committed-1,false,!!onCall,options);
        if(onCall)onCall(result,calls.length);
        const {summary,counters}=result;
        calls.push({...summary,...options,...counters});
    }
    for(let pos=0;pos<inputTokens;pos+=prefillChunk){
        const n=Math.min(prefillChunk,inputTokens-pos), future=inputTokens-pos-n;
        const taps=speculative?Math.min(n,Math.max(0,windowSize-future)):0;
        // Match row_cone_blocks() and cone_blocks() in deepseek41_graph.hpp.
        const layers=rowCone&&future&&!taps?Math.max(layout.mirrorSource+1,
            cfg.num_hidden_layers+1-Math.ceil(future/(windowSize-1))):cfg.num_hidden_layers;
        add(speculative?'prefill-dspark':'prefill',pos,n,n,layers,!future,taps);
    }
    const split=calls.length;
    let remaining=outputTokens-1;
    if(speculative)assert(steps.length<=remaining,'Too many steps');
    for(let i=0;remaining>0;i++){
        // Each linear step is [target rows verified (including anchor), committed tokens].
        // A final standalone token has no draft. A branching tree needs its own trace.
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
    return {schema:'mlbottleneck.ep6-sequence.v1',status:'unmeasured',revision:meta.revision,
        ratesSha256:digest(encode(rates)),calculatorSha256:digest(read('ep6.mjs')),request,
        prefill:totals(calls.slice(0,split)),decode:totals(calls.slice(split)),calls};
}

// A block_profile row covers all target calls since reset, not a decode
// sample. Only compare like schedules, and never add the nested EP timers.
export function stageGaps(rates,request,diag,log){
    const sequence=sequenceBudget(rates,request,true);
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
    return {schema:'mlbottleneck.ep6-stage-gaps.v1',scope:'profiled target, prefill and decode combined',
        mode,inputTokens,outputTokens,intervals:intervals.length,warmupsExcluded:diag.warmups,
        ratesSha256:sequence.ratesSha256,calculatorSha256:sequence.calculatorSha256,
        requestSha256:digest(encode(request)),stderrSha256:digest(log),stages,
        outsideTargetModelMs:Object.fromEntries(['draft','inject','disk'].map(key=>
            [key,round(ms(key,''))]))};
}

async function verifyFiles(dir,full,plain){
    const files=meta.files.filter(f=>!plain||f.role!=='draft');
    for(const f of files){
        const filename=path.join(dir,f.path);
        assert.equal(fs.statSync(filename).size,f.size,f.path+' length differs');
        const bytes=Buffer.alloc(f.headerBytes);
        const fd=fs.openSync(filename,'r');
        try{assert.equal(fs.readSync(fd,bytes,0,bytes.length,0),bytes.length);}
        finally{fs.closeSync(fd);}
        assert.equal(digest(bytes),f.headerSha256,f.path+' header differs');
        if(full){
            const hash=createHash('sha256');
            for await(const chunk of fs.createReadStream(filename))hash.update(chunk);
            assert.equal(hash.digest('hex'),f.sha256,f.path+' payload differs');
        }
        console.log(full?'sha256':'header and size',f.path);
    }
    if(full)console.log('weightsSha256',digest(JSON.stringify(files.map(f=>f.sha256))));
}

if(process.argv[1]&&path.resolve(process.argv[1])===fileURLToPath(import.meta.url)){
    const [cmd,arg,out,...extra]=process.argv.slice(2);
    const options=process.argv.slice(4);
    if(cmd==='verify-files'&&arg&&options.every(x=>['--full','--plain'].includes(x))){
        await verifyFiles(arg,options.includes('--full'),options.includes('--plain'));
    }else if(cmd==='check'&&!arg){
        for(const [file,data] of Object.entries(systemFiles())){
            assert.equal(read(entry.path+'/'+file).equals(Buffer.from(data)),true,'Drift in '+file);
        }
        console.log('EP6 directory, placement and budgets verified');
    }else if(cmd==='project'&&arg&&out&&!extra.length){
        const data=systemFiles(JSON.parse(fs.readFileSync(arg)));
        fs.mkdirSync(out);
        for(const [file,text] of Object.entries(data))fs.writeFileSync(path.join(out,file),text,{flag:'wx'});
        console.table(JSON.parse(data['profile.json']).cases);
    }else if(cmd==='detail'&&arg&&out&&extra.length===1){
        const dest=extra[0], tables=['operations','links','usage','resources','layers'];
        const rates=JSON.parse(fs.readFileSync(arg)),request=JSON.parse(fs.readFileSync(out));
        // Check the whole schedule before opening output files. Stream one call at a time.
        sequenceBudget(rates,request);
        fs.mkdirSync(dest);
        const started=new Set();
        const result=sequenceBudget(rates,request,true,(call,index)=>{
            for(const name of tables){
                const rows=name==='resources'?[call.resources]:call[name];
                if(!rows.length)continue;
                const table=csv(rows.map(row=>({call:index,...row})));
                const file=path.join(dest,name+'.csv');
                if(started.has(name))fs.appendFileSync(file,table.slice(table.indexOf('\n')+1));
                else fs.writeFileSync(file,table,{flag:'wx'});
                started.add(name);
            }
        });
        fs.writeFileSync(path.join(dest,'sequence.json'),encode(result),{flag:'wx'});
    }else if(cmd==='sequence'&&arg&&out&&extra.length===1){
        const result=sequenceBudget(JSON.parse(fs.readFileSync(arg)),JSON.parse(fs.readFileSync(out)));
        fs.writeFileSync(extra[0],encode(result),{flag:'wx'});
        console.table([result.prefill,result.decode]);
    }else if(cmd==='gaps'&&arg&&out&&extra.length===2&&extra[0].endsWith('.json')){
        const [diag,dest]=extra;
        const result=stageGaps(JSON.parse(fs.readFileSync(arg)),JSON.parse(fs.readFileSync(out)),
            JSON.parse(fs.readFileSync(diag)),fs.readFileSync(diag.slice(0,-5)+'.stderr.log','utf8'));
        fs.writeFileSync(dest,encode(result),{flag:'wx'});
        console.table(result.stages);
    }else throw Error('Use check | project RATES.json NEW_DIRECTORY | detail RATES.json REQUEST.json NEW_DIRECTORY | sequence RATES.json REQUEST.json NEW.json | '+
        'gaps RATES.json REQUEST.json DIAG.json NEW.json | verify-files MODEL_ROOT [--full] [--plain]');
}
