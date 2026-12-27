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

// Each group runs on one owner or on all ranks in parallel. Dependences between
// groups are serialized. Link fan-out shares a source and a fabric budget.
function budget(rates,mode,phase,context,m,accepted,skew=false,detail=false){
    const draft=phase==='dspark', prefill=phase.startsWith('prefill'), tp=draft&&rates.route==='direct'&&
        !rates.links.some(l=>l.route==='staged');
    const operations=[],links=[],rankBytes=zeros(),rankFlops=zeros(),rankIn=zeros(),rankOut=zeros();
    const vectorUs=zeros(),matrixUs=zeros();
    let gpuUs=0,fabricUs=0,hostUs=0,peerBytes=0,fabricBytes=0;
    const id=[mode,phase,context,m,skew?'skew':'spread'].join('-');
    function work(group,layer,job,matrix=false){
        const times=zeros();
        for(const r of ranks){
            const spec=job(r);
            if(!spec)continue;
            const useMatrix=matrix&&mode==='balanced'&&prefill;
            const [bytes,flops]=spec, rate=(useMatrix?rates.matrixTF:rates.vectorTF)[r];
            (useMatrix?matrixUs:vectorUs)[r]+=flops/(1e6*rate);
            rankBytes[r]+=bytes;
            rankFlops[r]+=flops;
            times[r]=Math.max(bytes/(1000*rates.memoryGBs[r]),flops/(1e6*rate));
            if(detail)operations.push({id,group,layer,rank:r,bytes:round(bytes),flops:round(flops),
                localUs:round(times[r]),compute:useMatrix?'matrix':'vector',rateTF:rate});
        }
        gpuUs+=Math.max(...times);
    }
    function local(group,layer,rank,bytes,flops,matrix=false){
        work(group,layer,r=>rank===r?[bytes,flops]:null,matrix);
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
        if(edges[0]?.[0]==='host')hostUs+=duration;
        else fabricUs+=duration;
    }
    function embed(role,n,dst){
        local(role+'-embedding',-1,layout.embedding,embedding.bytes*n/cfg.vocab_size,0);
        move(role+'-embedding',-1,[[layout.embedding,dst,n*row]]);
    }
    function transformer(role,n){
        const isDraft=role==='draft', k=isDraft?cfg.dspark_num_experts_per_tok:cfg.num_experts_per_tok;
        const counts=isDraft?layout.draftExperts:layout.targetExperts;
        let prev=isDraft?layout.head:0;
        for(const [i,tensors] of blocks[role].entries()){
            const r=isDraft?layout.head:owner(i);
            if(prev!==r)move('streams',i,[[prev,r,n*(row+4)*cfg.hc_mult]]);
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
                const [bytes,flops]=parts.get(group)??[0,0];
                parts.set(group,[bytes+t.bytes,flops+(t.shape.includes('x')?2*t.elements*n:0)]);
            }
            for(const [group,[bytes,flops]] of parts)local(role+'-'+group,i,r,bytes,flops,true);
            const ratio=isDraft?0:cfg.compress_ratios[i];
            const compressed=ratio?Math.floor((context+n)/ratio):0;
            const window=isDraft?Math.min(windowSize,context)+n:Math.min(windowSize,context+n);
            const keys=window+Math.min(compressed,cfg.index_topk);
            local(role+'-KV',i,r,keys*cfg.head_dim*2*n,4*cfg.num_attention_heads*cfg.head_dim*keys*n);
            if(!isDraft&&cfg.index_source_layer_ids.includes(i)){
                const scanned=Math.min(compressed,cfg.candidate_topk_blocks*cfg.candidate_block_size);
                local('index-search',i,r,scanned*cfg.index_head_dim*2*n,
                    2*cfg.index_n_heads*cfg.index_head_dim*scanned*n);
            }
            if(!isDraft&&i===layout.mirrorSource){
                const candidateBytes=compressed>cfg.candidate_topk_blocks*cfg.candidate_block_size?
                    cfg.candidate_topk_blocks*4:0;
                move('mirror',i,layout.mirrorDestinations.map(dst=>
                    [r,dst,n*((cfg.head_dim+cfg.index_head_dim)*2+candidateBytes)]));
            }
            // Ideal spread assigns hits cyclically across six ranks. Stress concentrates all on one remote.
            const hits=zeros();
            for(let h=0;h<n*k;h++)hits[(r+1+(skew?0:h))%6]++;
            const peers=ranks.filter(p=>r!==p&&hits[p]);
            move(role+'-pull',i,peers.map(p=>[r,p,Math.min(hits[p],n)*hidden*rates.pullBytes]));
            work(role+'-experts',i,p=>hits[p]?
                [expertBytes*Math.min(hits[p],counts[p]),2*expertCells*hits[p]]:null,true);
            move(role+'-return',i,peers.map(p=>[p,r,hits[p]*row]));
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
        const n=layout.spec;
        embed('draft',n,layout.head);
        transformer('draft',n);
        if(tp)move('head-input',-1,ranks.map(r=>[layout.head,r,row*n]));
        work('draft-head',-1,r=>{
            const fraction=tp?layout.draftHeadRows[r]/cfg.vocab_size:Number(r===layout.head);
            return fraction?[(head.bytes+w2.bytes)*fraction,2*(head.elements+w2.elements)*n*fraction]:null;
        });
        local('markov',-1,layout.head,w1.bytes*n/cfg.vocab_size,0);
        if(tp)for(let j=0;j<n;j++){
            move('markov-column',j,ranks.map(r=>[layout.head,r,cfg.dspark_markov_rank*2]));
            move('argmax',j,ranks.map(r=>[r,layout.head,8]));
        }
    }
    embed('target',m,0);
    for(const i of cfg.engram_layer_ids){
        move('lookup',i,[['host',owner(i),rates.uploadBytes*engramRows*m/cfg.engram_layer_ids.length]]);
    }
    transformer('target',m);
    local('target-head',-1,layout.head,head.bytes,2*head.elements*(prefill?1:m),true);
    const committed=prefill?m:accepted+1;
    if(draft||phase==='prefill-dspark')inject(committed);
    const misses=m*engramRows*(1-rates.hitFraction);
    const diskBytes=misses*storage.coldBytesPerTargetToken/engramRows;
    const ioUs=misses?Math.max(rates.readUs,misses*1e6/rates.randomReadIOPS,diskBytes/(rates.storageGBs*1000)):0;
    const serial=gpuUs+fabricUs+hostUs+ioUs;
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
    return {summary,operations,links,usage,resources:{id,...Object.fromEntries(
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
    }else throw Error('Use check | project RATES.json NEW_DIRECTORY | verify-files MODEL_ROOT [--full] [--plain]');
}
