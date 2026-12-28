"""Rank decoder projection shapes from the ML Bottleneck metadata cache. No hardware access."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
ROLES = {
    'q_proj': 'query', 'k_proj': 'key', 'v_proj': 'value', 'o_proj': 'attention_out',
    'qkv_proj': 'qkv', 'gate_proj': 'gate', 'up_proj': 'up', 'down_proj': 'down',
    'gate_up_proj': 'gate_up', 'attn_q': 'query', 'attn_k': 'key', 'attn_v': 'value',
    'attn_output': 'attention_out', 'attn_qkv': 'qkv', 'ffn_gate': 'gate',
    'ffn_up': 'up', 'ffn_down': 'down', 'ffn_gate_up': 'gate_up',
    'attn_gate': 'attention_gate', 'attn_qkv_gate': 'qkv_gate',
    'ffn_gate_inp': 'router', 'ssm_out': 'ssm_out', 'ssm_beta_alpha': 'ssm_beta_alpha',
}


def identify(name, shape):
    # Some Muse GGUF writers always emit four axes, including singleton ones.
    while len(shape)>2 and shape[0]==1:
        shape=shape[1:]
    if len(shape) not in (2, 3) or not all(shape):
        return
    name = name.removesuffix('.weight')
    if not re.search(r'(?:^|\.)(?:layers|blk)\.\d+\.', name):
        return
    if re.search(r'vision|visual|audio|projector|draft|nextn|mtp|encoder|image', name):
        return
    leaf = name.split('.')[-1]
    role = ROLES.get(leaf.removesuffix('_exps').removesuffix('_shexp'))
    if not role:
        return
    expert = '.experts.' in name or leaf.endswith('_exps')
    if len(shape) == 3 and not expert:
        return
    return ('expert' if expert else 'dense/shared', role, *shape[-2:])


def summarize(cache, catalog):
    def read(file):
        return json.loads(file.read_bytes())

    groups = defaultdict(set)
    counts = Counter()
    formats = defaultdict(list)
    included = set()
    sources = set()
    index = read(catalog)
    expected = {(r.get('canonical', r['repo']).lower(), r['revision']): r for r in index['rows'] if r['source']=='headers'}

    def ingest(repo, revision, source, variant, tensors):
        key = (source, repo.lower(), revision, variant)
        if key in sources:
            return
        sources.add(key)
        for name, dtype, shape in tensors:
            shape_key = identify(name, shape)
            if not shape_key:
                continue
            group = (source, dtype, *shape_key)
            groups[group].add(repo.lower())
            counts[group] += 1
            if source=='gguf':
                formats[(repo,variant,dtype,*shape_key)].append(int(name.split('.')[1]))
            included.add(key)

    for path in sorted((cache/'headers').glob('*.json')):
        h = read(path)
        row = expected.get((h['repo'].lower(), h['revision']))
        if row is None:
            continue
        tensors = h['tensors']
        if len(tensors)!=row['tensorCount'] or sum(t[2] for t in tensors.values())!=row['payloadBytes']:
            raise ValueError('Incomplete tensor set for '+h['repo'])
        ingest(h['repo'], h['revision'], 'safetensors', '', ((n,t[0],t[1]) for n,t in tensors.items()))

    jobs = {(j['repo'],j['revision'],j['label']): j for j in read(cache/'gguf.json')}
    for p in index['profiles']:
        job = jobs[p['repo'],p['revision'],p['label']]
        m = read(cache/(job['files'][0]['header']+'.parsed'))
        if m['hash'] != p['hash'] or m['model'] != p['target'] or len(m['tensors'])!=p['tensorCount']:
            raise ValueError('Wrong GGUF directory')
        arch = m['config']['general.architecture']
        layers = m['config'][arch+'.block_count']-m['config'].get(arch+'.nextn_predict_layers',0)
        ingest(p['target'], p['revision'], 'gguf', p['label'],
               ((t['name'], t['dtype'], t['shape']) for t in m['tensors']
                if (match:=re.match(r'blk\.(\d+)\.', t['name'])) and int(match[1])<layers))
    if len(sources)!=len(expected)+len(index['profiles']):
        raise ValueError('Missing inventories for this catalog revision')
    if any(k not in included for k in sources if k[0]=='gguf'):
        raise ValueError('Unrecognized GGUF projection layout')
    rows = sorted(groups,key=lambda k:(k[0],-len(groups[k]),-counts[k],k[1:]))
    with (ROOT/'projections.csv').open('w', encoding='utf8', newline='') as stream:
        writer=csv.writer(stream,lineterminator='\n')
        writer.writerow(['format','type','path','role','outer','inner','distinct_models','tensor_entries'])
        for k in rows:
            writer.writerow([*k,len(groups[k]),counts[k]])
    with (ROOT/'gguf.csv').open('w', encoding='utf8', newline='') as stream:
        writer=csv.writer(stream,lineterminator='\n')
        writer.writerow(['model','format','tensor_type','path','role','outer','inner','tensor_entries','blocks'])
        for k in sorted(formats):
            ids = sorted(set(formats[k]))
            writer.writerow([*k,len(formats[k]),' '.join(map(str,ids))])
    # Match the committed LF digest on Windows checkouts with CRLF conversion.
    digest = hashlib.sha256(catalog.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    summary = dict(catalog_sha256=digest,
                   inventories=dict(Counter(k[0] for k in sources)), matched=dict(Counter(k[0] for k in included)),
                   entries=sum(counts.values()), groups=len(groups))
    (ROOT/'summary.json').write_bytes((json.dumps(summary,indent=2,sort_keys=True)+'\n').encode())
    print(summary)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache',type=Path)
    parser.add_argument('catalog',type=Path)
    args=parser.parse_args()
    summarize(args.cache, args.catalog)
