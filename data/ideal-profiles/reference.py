"""Inspect one logical event, look up an exact dense GEMM, or align one traced range. Python 3.9+."""
import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INDEX = json.loads((ROOT / 'index.json').read_bytes())
CASES = {p['case']: p for p in INDEX['profiles']}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def emit(row):
    print(json.dumps(row, indent=2, allow_nan=False))


def load(path):
    return json.loads(path.read_bytes())


def verify():
    files = (ROOT / 'SHA256SUMS').read_text(encoding='utf-8').splitlines()
    for line in files:
        digest, name = line.split('  ', 1)
        p = (ROOT/name).resolve()
        check(ROOT in p.parents and hashlib.sha256(p.read_bytes()).hexdigest() == digest, 'Mismatch: '+name)
    emit(dict(checked_files=len(files), status='ok'))


def events(case, step=None):
    p = CASES[case]
    folder = (ROOT/p['path']).resolve()
    check(ROOT in folder.parents, 'Invalid catalog path')
    profile = load(folder/'profile.json')
    check(profile['id'] == p['profileId'], 'Wrong profile ID')
    sequence = profile['sequence']
    check(step is None or type(step) is int and 0 <= step < len(sequence), 'Invalid step')
    selected = range(len(sequence)) if step is None else [step]
    steps = {i: [] for i in selected}
    with (folder/'operations.csv').open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            for part in row.pop('steps').split('|'):
                lo, _, hi = part.partition('-')
                for i in range(int(lo), int(hi or lo)+1):
                    if i in steps:
                        steps[i].append(row)
    for i, rows in steps.items():
        st = sequence[i]
        elapsed = 0
        for ordinal, raw in enumerate(sorted(rows, key=lambda x: int(x['event']))):
            check(ordinal == int(raw['event']), 'Invalid event order')
            row = dict(step=i, **{k: st[k] for k in ['phase','pos','width','committed']})
            for k, v in raw.items():
                if not v:
                    row[k] = None
                elif k.endswith('_us') or k in ('matrix_flops','vector_ops'):
                    row[k] = float(v)
                elif k.endswith('_B') or k in ('event','rows','out_width','expert_executions','expert_distinct','visible_pairs'):
                    row[k] = int(v)
                else:
                    row[k] = v
            stack, layer, group = row['operation'].split('/')
            inv = profile['inventory' if stack == 'target' else 'draftInventory']
            kind = 'root' if layer == 'root' else inv['layers'][int(layer)]['kind']
            row.update(stack=stack, layer=layer, group=group, layer_kind=kind, start_us=st['startUs']+elapsed)
            elapsed += row['modeled_us']
            row['end_us'] = st['startUs']+elapsed
            yield st, row
        check(abs(elapsed-st['durationUs']) < 1e-4, 'Incomplete step')


def stage(case, step, ops):
    check(type(step) is int, 'Invalid step')
    check(isinstance(ops,list) and ops and all(isinstance(x,str) for x in ops) and len(set(ops))==len(ops), 'Expected unique operation IDs')
    selected = []
    for st, row in events(case, step):
        if row['operation'] in ops:
            selected.append(row)
    check(len(selected)==len(ops) and {x['operation'] for x in selected}==set(ops), 'Unknown operation ID at this step. Check operations.csv')
    check(selected[-1]['event']-selected[0]['event']+1==len(selected),'Select contiguous operations for a fused range. Split disjoint ranges.')
    return dict(case=case, report_id=CASES[case]['profileId'], step=step, step_settings=st, events=selected)


def expand(case, dest):
    with dest.open('x', encoding='utf-8', newline='') as f:
        writer = None
        for _, row in events(case):
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)


def gemm(dtype,m,k,n):
    check(m>0 and n>0 and k>0,'Positive dimensions required')
    found = []
    shapes = set()
    torch = load(ROOT/'hardware/intel-b70-230w/raw/torch_gemm.json')
    cpp = load(ROOT/'hardware/intel-b70-230w/raw/cpp_calib.json')
    for kind, records in [('torch_xpu_matmul',torch['results']),('cpp_gemv',cpp['compute']['gemv_cold_dram'])]:
        for row in records:
            if (row['dtype'],row['K'],row['N'])!=(dtype,k,n):
                continue
            shapes.add(row['M'])
            if row['M']!=m:
                continue
            if kind=='torch_xpu_matmul':
                ev=row['ev_ms']['median']*1000
                wall=row['wall_ms']['median']*1000
                probe=row['family']
                flush=row['cold_l2_flush']
            else:
                ev=row['gpu_ns']['median']/1000
                wall=row['wall_us']['median']
                probe=row['dtype']
                flush=True
            found.append(dict(implementation=kind, family=probe, flush_requested=flush,
                              event_median_us=round(ev,6), wall_median_us=round(wall,6),
                              tflops_at_median=2*m*k*n/(ev*1e6)))
    emit(dict(board='intel-b70-230w',dtype=dtype,M=m,K=k,N=n, exact_shape_probes=found, available_M_for_K_N=sorted(shapes),
              scope='Measured dense matrices only. Verify layout, packing, provider and cache state before comparison.'))


def template(row):
    st=row['step_settings']
    return dict(case=row['case'],report_id=row['report_id'],step=row['step'],
                operations=[x['operation'] for x in row['events']],run_id='',build='',device='',trace_source='',
                same_workload_verified=False,complete_mapping_verified=False,
                evidence='',output_parity='unknown',observed_phase=None,observed_pos=None,
                observed_width=None,observed_committed=None,
                observed_distinct={x['operation']:None for x in row['events'] if x['expert_distinct'] is not None},
                launches=[dict(event_id='',kernel='',start_us=None,end_us=None)])


def number(x):
    return type(x) in (float,int) and math.isfinite(x)


def comparison(data):
    ref=stage(data['case'],data['step'],data['operations'])
    check(ref['report_id']==data['report_id'],'Wrong model report ID')
    for k in ['run_id','build','device','trace_source']:
        check(isinstance(data[k],str) and data[k].strip(),'Missing '+k)
    parity=data['output_parity']
    check(parity in ['unknown','pass','fail'],'output_parity must be unknown, pass or fail')
    seen=set()
    intervals=[]
    for item in data['launches']:
        for key in ['event_id','kernel']:
            check(isinstance(item[key],str) and item[key].strip(),'Missing '+key)
        check(item['event_id'] not in seen,'Duplicate trace event')
        seen.add(item['event_id'])
        a,b=item['start_us'],item['end_us']
        check(number(a) and number(b) and b>a,'Expected increasing finite microsecond timestamps')
        intervals.append((a,b))
    check(intervals,'No mapped launches')
    intervals.sort()
    start,stop=intervals[0]
    active=0
    for a,b in intervals:
        active+=max(0,b-max(a,stop))
        stop=max(stop,b)
    active+=intervals[0][1]-start
    span=stop-start
    events=ref['events']
    st=ref['step_settings']
    missing=[]
    for key in ['phase','pos','width','committed']:
        observed=data['observed_'+key]
        if type(observed) is not type(st[key]) or observed!=st[key]:
            missing.append('observed_'+key)
    actual=data['observed_distinct']
    need={x['operation']:x['expert_distinct'] for x in events if x['expert_distinct'] is not None}
    if actual!=need or any(type(v) is not int for v in actual.values()):
        missing.append('observed_distinct')
    for k in ['same_workload_verified','complete_mapping_verified']:
        if data[k] is not True:
            missing.append(k)
    if not isinstance(data['evidence'],str) or not data['evidence'].strip():
        missing.append('evidence')
    if parity!='pass':
        missing.append('output_parity')
    planned=sum(x['modeled_us'] for x in events)
    fixed=sum(x['fixed_us'] for x in events)
    logical=sum(x['read_B']+x['write_B'] for x in events)
    out=dict(status='rejected' if parity=='fail' else 'unmatched' if missing else 'mapped_by_operator',
             issues=missing,run_id=data['run_id'],case=data['case'],report_id=ref['report_id'],step=data['step'],
             operations=data['operations'],launches=len(seen),trace_union_us=active,trace_span_us=span,
             gap_inside_span_us=max(0,span-active),model_stage_us=planned,model_fixed_us=fixed,
             model_logical_bytes=logical,model_transfer_bytes=sum(x['transfer_B'] for x in events),
             model_matrix_flops=sum(x['matrix_flops'] for x in events),trace_span_minus_model_us=None,
             span_over_model=None,logical_GB_s_over_union=None,scope='Diagnostic only. Gaps can include unrelated work. No request speedup or physical DRAM rate is inferred.')
    if not missing:
        out['trace_span_minus_model_us']=span-planned
        out['span_over_model']=span/planned if planned else None
        out['logical_GB_s_over_union']=logical/(active*1000)
    return out


def rank(paths):
    identity = None
    events, operations, rows = set(), set(), []
    for path in paths:
        data = load(path)
        row = comparison(data)
        check(row['status'] == 'mapped_by_operator', 'Unmatched range in '+str(path))
        current = tuple(data[k] for k in ('report_id', 'run_id', 'device', 'build', 'trace_source'))
        identity = identity or current
        check(identity == current, 'Choose one run and clock for the ranking')
        for item in data['launches']:
            check(item['event_id'] not in events, 'Repeated trace event across ranges')
            events.add(item['event_id'])
        for op in row['operations']:
            key = (row['step'], op)
            check(key not in operations, 'Repeated stage across ranges')
            operations.add(key)
        row['active_minus_model_us'] = row['trace_union_us'] - row['model_stage_us']
        rows.append(row)
    rows.sort(key=lambda r: r['trace_span_minus_model_us'], reverse=True)
    emit(dict(ranges=rows, scope='Ranked by excess elapsed time. Spans may overlap. Do not sum the gaps.'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    cmd=parser.add_subparsers(dest='cmd',required=True)
    cmd.add_parser('verify')
    p=cmd.add_parser('expand')
    p.add_argument('case',choices=CASES)
    p.add_argument('file',type=Path)
    for op in ['stage','template']:
        p=cmd.add_parser(op)
        p.add_argument('case',choices=CASES)
        p.add_argument('step',type=int)
        p.add_argument('operations',nargs='+')
    p=cmd.add_parser('gemm')
    p.add_argument('dtype',choices=['fp16','bf16','fp32'])
    for key in 'MKN':
        p.add_argument(key,type=int)
    cmd.add_parser('compare').add_argument('file',type=Path)
    cmd.add_parser('rank').add_argument('files',nargs='+',type=Path)
    a=parser.parse_args()
    if a.cmd=='expand':
        return expand(a.case,a.file)
    if a.cmd=='verify':
        return verify()
    if a.cmd=='gemm':
        return gemm(a.dtype,a.M,a.K,a.N)
    if a.cmd=='compare':
        result=comparison(load(a.file))
        emit(result)
        return 2 if result['issues'] else 0
    if a.cmd=='rank':
        return rank(a.files)
    row=stage(a.case,a.step,a.operations)
    emit(row if a.cmd=='stage' else template(row))


if __name__=='__main__':
    try:
        sys.exit(main())
    except (ValueError,KeyError,TypeError,IndexError,OSError,OverflowError) as exc:
        sys.exit('Invalid input: '+str(exc))
