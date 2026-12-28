"""Rebuild inference summaries and Arcane EP6 comparisons from local records."""
import argparse
import csv
import hashlib
import json
import re
import shutil
import statistics as st
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
import benchmark as b
from benchmark import require, read, digest, ROOT

MODES = ('balanced', 'lossless')
ACTIONS = {
 'wo_ab': ('Attention output projections','Split wo_a and wo_b timings. Compare the 27 Q8_0 layers with the 13 Q6_K layers at 512 rows, six rows and one row. Test weight unpacking once per tile and removal of the intermediate write where exact rounding allows it.'),
 'mla_attn': ('Attention over the KV cache','Separate the 128-row sliding window from selected compressed rows. Measure repeated key and value loads per head group. Test reuse across heads before changing arithmetic.'),
 'qkv_proj': ('Query, key and value projections','Time q_a, q_b and KV separately for Q8_0 and Q6_K. Check which fused path actually runs. Test reuse of packed input tiles and avoid reloading the same input for Q and KV.'),
 'hc_norm': ('Stream mixing and normalization','Split stream mixing, collapse, RMS normalization and queue waits. Check when existing fusions fall back. Test eliminating intermediate writes. The model omits much of the elementwise work, so verify this gap first.'),
 'ep_moe': ('Routed experts and transfers','Record per-rank hits, launch delay and the last rank to finish. Separate exposed waits from expert math. Test dispatching the critical rank first or removing one synchronization. Keep the router and expert combination order exact.'),
 'shexp': ('Shared expert','Check the fused gate and up path versus the down projection. Test early execution while remote experts are active and verify the change reduces request time.'),
 'router_top6': ('Router and top-six selection','Separate projection, selection and the device-to-host route packet. Test overlap with input packing. Check that selected experts and order are identical.'),
 'handoff_engram': ('Rank handoff and Engram','Measure the owner transfer, embedding lookup, row upload and projection separately. Check exposed NVMe wait after prefetch before changing storage.'),
 'select_topk': ('Sparse key selection','Separate index scoring, selection and source-20 mirror transfers. Measure the candidate count and whether later blocks wait for a mirror.'),
 'commit_src': ('Compressed KV commit','Time compressor projection, normalization and writes separately. Check whether a compressed row is materialized more than once.'),
 'head': ('Output head','Time the final vocabulary projection and selection separately. Verify that only needed rows are projected. Leave the draft vocabulary head in its own timing group.')}


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+'\n').encode())


def records(folder):
    files = sorted(folder.glob('*.json'))
    require(files, 'No packed records')
    result = {}
    for file in files:
        obj = read(file)
        require(file.stem == digest(obj), 'Check record name and content '+file.name)
        result[file.stem] = obj
    return result, b.aggregate(files)


def extract(pattern, text):
    match = re.search(pattern, text)
    require(match, 'Missing counter '+pattern)
    return match[1]


def counters(log):
    # Only retain named numeric measurements, never an engine command or raw log.
    ep = extract(r'ep_profile: (.*)', log)
    cache = extract(r'Engram cache (.*)', log)
    values = {k: float(extract(r'\b'+k+r'=([\d.]+)s', ep)) for k in
              ('router_d2h', 'pre_wait', 'dispatch_enq', 'experts_wait', 'combine')}
    values.update({k: int(extract(r'\b'+k+r'=(\d+)', cache)) for k in
                   ('bytes', 'hits', 'misses', 'evictions')})
    values['calls'] = int(extract(r'calls=(\d+)', ep))
    values['exchangeMiB'] = float(extract(r'ep exchange\s+calls \d+\s+[\d.]+ s\s+([\d.]+) MiB', log))
    values['minFreeGiB'] = float(extract(r'phase=ready .*?min_free=([\d.]+)', log))
    values['preflightGiB'] = [[float(x) for x in row] for row in re.findall(
        r'preflight rank .*?plan ([\d.]+) GiB weights \+ ([\d.]+) GiB runtime \+ reserve = ([\d.]+) GiB', log)]
    require(len(values['preflightGiB']) == 6, 'Missing rank memory plan')
    return values


def checked_blocks(log):
    blocks = [line for line in log.split('\n') if line.startswith('[DeepSeek41] block_profile:')]
    require(len(blocks) == 2, 'Expected two block profiles')
    # Keep capture and replay on one schema, including the excluded warmup.
    subprocess.run(['node', ROOT/'ep6-gaps-v2.mjs', 'validate'], input='\n'.join(blocks).encode(), check=True)
    return blocks


def extract_mode(work, mode, record):
    w = record['workload']
    receipts = work/'receipts'
    session = receipts/f'session_{mode}_spec5_receipt.json'
    receipt = read(session)
    require(hashlib.sha256(session.read_bytes()).hexdigest() == record['evidenceSha256']
            and receipt['sessionId'] == record['sessionId']
            and digest(receipt['normalizedSettings']) == w['settingsSha256'], 'Wrong measurement receipt')
    prompt = read(receipts/'prompt_2048_ids.json')['tokens']
    require(len(prompt) == 2048 and digest([prompt]) == w['promptSha256'], 'Prompt differs')
    reference = read(receipts/f'ref_{mode}_spec0.json')
    measured = read(receipts/f'measure_{mode}_spec5.json')
    trace = read(work/'diag_prof'/f'diag_{mode}_spec5.json')
    require(reference['env'] == measured['env'] and not any('PROF' in k or 'STATS' in k for k in measured['env'])
            and trace['env'].get('B70_DSV41_BLOCK_PROFILE') == '1'
            and {k: v for k, v in trace['env'].items() if 'PROF' not in k and 'STATS' not in k}
            == measured['env'], 'Check profiling flags')
    for run, spec in ((reference, 0), (measured, 5), (trace, 5)):
        require(run['mode'] == mode and run['spec'] == spec and run['warmups'] == len(run['warmupRuns']) == 1
                and run['runs'] and run['stderrFaults'] == run['journalFaultDelta'] == 0
                and all(k in run['info']['ready'].split() for k in ('tp=6', 'kv=f16', 'mode='+mode,
                        'ctx='+str(w['context']), 'slots=1')), 'Wrong run configuration or faults')
        for row in run['runs']:
            require(len(row['outIds']) == 32 and digest([row['outIds']]) == w['expectedSha256'],
                    'Timed output differs')
        for row in run['warmupRuns']+run['runs']:
            require(row['tokens'] == 32 and row['outputSha256'] == w['expectedSha256']
                    and row['fedLine'].startswith('@@FED 2048 ') and 'restored=0 eval=2048 ' in row['fedLine'],
                    'Check parity, cache and lengths')
    require([{k: r[k] for k in record['runs'][0]} for r in measured['runs']] == record['runs'],
            'Timed samples differ')
    log = (work/'diag_prof'/f'diag_{mode}_spec5.stderr.log').read_text(encoding='utf8')
    timed = (receipts/f'measure_{mode}_spec5.stderr.log').read_text(encoding='utf8')
    for text, n in ((log, 2), (timed, 4)):
        require(f'{5*n} verify steps, {25*n} drafted, {25*n} accepted' in text
                and not re.search(r'[1-9]\d* branched,', text), 'Use sequence/gaps for other schedules')
    require(len(trace['runs']) == 1 and len(measured['runs']) == 3 and
            all(x in log for x in ('Loaded DeepSeek-V4.1-Flash-1214 ', '6 cards,', 'prefill_chunk=512 ',
                                   'kv=f16 ', 'p2p_edges=30/30', '24576 block rows')), 'Different topology or schedule')
    blocks = checked_blocks(log)
    # Only the fields consumed by stageGaps survive. Remove even the first token from @@FED.
    def interval(row):
        return dict(firstMs=row['firstMs'], decodeMs=row['decodeMs'], outputSha256=row['outputSha256'],
                    tokens=row['tokens'], fedLine=extract(r'(@@FED 2048 )', row['fedLine'])+'[redacted] '+
                    extract(r'(restored=0 eval=2048 )', row['fedLine']))
    diag = {k: trace[k] for k in ('mode', 'spec', 'warmups', 'stderrFaults', 'journalFaultDelta')}
    diag.update(info=dict(ready=extract(r'(mode='+mode+r')\b', trace['info']['ready'])),
                env=dict(B70_DSV41_BLOCK_PROFILE='1'), warmupRuns=[interval(trace['warmupRuns'][0])],
                runs=[interval(trace['runs'][0])])
    headers = [extract('('+x+')', log) for x in ('Loaded DeepSeek-V4.1-Flash-1214 ', '6 cards,',
               'prefill_chunk=512 ', 'kv=f16 ', 'p2p_edges=30/30',
               r'causal_cone_pf skipped \d+ block passes, \d+ block rows',
               r'spec dspark\(k=5\): \d+ verify steps, \d+ drafted, \d+ accepted')]
    return dict(warmupDecodeMs=measured['warmupRuns'][0]['decodeMs'],
                cumulativeVerifyMs=1000*float(extract(r'draft [\d.]+ s, verify ([\d.]+) s', timed)),
                diagnostic=diag, logFields=headers+blocks,
                counters=counters(log), traceSha256=hashlib.sha256(log.encode()).hexdigest())


def capture(work, dest):
    packed, _ = records(work/'submissions')
    require(len(packed) == 3, 'Use one probe record and one measurement per mode')
    source = dict(schema='mlbottleneck.ep6-full-accept.v1', modes={})
    for key, record in packed.items():
        if 'probes' in record:
            hw = work/'receipts'/'hw_probes_receipt.json'
            require(hashlib.sha256(hw.read_bytes()).hexdigest() == record['evidenceSha256'], 'Wrong probes')
            source['hardware'] = key
        else:
            mode = record['workload']['mode']
            require(mode in MODES, 'Wrong mode')
            source['modes'][mode] = dict(record=key, **extract_mode(work, mode, record))
    name = digest(source)[:16]
    dest.mkdir()
    for key, record in packed.items():
        save(dest/(key+'.json'), record)
    save(dest/'ep6'/name/'source.json', source)
    return name


def model(folder, rates, mode, item, detail):
    request = dict(mode=mode, inputTokens=2048, outputTokens=32, prefillChunk=512,
                   rowCone=True, steps=[[6, 6]]*5+[[1, 1]])
    save(folder/'request.json', request)
    save(folder/'diag.json', item['diagnostic'])
    (folder/'diag.stderr.log').write_bytes(('\n'.join(item['logFields'])+'\n').encode())
    for command in ([ROOT/'ep6-gaps-v2.mjs', 'gaps', rates, 'request.json', 'diag.json', 'gaps.json'],
                    [ROOT/'ep6.mjs', 'detail', rates, 'request.json', detail]):
        subprocess.run(['node', *command], cwd=folder, check=True, stdout=subprocess.DEVNULL)
    return read(detail/'sequence.json'), read(folder/'gaps.json')


def compare(source, packed, dest):
    require(source['schema'] == 'mlbottleneck.ep6-full-accept.v1', 'Unsupported replay')
    hw = packed[source['hardware']]
    rates = dest/'rates.json'
    save(rates, b.scenario(hw))
    modes, rows, identity = {}, [], []
    for mode in MODES:
        item = source['modes'][mode]
        run = packed[item['record']]
        w, samples = run['workload'], run['runs']
        require(run['system'] == hw['system'] and run['systemId'] == hw['systemId']
                and run['system']['placement'] == 'arcane-ep6-1214' and w['mode'] == mode
                and w['draft'] == 'DSpark Q8_0 spec5' and w['slots'] == run['warmups'] == 1
                and w['inputTokens'] == 2048 and w['outputTokens'] == 32 and w['cache'] == 'fresh'
                and len(samples) == 3, 'Wrong machine, workload or repetition count')
        identity.append([w[k] for k in ('engineSha256', 'build', 'runtime', 'context', 'promptSha256', 'expectedSha256')])
        diag = item['diagnostic']
        require(len(diag['runs']) == len(diag['warmupRuns']) == 1 and all(
            r['outputSha256'] == w['expectedSha256'] for r in diag['runs']+diag['warmupRuns']), 'Diagnostic differs')
        with tempfile.TemporaryDirectory() as tmp:
            seq, gaps = model(Path(tmp), rates.resolve(), mode, item, (dest/mode).resolve())
        save(dest/(mode+'.request.json'), seq['request'])
        save(dest/(mode+'.gaps.json'), gaps)
        mean = st.mean(r['decodeMs'] for r in samples)
        wall = st.median(r['firstMs']+r['decodeMs'] for r in samples)
        verify = sum(c['serialUs']/1000 for c in seq['calls'] if c['phase'] == 'dspark')
        verify -= gaps['outsideTargetModelMs']['draft']
        prefill, decode = (seq[k]['serialUs']/1000 for k in ('prefill', 'decode'))
        # The cumulative timer rounds to 1 ms. Charge the entire warmup to verification.
        warm, total = item['warmupDecodeMs'], item['cumulativeVerifyMs']
        require(0 < total <= warm+mean*len(samples)+0.6 and warm > 0, 'Invalid verification totals')
        lower = max(0, (total-.5-warm-.005)/len(samples))
        stages = gaps['stages']
        fraction = (lower-verify)/(mean-decode) if mean > decode else 0
        modes[mode] = dict(title=mode.title(), build=w['build'], record=item['record'], prompt=w['promptSha256'],
                           calculator=seq['calculatorSha256'], counters=item['counters'], minVerifyMs=lower,
                           modelVerifyMs=verify, boundFraction=fraction, wall=wall, modelFirst=prefill,
                           modelDecode=decode, first=st.median(r['firstMs'] for r in samples),
                           decode=st.median(r['decodeMs'] for r in samples), diagStage=sum(
                               s['observedMs'] for s in stages), stages=stages)
        for rank, s in enumerate(stages, 1):
            s['label'], s['action'] = ACTIONS[s['stage']]
            saving = max(0, s['gapMs'])*.25
            rows.append(dict(mode=mode, rank=rank, scope=gaps['scope'], timer=s['stage']+'_s',
                             name=s['label'], observed_ms=s['observedMs'], modeled_ms=s['modeledMs'],
                             gap_ms=s['gapMs'], if_25pct_ms=round(saving, 3),
                             if_25pct_request_pct=round(100*saving/wall, 3), model_prefill_ms=s['modelPrefillMs'],
                             model_verify_ms=s['modelVerifyMs'], model_plain_tail_ms=s['modelSingleMs'],
                             first_experiment=s['action']))
    require(identity[0] == identity[1], 'Different workloads or builds')
    with (dest/'stages.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    template = (ROOT/'ep6-report.html.in').read_text(encoding='utf8')
    payload = json.dumps(modes, allow_nan=False).replace('<', r'\u003c')
    (dest/'index.html').write_bytes(template.replace('__DATA__', payload).encode())
    return [{k: m[k] for k in ('record', 'calculator', 'first', 'decode', 'modelFirst', 'modelDecode')}
            for m in modes.values()]


def forecasts(feed, packed):
    rows = []
    for path in sorted((feed/'forecasts').glob('*.json')):
        row = read(path)
        b.fields(row, 'schema record methodSha256 firstMs decodeMs', 'forecast')
        require(row['schema'] == 'mlbottleneck.forecast.v1' and row['record'] == path.stem and
                'runs' in packed[path.stem], 'Missing forecast measurement')
        b.sha(row['methodSha256'], 'method')
        for field in ('firstMs', 'decodeMs'):
            b.positive(row[field], field)
        rows.append(row)
    return rows


def hardware_sweeps(feed):
    # The standalone SYCL sweep has no exact host memory size. Keep it outside topology groups.
    sweeps = []
    for path in sorted((feed/'hardware').glob('*/b70_hw_calib.json')):
        run, meta = read(path), read(path.parent/'capture.json')
        require(run['schema'] == 'b70-hw-calibration.v1' and meta['exitCode'] == meta['newFaults'] == 0,
                'Invalid hardware sweep')
        b.sha(meta['sourceSha256'], 'archive')
        def median(row, raw, stats):
            values = row[raw]
            require(len(values) == row[stats]['n'] >= 3, 'Incomplete sweep')
            for value in values:
                b.positive(value, raw)
            result = row[stats]['median']
            require(abs(st.median(values)-result) < .011, 'Sweep median differs from samples')
            return result
        memory = {r['op']: median(r, 'raw_gbps', 'gbps_stats') for r in run['vram_bw'] if r['size_mib'] == 512}
        peaks = {r['name']: median(r, 'raw', 'stats') for r in run['compute_peaks']}
        sweeps.append(dict(sourceSha256=meta['sourceSha256'], device=run['device'], board=meta['board'],
                           readGBs=memory['ro_default'], copyGBs=memory['copy_default'],
                           vectorTF=peaks['fp32_vec_fma'], matrixTF=peaks['fp16_xmx_dpas']))
    return sweeps


def review(feed, dest, check=False):
    packed, summary = records(feed)
    dest.mkdir()
    summary['records'] = sorted(packed)
    summary['forecasts'] = forecasts(feed, packed)
    summary['hardwareSweeps'] = hardware_sweeps(feed)
    summary['replays'] = {}
    for path in sorted((feed/'ep6').glob('*/source.json')):
        source = read(path)
        name = digest(source)[:16]
        require(name == path.parent.name, 'Replay digest mismatch')
        out = dest/'ep6'/name
        summary['replays'][name] = compare(source, packed, out)
        if check:
            for file in out.rglob('*'):
                if file.is_file():
                    require(file.read_bytes() == (path.parent/file.relative_to(out)).read_bytes(),
                            'Stale report '+str(file))
    save(dest/'summary.json', summary)
    print(len(packed), 'records,', len(summary['groups']), 'workload groups,',
          len(summary['probes']), 'probe groups,', len(summary['replays']), 'EP6 comparisons')
    return summary


def publishable(work, dest):
    with tempfile.TemporaryDirectory() as tmp:
        feed, output = Path(tmp)/'feed', Path(tmp)/'review'
        name = capture(work, feed)
        review(feed, output)
        shutil.copytree(output/'ep6', feed/'ep6', dirs_exist_ok=True)
        shutil.copytree(feed, dest)
        print(dest/'ep6'/name/'index.html')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('capture', 'review', 'check'))
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path, nargs='?')
    args = parser.parse_args()
    if args.action == 'check':
        require(args.output is None, 'check only takes the feed directory')
        with tempfile.TemporaryDirectory() as tmp:
            review(args.source, Path(tmp)/'review', True)
        return
    require(args.output and not args.output.exists(), 'Give a new output directory')
    if args.action == 'review':
        review(args.source, args.output)
    else:
        publishable(args.source, args.output)


if __name__ == '__main__':
    try:
        main()
    except (KeyError, TypeError, ValueError, OSError, OverflowError, RecursionError, subprocess.CalledProcessError) as exc:
        sys.exit('Profile error: '+str(exc))
