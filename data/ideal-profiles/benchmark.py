"""Portable inference measurement records. Python 3.9+, standard library, offline."""
import argparse
import hashlib
import json
import math
import os
import platform
import re
import secrets
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VERSION = 'mlbottleneck.measurement.v1'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    result = {}
    for k, v in pairs:
        require(k not in result, 'Duplicate field '+k)
        result[k] = v
    return result


def read(path):
    data = Path(path).read_bytes()
    require(len(data) <= 1000000, 'Record exceeds 1 MB')
    return json.loads(data, object_pairs_hook=unique)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                    separators=(',', ':')).encode()).hexdigest()


def write(path, data):
    text = json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+'\n'
    require(len(text) <= 1000000, 'Record exceeds 1 MB')
    with Path(path).open('x', encoding='utf-8', newline='\n') as f:
        f.write(text)
    print(path)


def fields(obj, keys, where):
    require(type(obj) is dict and set(obj) == set(keys.split()), 'Check fields in '+where)


def label(x, field):
    require(type(x) is str and re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9 ._+():,@-]{0,127}', x)
            and x == x.strip() and x.lower() not in ('unknown', 'todo', 'replace', 'unset'), 'Check '+field)


def sha(x, field):
    require(type(x) is str and re.fullmatch('[0-9a-f]{64}', x) and len(set(x)) > 1, 'Check '+field)


def positive(x, field, integer=False):
    require(type(x) in ((int,) if integer else (float, int)) and 0 < x < 2**53 and math.isfinite(x),
            'Expected positive '+field)


def blank_device():
    return dict(kind=None, vendor=None, model=None, board=None, memoryBytes=None,
                memoryKind=None, powerLimitW=None, clockLimitMHz=None, driver=None,
                numa=None, attachment=None, role=None)


def local_info():
    # Inventory is a set of hints. Do not collect serials, hostnames, paths or process data.
    cpu = platform.processor() or platform.machine()
    ram = None
    hints = []
    if sys.platform == 'linux':
        info = Path('/proc/cpuinfo').read_text(errors='replace')
        name = re.search(r'^model name\s*:\s*(.+)$', info, re.M)
        if name:
            cpu = name[1].replace('(R)', '').replace('(TM)', '').strip()
        ram = int(Path('/proc/meminfo').read_text().splitlines()[0].split()[1])*1024
        for device in sorted(Path('/sys/bus/pci/devices').glob('*')):
            def prop(k):
                try:
                    return (device/k).read_text().strip()
                except OSError:
                    return None
            if (prop('class') or '')[2:4] not in ['03', '12', '01']:
                continue
            hints.append(dict(pci=device.name, vendor=prop('vendor'), device=prop('device'),
                              subsystem=prop('subsystem_device'), numa=prop('numa_node'),
                              width=prop('current_link_width'), speed=prop('current_link_speed'),
                              bridges=[p.name for p in device.resolve().parents
                                       if re.fullmatch(r'[\da-f]{4}:[\da-f]{2}:[\da-f]{2}\.\d', p.name)]))
    elif os.name == 'nt':
        import ctypes
        values = (ctypes.c_ulonglong * 8)()
        values[0] = ctypes.sizeof(values)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(values)):
            ram = values[1]
    return dict(os=platform.system()+' '+platform.release(), arch=platform.machine(),
                cpu=cpu, hostBytes=ram, memory=None, storage='none'), hints


def ep6():
    entry = next(p for p in read(ROOT/'index.json')['systems'] if p['case'] == 'dsf41-1214')
    return entry, read(ROOT/entry['model']), read(ROOT/entry['layout'])


def init(args):
    host, hints = local_info()
    print(json.dumps(dict(localPciHints=hints), indent=2))
    count = 6 if args.ep6 else args.devices
    require(1 <= count <= 64, 'Use 1 to 64 ranks')
    devices = [blank_device() for _ in range(count)]
    topology = dict(host=host, devices=devices, placement=None,
                    paths=[dict(src=i, dst=j, route=None, fabric=None, sharedGroup=None)
                           for i in range(count) for j in range(count) if i != j])
    job = dict(model=None, revision=None, weightsSha256=None, quantization=None, draft='none',
               mode=None, kv=None, engine=None, build=None, engineSha256=None, runtime=None,
               settingsSha256=None, promptSha256=None, expectedSha256=None, inputTokens=None,
               outputTokens=None, slots=1, context=None, cache=None, sampling='greedy')
    if args.ep6:
        _, meta, layout = ep6()
        draft = not args.plain
        files = [f['sha256'] for f in meta['files'] if draft or f['role'] != 'draft']
        print('Expected file-set digest after verifying local files', digest(files))
        for i, dev in enumerate(devices):
            dev.update(kind='gpu', vendor='Intel', model='Arc Pro B70',
                       role='EP6 layers %d-%d' % (layout['owners'][i], layout['owners'][i+1]-1))
        topology.update(placement='arcane-ep6-1214')
        host.update(storage=None)
        job.update(model=entry_name(meta), revision=meta['revision'], quantization='UD-IQ2_XXS + MXFP8',
                   draft='DSpark Q8_0 spec5' if draft else 'none', mode=args.ep6, kv=layout['kv'],
                   engine='Arcane', inputTokens=layout['prompt'], outputTokens=layout['generated'],
                   context=layout['context'], cache='fresh')
    else:
        require(not args.plain, '--plain requires --ep6')
    record = dict(schema=VERSION, systemId=secrets.token_hex(16), sessionId=secrets.token_hex(16),
                  system=topology, workload=job, evidenceSha256=None, warmups=1,
                  status=None, profiled=None, faults=None, runs=[])
    write(args.output, record)


def entry_name(meta):
    return meta['repo'].split('/')[-1]


def topology(system):
    fields(system, 'host devices placement paths', 'system')
    host = system['host']
    fields(host, 'os arch cpu hostBytes memory storage', 'host')
    for key in host:
        if key == 'hostBytes':
            positive(host[key], key, True)
        else:
            label(host[key], key)
    label(system['placement'], 'placement')
    devices = system['devices']
    require(type(devices) is list and 1 <= len(devices) <= 64, 'Check ordered devices')
    for i, dev in enumerate(devices):
        fields(dev, ' '.join(blank_device()), 'device')
        for key, value in dev.items():
            field = 'rank %d %s' % (i, key)
            if key in ('clockLimitMHz', 'powerLimitW'):
                if value is not None:
                    positive(value, field)
            elif key == 'numa':
                require(value is None or type(value) is int and value >= 0, field)
            elif key == 'memoryBytes':
                positive(value, field, True)
            else:
                label(value, field)
    pairs = {(i, j) for i in range(len(devices)) for j in range(len(devices)) if i != j}
    require(type(system['paths']) is list, 'Check paths')
    for link in system['paths']:
        fields(link, 'src dst route fabric sharedGroup', 'path')
        pair = link['src'], link['dst']
        require(all(type(i) is int for i in pair) and pair in pairs, 'Invalid or duplicate directed path')
        pairs.remove(pair)
        require(link['route'] in ['direct', 'staged', 'unified', 'network', 'unused'], 'Check route')
        for k in ['fabric', 'sharedGroup']:
            label(link[k], k)
    require(not pairs, 'Describe every direction including unused paths')
    return {**system, 'paths': sorted(system['paths'], key=lambda x: (x['src'], x['dst']))}



PROBES = 'mlbottleneck.hardware-probes.v1'
DEVICE_METRICS = ('readGBs', 'vectorTF', 'matrixTF')
PATH_METRICS = ('transferGBs', 'latencyUs')
HOST_METRICS = ('hostGBs', 'hostUs', 'sharedGBs', 'randomReadIOPS', 'storageGBs', 'readUs')


def probe_form(record):
    system = record['system']
    def sample(metric, src=None, dst=None):
        return dict(metric=metric, src=src, dst=dst, method=None, samples=[])
    rows = [sample(metric, r) for r in range(len(system['devices'])) for metric in DEVICE_METRICS]
    rows.extend(sample(metric, link['src'], link['dst']) for link in system['paths']
                if link['route'] != 'unused' for metric in PATH_METRICS)
    rows.extend(sample(metric) for metric in HOST_METRICS)
    return dict(schema=PROBES, systemId=record['systemId'], sessionId=secrets.token_hex(16),
                system=system, status=None, profiled=None, faults=None, warmups=1,
                evidenceSha256=None, probes=rows)


def probe_values(record, system):
    probes = record['probes']
    require(type(probes) is list and 0 < len(probes) <= 10000, 'Missing or excessive probe rows')
    allowed = {(p['metric'], p['src'], p['dst']) for p in probe_form(record)['probes']}
    values = {}
    for p in probes:
        fields(p, 'metric src dst method samples', 'probe')
        key = p['metric'], p['src'], p['dst']
        label(p['metric'], 'metric')
        require(all(r is None or type(r) is int for r in key[1:]) and key in allowed,
                'Invalid or duplicate probe')
        allowed.remove(key)
        label(p['method'], 'probe protocol and version')
        require(type(p['samples']) is list and 3 <= len(p['samples']) <= 1000, 'Need 3 to 1000 probe samples')
        for x in p['samples']:
            positive(x, key[0])
        # Protocol is part of the cohort so different shapes, precisions and queues stay separate.
        name = '/'.join(str(x) for x in key if x is not None)
        values[name] = dict(method=p['method'], median=statistics.median(p['samples']))
    return dict(systemKey=digest(system), probes=values)


def scenario(record):
    result = validate(record)
    require('probes' in result and len(record['system']['devices']) == 6, 'Expected a six-rank probe record')
    entry, _, _ = ep6()
    rates = read(ROOT/entry['path']/'rates.json')

    def value(name, *ranks):
        key = '/'.join([name]+list(map(str, ranks)))
        require(key in result['probes'], 'Missing '+key)
        return result['probes'][key]['median']

    for metric in DEVICE_METRICS:
        rates['memoryGBs' if metric == 'readGBs' else metric] = [value(metric, i) for i in range(6)]
    for metric in HOST_METRICS:
        rates[metric] = value(metric)
    for path in record['system']['paths']:
        src, dst, route = path['src'], path['dst'], path['route']
        require(route in ('direct', 'staged'), 'EP6 requires direct or staged paths')
        rates['links'].append(dict(src=src, dst=dst, route=route, GBs=value('transferGBs', src, dst),
                                   us=value('latencyUs', src, dst)))
    return rates


def validate(record):
    require(type(record) is dict and record.get('schema') in (VERSION, PROBES), 'Unsupported schema')
    probes = record['schema'] == PROBES
    fields(record, 'schema systemId sessionId system evidenceSha256 warmups status profiled faults ' +
           ('probes' if probes else 'workload runs'), 'record')
    for k in ['systemId', 'sessionId']:
        require(type(record[k]) is str and re.fullmatch('[0-9a-f]{32}', record[k]), 'Invalid '+k)
    require(record['status'] == 'measured' and record['profiled'] is False and
            type(record['faults']) is int and record['faults'] == 0, 'Use measured, unprofiled, fault-free runs')
    positive(record['warmups'], 'excluded warmups', True)
    sha(record['evidenceSha256'], 'raw receipt digest')
    system = topology(record['system'])
    if probes:
        return probe_values(record, system)
    work = record['workload']
    fields(work, 'model revision weightsSha256 quantization draft mode kv engine build engineSha256 runtime '
                 'settingsSha256 promptSha256 expectedSha256 inputTokens outputTokens slots context cache sampling',
           'workload')
    for key, value in work.items():
        if key.endswith('Sha256'):
            sha(value, key)
        elif key in ['inputTokens', 'outputTokens', 'slots', 'context']:
            positive(value, key, True)
        else:
            label(value, key)
    require(work['inputTokens']+work['outputTokens'] <= work['context'] and work['outputTokens'] >= 2,
            'Check per-slot context and lengths')
    require(work['cache'] in ['fresh', 'warm'] and work['sampling'] == 'greedy', 'Check cache and sampling')
    if system['placement'] == 'arcane-ep6-1214':
        _, meta, layout = ep6()
        require(len(system['devices']) == 6 and system['host']['storage'] != 'none', 'Check EP6 hardware')
        require(work['model'] == entry_name(meta) and work['revision'] == meta['revision'] and
                work['engine'] == 'Arcane' and work['quantization'] == 'UD-IQ2_XXS + MXFP8' and
                work['draft'] in ('none', 'DSpark Q8_0 spec5') and work['mode'] in layout['modes'] and
                work['kv'] == layout['kv'], 'Check pinned 1214 workload')
        files = [f['sha256'] for f in meta['files'] if work['draft'] != 'none' or f['role'] != 'draft']
        require(work['weightsSha256'] == digest(files), 'Different checkpoint or draft')
    runs = record['runs']
    require(type(runs) is list and 2 <= len(runs) <= 1000, 'Need 2 to 1000 timed runs')
    first, speed = [], []
    for i, run in enumerate(runs):
        fields(run, 'rep firstMs decodeMs tokens outputSha256', 'run')
        require(type(run['rep']) is int and run['rep'] == i+1, 'Repetitions must start at 1 in order')
        require(run['outputSha256'] == work['expectedSha256'], 'Output differs from independent reference')
        require(type(run['tokens']) is int and run['tokens'] == work['slots']*work['outputTokens'],
                'Incomplete output')
        for key in ['firstMs', 'decodeMs']:
            positive(run[key], key)
        first.append(run['firstMs'])
        speed.append((run['tokens']-work['slots'])*1000/run['decodeMs'])
    return dict(systemKey=digest(system), workloadKey=digest(work),
                firstMs=statistics.median(first), decodeTokS=statistics.median(speed), runs=len(runs))


def aggregate(paths):
    sessions, receipts = set(), set()
    groups = defaultdict(lambda: defaultdict(list))
    systems, workloads = {}, {}
    probes = defaultdict(lambda: defaultdict(list))
    for path in paths:
        record = read(path)
        result = validate(record)
        require(record['sessionId'] not in sessions and record['evidenceSha256'] not in receipts,
                'Repeated session or raw receipt')
        sessions.add(record['sessionId'])
        receipts.add(record['evidenceSha256'])
        if 'probes' in result:
            systems[result['systemKey']] = topology(record['system'])
            for name, value in result['probes'].items():
                group = result['systemKey'], name, value['method']
                probes[group][record['systemId']].append(value)
            continue
        key = result['workloadKey'], result['systemKey']
        groups[key][record['systemId']].append(result)
        systems[key[1]] = topology(record['system'])
        workloads[key[0]] = record['workload']

    def stats(by_system, field):
        values = [statistics.median(r[field] for r in samples) for samples in by_system.values()]
        return dict(min=min(values), median=statistics.median(values), max=max(values))

    rows = []
    for (work, system), samples in sorted(groups.items()):
        rows.append(dict(workloadKey=work, systemKey=system, machines=len(samples),
                         sessions=sum(map(len, samples.values())), firstMs=stats(samples, 'firstMs'),
                         decodeTokS=stats(samples, 'decodeTokS')))
    summaries = [dict(systemKey=system, metric=metric, method=method, machines=len(samples),
                      sessions=sum(map(len, samples.values())), values=stats(samples, 'median'))
                 for (system, metric, method), samples in sorted(probes.items())]
    return dict(systems=systems, workloads=workloads, groups=rows, probes=summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    start = commands.add_parser('init', help='write a local, incomplete measurement form')
    start.add_argument('output')
    start.add_argument('--devices', type=int, default=1)
    start.add_argument('--ep6', choices=('balanced', 'lossless'))
    start.add_argument('--plain', action='store_true')
    for command in ['check', 'pack', 'repeat', 'probes', 'rates']:
        p = commands.add_parser(command)
        p.add_argument('record')
        if command != 'check':
            p.add_argument('output')
    commands.add_parser('aggregate').add_argument('records', nargs='+')
    args = parser.parse_args()
    if args.action == 'init':
        return init(args)
    if args.action == 'aggregate':
        result = aggregate(args.records)
    else:
        record = read(args.record)
        if args.action == 'probes':
            return write(args.output, probe_form(record))
        if args.action == 'rates':
            return write(args.output, scenario(record))
        result = validate(record)
        if args.action == 'repeat':
            if record['schema'] == PROBES:
                return write(args.output, probe_form(record))
            record.update(sessionId=secrets.token_hex(16), runs=[], evidenceSha256=None,
                          faults=None, profiled=None, status=None)
            return write(args.output, record)
        if args.action == 'pack':
            out = Path(args.output)
            out.mkdir(parents=True, exist_ok=True)
            record['system'] = topology(record['system'])
            write(out/(digest(record)+'.json'), record)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    try:
        main()
    except (KeyError, TypeError, ValueError, OSError, OverflowError, RecursionError) as exc:
        sys.exit('Measurement error: '+str(exc))
