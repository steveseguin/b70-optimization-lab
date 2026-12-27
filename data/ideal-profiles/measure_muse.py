"""Measure the pinned Muse GGUFs on a single Intel B70. Python 3.9+, no downloads."""
import argparse
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INDEX = json.loads((ROOT/'index.json').read_bytes())
PLAIN, SPEC = 'muse', 'muse-dflash'
CASES = {p['case']: p for p in INDEX['profiles'] if p['case'] in (PLAIN, SPEC)}
ORDER = [PLAIN, SPEC, PLAIN, SPEC, SPEC, PLAIN]
BOARD = INDEX['boards'][CASES[PLAIN]['board']]
PCI = json.loads((ROOT/'topology/single-gpu.json').read_bytes())['ranks'][0]['pci']
FLAGS = {'B70_MUSE_DDTREE': '0', 'B70_MUSE_HOST_EMBED': '0', 'B70_MUSE_LL_ADAPT': '0',
         'B70_MUSE_HYBRID_KV': '0', 'B70_MUSE_DF2_PREFILL_SKIP': '1', 'B70_LOOKUP_N': '0'}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def write(path, data):
    with path.open('x', encoding='utf-8') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write('\n')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def board():
    device = Path('/sys/bus/pci/devices')/PCI
    def value(name):
        return (device/name).read_text().strip()
    caps = [int(f.read_text()) for f in device.glob('hwmon/hwmon*/power1_cap')]
    check(len(caps) == 1, 'Cannot identify the card power cap')
    return dict(pci=PCI, subsystemVendor=value('subsystem_vendor'), subsystemDevice=value('subsystem_device'),
                powerCapW=caps[0]/1e6)


def verify_hardware(observed):
    check(observed['pci'] == PCI and all(observed[k] == BOARD[k] for k in
          ('subsystemVendor', 'subsystemDevice', 'powerCapW')), 'Board, slot or power cap differs from calibration')


def argv(engine, models, case, tokens):
    w = CASES[case]['workload']
    check(w['chunk'] == 256 and w['context'] == 8192 and w['kv'] == 'FP16' and w['quality'] == 'reference'
          and w['batch'] == w['devices'] == 1 and w['promptTokens'] == 4096 and w['outputTokens'] == 128
          and w['draftTokens'] == (15 if case == SPEC else 0), 'Unsupported workload')
    args = [str(engine), '--model', str(models['muse15_30b']), '--card', '0', '--ctx', '8192',
            '--mode', 'lossless', '--kv', 'f16', '--temp', '0', '--slots', '1',
            '--gen', '128', '--tokens', ','.join(map(str, tokens))]
    if case == SPEC:
        args.extend(['--draft', str(models['muse15_dflash']), '--spec', '15'])
    return args


def one(pattern, text, name):
    matches = re.findall(pattern, text, re.M)
    check(len(matches) == 1, 'Missing or ambiguous '+name)
    return matches[0]


def parse(case, stdout, stderr):
    startup = one(r'^\[b70_engine\] Loaded .* \(arch=muse-glimmer, L=52, E=6656, FF=19968, H=32/2, HD=128, V=202048\)'
                  r' on card\(s\) (.+?) \(TP=1\) \| ctx=8192 slots=1 kv=f16 mode=lossless mtp=(.+?) \| VRAM=([\d.]+) GiB',
                  stderr, 'Muse Lossless startup')
    check(startup[0].lower() == '0 ['+PCI+']', 'Cannot confirm the calibrated PCI device')
    check(startup[1] == ('0 spec=dflash2(k=15)' if case == SPEC else '0'), 'Unexpected speculation mode')
    pre = one(r'^PREFILL\s+4096 tok in ([\d.]+) ms \([\d.]+ tok/s\)$', stdout, 'fresh prefill')
    dec, settings = one(r'^DECODE\s+128 tok in ([\d.]+) ms \([\d.]+ tok/s\) \[(.+)\]$', stdout, 'complete decode')
    settings = settings.split(', ')
    check(settings[:3] == ['kv=f16', 'tp=1', 'slots=1'] and settings[-1] == 'mode=lossless', 'Decode mode differs')
    tokens = [int(t) for t in one(r'^TOKENS ([0-9,]+)$', stdout, 'output tokens').split(',')]
    check(len(tokens) == 128 and all(0 <= t < 202048 for t in tokens), 'Incomplete or invalid output')
    acceptance = None
    if case == SPEC:
        check(settings[3] == 'dflash2=15', 'Expected a fixed 15-token chain')
        steps = int(one(r'^steps=(\d+)$', '\n'.join(settings), 'steps'))
        accepted, proposed = map(int, one(r'^accept=(\d+)/(\d+) \([\d.]+%\)$', '\n'.join(settings), 'acceptance'))
        check(0 < steps <= 127 and steps+accepted == 127 and accepted <= proposed <= 15*steps,
              'Inconsistent draft counts')
        acceptance = dict(steps=steps, accepted=accepted, proposed=proposed)
    else:
        check(settings[3] == 'mtp=0', 'Plain decode must have speculation disabled')
    pre, dec = float(pre), float(dec)
    check(all(math.isfinite(x) and x > 0 for x in (pre, dec)), 'Invalid timing')
    return dict(case=case, prefillMs=pre, decodeMs=dec, prefillTokS=4096000/pre, decodeTokS=127000/dec,
                allocatedGiB=float(startup[2]), outputIds=tokens, acceptance=acceptance)


def prompt_check(ids):
    check(isinstance(ids, list) and len(ids) == 4096 and all(type(t) is int and 0 <= t < 202048 for t in ids),
          'Expected a JSON array of 4096 Muse token IDs')


def summarize(folder):
    meta = json.loads((folder/'run.json').read_bytes())
    check(meta['kind'] == 'measured' and meta['timing'] == 'unprofiled' and meta['flags'] == FLAGS,
          'Expected unprofiled Muse runs')
    check(re.fullmatch('[a-f0-9]{64}', meta['engineSha256']) and meta['build'].strip(), 'Missing build identity')
    check(meta['profiles'] == {k: v['profileId'] for k,v in CASES.items()}, 'Profile mismatch')
    check(meta['weights'] == {k: pin['sha256'] for k,pin in INDEX['gguf'].items()}, 'Weight identity mismatch')
    prompt_check(meta['tokens'])
    verify_hardware(meta['board'])
    samples = []
    for i, case in enumerate(ORDER):
        stem = folder/(str(i)+'-'+case)
        sample = parse(case, stem.with_suffix('.stdout').read_text(), stem.with_suffix('.stderr').read_text())
        check(sample['outputIds'] == (samples or [sample])[0]['outputIds'], 'Output differs from the plain control at '+str(i))
        samples.append(sample)
    report = dict(session=meta['session'], timing='unprofiled', outputParity='pass', results={})
    for case, entry in CASES.items():
        rows = [s for s in samples[2:] if s['case'] == case]
        baseline = json.loads((ROOT/entry['path']/'profile.json').read_bytes())
        check(baseline['id'] == entry['profileId'], 'Wrong baseline')
        rates = {k: statistics.median(s[k] for s in rows) for k in ('prefillTokS', 'decodeTokS')}
        result = dict(profileId=entry['profileId'], board=entry['board'], build=meta['build']+'@'+meta['engineSha256'],
                      session=meta['session'], count=len(rows), kind='measured', timing='unprofiled', outputParity='pass',
                      status='matched', **rates)
        if case == SPEC:
            result.update(status='unmatched', acceptance=[s['acceptance'] for s in rows],
                          reason='Arcane prints totals only. The modeled per-step prefix is unverified.')
        elif any(row[phase+'Ms']*1000 < baseline[phase]['lowerUs'] for row in rows for phase in ('prefill', 'decode')):
            result.update(status='investigate', reason='A timed interval beats the schedule bound.')
        else:
            result['errorPct'] = {phase: 100*(baseline[phase]['scheduledTokS']/rates[phase+'TokS']-1)
                                  for phase in ('prefill','decode')}
        report['results'][case] = result
    return report


def run(a):
    engine = a.engine.resolve(strict=True)
    check(engine.is_file() and os.access(engine, os.X_OK), 'Expected an executable b70_engine')
    hw = board()
    verify_hardware(hw)
    models = {'muse15_30b': a.model.resolve(strict=True), 'muse15_dflash': a.draft.resolve(strict=True)}
    hashes = {}
    for name, path in models.items():
        pin = INDEX['gguf'][name]
        check(path.is_file() and path.stat().st_size == pin['bytes'], 'Wrong file size for '+name)
        hashes[name] = sha(path)
        check(hashes[name] == pin['sha256'], 'Wrong GGUF payload for '+name)
    # Repeat a public deterministic block. Supply JSON IDs for a specific benchmark workload.
    tokens = json.loads(a.tokens.read_bytes()) if a.tokens else [1000+i%64 for i in range(4096)]
    prompt_check(tokens)
    meta = dict(kind='measured', timing='unprofiled', session=str(uuid.uuid4()), board=hw, tokens=tokens,
                build=a.build, engineSha256=sha(engine), flags=FLAGS, weights=hashes,
                profiles={k: v['profileId'] for k,v in CASES.items()})
    check(a.build.strip(), 'Supply the actual runtime revision')
    if a.cmd == 'check':
        print(json.dumps(dict(board=hw, weights=hashes, engineSha256=meta['engineSha256']), indent=2))
        return
    out = a.directory.resolve()
    check(out != ROOT and ROOT not in out.parents, 'Save raw logs outside the catalog')
    out.mkdir()
    write(out/'run.json', meta)
    env = {k: os.environ[k] for k in ('HOME', 'PATH', 'LD_LIBRARY_PATH', 'LIBRARY_PATH', 'TMPDIR') if k in os.environ}
    env.update(FLAGS, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
    for i, case in enumerate(ORDER):
        check(board() == hw and sha(engine) == meta['engineSha256'], 'Board or binary changed during the run')
        stem = out/(str(i)+'-'+case)
        with stem.with_suffix('.stdout').open('xb') as stdout, stem.with_suffix('.stderr').open('xb') as stderr:
            subprocess.run(argv(engine, models, case, tokens), env=env, stdout=stdout, stderr=stderr,
                           stdin=subprocess.DEVNULL, timeout=900, check=True)
        sample = parse(case, stem.with_suffix('.stdout').read_text(), stem.with_suffix('.stderr').read_text())
        if i == 0:
            control = sample['outputIds']
        check(sample['outputIds'] == control, 'Output mismatch. Keep the logs and investigate.')
        print(stem.name, 'warmup' if i < 2 else 'timed', round(sample['decodeTokS'], 2), 'tok/s', flush=True)
    result = summarize(out)
    write(out/'comparison.json', result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest='cmd', required=True)
    cmd.add_parser('replay').add_argument('directory', type=Path)
    for mode in ('check','run'):
        p = cmd.add_parser(mode)
        p.add_argument('--engine', type=Path, required=True)
        p.add_argument('--model', type=Path, required=True)
        p.add_argument('--draft', type=Path, required=True)
        p.add_argument('--tokens', type=Path)
        p.add_argument('--build', required=True)
        if mode == 'run':
            p.add_argument('directory', type=Path)
    a = parser.parse_args()
    if a.cmd == 'replay':
        print(json.dumps(summarize(a.directory), indent=2))
    else:
        run(a)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError, IndexError, subprocess.SubprocessError) as error:
        sys.exit('Muse comparison stopped. '+str(error)[:240])
