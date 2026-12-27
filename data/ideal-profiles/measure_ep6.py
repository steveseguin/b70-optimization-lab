"""Opt-in Linux Arcane EP6 benchmark. All raw output stays in a new private work directory."""
import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import benchmark as b
from benchmark import digest, read, require, ROOT
from feedback import MODES, publishable, save

FAULT = re.compile(r'page.?fault|gpu.?hang|catastrophic|xe_gt_tlb|resetting.*gpu|fatal error|SIGSEGV|SIGABRT', re.I)
PROFILE = ('B70_PROF', 'B70_DSV41_BLOCK_PROFILE', 'B70_DSV41_EP_PROFILE', 'B70_DSV41_ENGRAM_CACHE_STATS',
           'B70_DSV41_DSPARK_PROF', 'B70_DSV41_DSPARK_CONF_STATS')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def journal(*args):
    result = subprocess.run(['journalctl', '-k', '-b', '--no-pager', '--show-cursor', *args],
                            text=True, capture_output=True, check=True, timeout=30)
    require(not result.stderr.strip() and '-- cursor: ' in result.stdout, 'Need readable kernel journal')
    return result.stdout


def parse(stdout, reps):
    rows = iter(line for line in stdout.splitlines() if line.startswith('@@') and not line.startswith('@@CAP '))
    def take(prefix):
        line = next(rows, '')
        require(line.startswith(prefix), 'Expected '+prefix+' in engine output')
        return line
    ready = take('@@READY ')
    runs = []
    for i in range(reps+1):
        if i:
            require(take('@@') in ('@@OK', '@@ROK'), 'Reset failed')
        fed = take('@@FED 2048 ')
        require('restored=0 eval=2048 ' in fed, 'Fresh prompt required')
        ids = [int(take('@@TOK ').split()[1]) for _ in range(32)]
        done = take('@@DONE 32 ')
        require(ids[0] == int(fed.split()[2]), 'First ID differs')
        runs.append(dict(rep=i, firstMs=float(fed.split()[3]), decodeMs=float(done.split()[2]),
                         fedLine=fed, tokens=len(ids), outIds=ids, outputSha256=digest([ids])))
    require(not any(x.startswith(('@@ERR', '@@FED', '@@TOK', '@@DONE')) for x in rows), 'Unexpected response')
    return dict(ready=ready), runs


def session(args, mode, kind, paths, tokens, settings):
    diagnostic = kind == 'diag'
    spec = 0 if kind == 'ref' else 5
    reps = 3 if kind == 'measure' else 1
    label = f'{kind}_{mode}_spec{spec}'
    print(label, flush=True)
    dest = args.work/('diag_prof' if diagnostic else 'receipts')
    command = ['bash', str(args.wrapper), str(args.engine), '--model', str(paths[0]), '--ple', str(paths[6]),
               '--cards', '0,1,2,3,4,5', '--ctx', '16384', '--kv', 'f16', '--slots', '1', '--mode', mode, '--serve']
    if spec:
        command += ['--draft', str(paths[5]), '--spec', '5']
    env = dict(settings)
    if diagnostic:
        env.update(dict.fromkeys(PROFILE, '1'))
    # Each G includes the first distribution from F. Reset between complete requests.
    request = 'F '+' '.join(map(str, tokens))+'\nG 32\n'
    cursor = journal('-n', '1').split('-- cursor: ')[-1].strip()
    log = dest/(label+'.stderr.log')
    with log.open('x') as f:
        result = subprocess.run(command, input='R\n'.join([request]*(reps+1))+'Q\n', text=True,
                                stdout=subprocess.PIPE, stderr=f, env={**os.environ, **env}, timeout=1800, check=True)
    # journalctl can omit the cursor when no newer entries exist. Include the cursor entry itself.
    window = journal('--cursor', cursor)
    require(not FAULT.search(window) and not FAULT.search(log.read_text(encoding='utf8')), 'GPU fault or engine error')
    info, rows = parse(result.stdout, reps)
    require(len({r['outputSha256'] for r in rows}) == 1, 'Output differs across runs')
    rec = dict(mode=mode, spec=spec, env=env, info=info, warmups=1, warmupRuns=rows[:1], runs=rows[1:],
               journalFaultDelta=0, stderrFaults=0)
    save(dest/(label+'.json'), rec)
    return rec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('work', 'engine', 'wrapper', 'model-root', 'prompt', 'hardware', 'hardware-receipt'):
        parser.add_argument('--'+key, required=True, type=Path)
    for key in ('build', 'runtime'):
        parser.add_argument('--'+key, required=True)
    parser.add_argument('--run', action='store_true', help='execute on an idle, verified six-card host')
    args = parser.parse_args()
    b.label(args.build, 'build')
    b.label(args.runtime, 'runtime')
    hw = read(args.hardware)
    b.scenario(hw)
    require(hw['system']['placement'] == 'arcane-ep6-1214' and sha(args.hardware_receipt) == hw['evidenceSha256'],
            'Verify this host and probe receipt')
    tokens = read(args.prompt)['tokens']
    require(len(tokens) == 2048 and all(type(t) is int and 0 <= t < 129280 for t in tokens), 'Need 2048 token IDs')
    require(args.engine.is_file() and args.wrapper.is_file() and not args.work.exists(), 'Check engine and new workspace')
    require(not any(k.startswith('B70_') and k != 'B70_NEO_ROOT' for k in os.environ), 'Use a clean Arcane environment')
    subprocess.run(['node', ROOT/'ep6.mjs', 'verify-files', args.model_root]+(['--full'] if args.run else []), check=True)
    if not args.run:
        print('Inputs checked. Use --run for full file verification and GPU measurements.')
        return
    require(sys.platform == 'linux', 'Linux required')
    cpus = sorted(os.sched_getaffinity(0))
    require(len(cpus) >= 4, 'Insufficient CPU allowance')
    os.sched_setaffinity(0, cpus[:len(cpus)//2])
    workers = min(32, len(cpus)//2-1)
    settings = dict(B70_HOST_CACHE_MB='0', B70_DSV41_PARALLEL_LOAD='0', B70_DSV41_ENGRAM_WORKERS=str(workers),
                    OMP_NUM_THREADS='1', SYCL_UR_USE_LEVEL_ZERO_V2='1')
    paths = [args.model_root/f['path'] for f in b.ep6()[1]['files']]
    binary = sha(args.engine)
    work = args.work
    work.mkdir(mode=0o700)
    receipts = work/'receipts'
    receipts.mkdir()
    (work/'diag_prof').mkdir()
    shutil.copyfile(args.hardware_receipt, receipts/'hw_probes_receipt.json')
    save(work/'submissions'/(digest(hw)+'.json'), hw)
    save(receipts/'prompt_2048_ids.json', dict(tokens=tokens))
    for mode in MODES:
        template = work/(mode+'.json')
        b.init(argparse.Namespace(ep6=mode, plain=False, output=template))
        record = read(template)
        runs = {}
        for kind in ('ref', 'measure', 'diag'):
            require(sha(args.engine) == binary, 'Binary changed')
            result = session(args, mode, kind, paths, tokens, settings)
            runs[kind] = result['runs']
            require(runs[kind][0]['outputSha256'] == runs['ref'][0]['outputSha256'], 'Reference parity failed')
        config = dict(mode=mode, environment=settings, wrapperSha256=sha(args.wrapper), cards=list(range(6)),
                      spec=5, context=16384, kv='f16', slots=1, cache='fresh')
        timed = [{k: row[k] for k in ('rep', 'firstMs', 'decodeMs', 'tokens', 'outputSha256')}
                 for row in runs['measure']]
        receipt = receipts/f'session_{mode}_spec5_receipt.json'
        save(receipt, dict(sessionId=record['sessionId'], normalizedSettings=config, engineSha256=binary,
                           promptSha256=digest([tokens]), runs=timed, expectedSha256=runs['ref'][0]['outputSha256']))
        record.update(systemId=hw['systemId'], system=hw['system'], runs=timed, evidenceSha256=sha(receipt),
                      faults=0, profiled=False, status='measured')
        w = record['workload']
        w.update(build=args.build, runtime=args.runtime, settingsSha256=digest(config), engineSha256=binary,
                 promptSha256=digest([tokens]), expectedSha256=runs['ref'][0]['outputSha256'],
                 weightsSha256=digest([f['sha256'] for f in b.ep6()[1]['files']]))
        b.validate(record)
        save(work/'submissions'/(digest(record)+'.json'), record)
    publishable(work, work/'share')


if __name__ == '__main__':
    main()
