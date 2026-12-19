#!/usr/bin/env python3
"""Run fresh target-only DeepSeek workers on the same tasks and compare their full score traces bit for bit.

Every worker gets the suite's own launch flags, chat framing and request path. B70_DSV41_SERIAL_TRACE makes each
worker write the compressed layer-20 rows and all 129,280 scores at every step. Workers that should be identical
must write identical files; the output IDs are also checked against the suite report's first target-only arm.

Usage (from the repository root, after the build's environment is loaded):
  stage_trace.py ENGINE MODEL_DIR SUITE_REPORT CARDS WORKERS TRACE_DIR OUTPUT [--env K=V ...] [--keep]

MODEL_DIR holds the UD-Q3_K_XL / UD-IQ2_XXS folders, the DSpark file and engram/. TRACE_DIR needs about 2 GB per
worker for the eight suite tasks; traces are deleted after comparison unless --keep is given.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import time

sys.path.insert(0, 'arcane/tests')
import verify_arcane_lossless_suite as suite  # noqa: E402
from arcane_probe import check_idle, journal_cursor, check_health  # noqa: E402

ORDER = ('incident-retrospective,code-review,customer-email,sql-debugging,release-plan,benchmark-analysis,'
         'architecture-tradeoff,bug-report-synthesis')


def model_paths(root: Path) -> dict:
    paths = {'dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf': root / 'dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf',
             'DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file':
                 root / 'engram/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file'}
    for sub in ('UD-Q3_K_XL', 'UD-IQ2_XXS'):
        for f in (root / sub).glob('*-00001-of-*.gguf'):
            paths[f.name] = f
    return paths


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    return h.hexdigest()


def first_difference(a: Path, b: Path):
    """Byte offset of the first difference and the largest FP32-view change in the first differing MiB."""
    with a.open('rb') as fa, b.open('rb') as fb:
        offset = 0
        while True:
            x, y = fa.read(1 << 20), fb.read(1 << 20)
            if not x and not y:
                return None
            if x != y:
                n = min(len(x), len(y)) // 4 * 4
                fx, fy = struct.unpack(f'<{n // 4}f', x[:n]), struct.unpack(f'<{n // 4}f', y[:n])
                bad = [i for i in range(n // 4) if x[4 * i:4 * i + 4] != y[4 * i:4 * i + 4]]
                if not bad:
                    return dict(byte=offset + n, max_fp32_view_delta=None)
                return dict(byte=offset + 4 * bad[0], max_fp32_view_delta=max(abs(fx[i] - fy[i]) for i in bad))
            offset += len(x)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('engine', type=Path)
    p.add_argument('model_dir', type=Path)
    p.add_argument('report', type=Path)
    p.add_argument('cards')
    p.add_argument('workers', type=int)
    p.add_argument('trace_dir', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--tasks', default=ORDER)
    p.add_argument('--env', nargs='*', default=[])
    p.add_argument('--keep', action='store_true')
    args = p.parse_args()
    ref = json.loads(args.report.read_text())
    serial = {r['prompt_id']: r['output_ids'] for x in ref['runs'] if x['arm'] == 'serial1' for r in x['rows']}
    tasks = args.tasks.split(',')
    report = dict(ref, cards=list(map(int, args.cards.split(','))), depth=0)
    launch = suite.flags(report, False)
    paths = model_paths(args.model_dir)
    cmd = [args.engine, *(paths.get(k, k) for k in launch[:-1])]
    check_idle()
    cursor = journal_cursor()
    args.output.mkdir(parents=True)
    args.trace_dir.mkdir(parents=True, exist_ok=True)
    rows, traces = [], []
    for w in range(args.workers):
        trace = args.trace_dir / f'w{w}.trace'
        env = suite.worker_env(os.environ)
        for kv in args.env:
            k, v = kv.split('=', 1)
            env[k] = v
        env['B70_DSV41_SERIAL_TRACE'] = str(trace)
        with suite.TimedWorker(cmd, env, args.output / f'worker{w}.log', cursor) as worker:
            for t in tasks:
                got = suite.request(worker, ref['input_ids'][t], ref['stops'], limit=512)['output_ids']
                want = serial[t][:512]
                first = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), None)
                if first is None and len(got) != len(want):
                    first = min(len(got), len(want))
                rows.append(dict(worker=w, task=t, tokens=len(got), first_id_diff=first,
                                 time=time.strftime('%H:%M:%S')))
                print(rows[-1], flush=True)
        traces.append(dict(worker=w, bytes=trace.stat().st_size, sha256=sha256(trace)))
    check_health(cursor)
    digests = [t['sha256'] for t in traces]
    common = max(set(digests), key=digests.count)
    base = args.trace_dir / f'w{digests.index(common)}.trace'
    for t in traces:
        t['matches_most_common'] = t['sha256'] == common
        if not t['matches_most_common']:
            t['first_difference'] = first_difference(base, args.trace_dir / f"w{t['worker']}.trace")
    result = dict(engine=str(args.engine), env=args.env, tasks=tasks, rows=rows, traces=traces,
                  workers_differing=sum(not t['matches_most_common'] for t in traces))
    (args.output / 'result.json').write_text(json.dumps(result, indent=1) + '\n')
    print('STAGE_TRACE', result['workers_differing'], 'of', args.workers, 'workers differ from the most common trace')
    if not args.keep:
        for t in traces:
            (args.trace_dir / f"w{t['worker']}.trace").unlink()


if __name__ == '__main__':
    main()
