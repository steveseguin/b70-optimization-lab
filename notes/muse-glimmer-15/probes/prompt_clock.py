"""Diagnostic (not a benchmark): the worker protocol (reset, prompt, 256-token reply) on CARDS with the DFlash-2
split off and on, sampling each card's actual clock and throttle reasons every 2 ms during each prompt.
Usage: prompt_clock.py ENGINE MODEL DRAFT CARDS DRM_CARD,DRM_CARD (DRM names in the same order as CARDS; run from the
repository root)."""
import os, sys, time, threading, statistics
from pathlib import Path
sys.path.insert(0, 'arcane/tests')
import arcane_probe
from arcane_probe import PROMPTS, Worker, check_idle, journal_cursor, tokenize  # noqa: E402
check_idle()
engine, MODEL, DRAFT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
cards, drm = sys.argv[4], sys.argv[5].split(',')
base = [f'/sys/class/drm/{d}/device/tile0/gt0/freq0' for d in drm]
samples, stop = [], threading.Event()
def sampler():
    while not stop.is_set():
        t = time.monotonic()
        row = [t]
        for b in base:
            row.append(int(open(b + '/act_freq').read()))
            row.append(open(b + '/throttle/reasons').read().strip())
        samples.append(row)
        time.sleep(0.002)
threading.Thread(target=sampler, daemon=True).start()
env = {k: v for k, v in os.environ.items() if not k.startswith(('B70_', 'ONEAPI_DEVICE_SELECTOR'))}
env.update(ZE_ENABLE_PCI_ID_DEVICE_ORDER='1', ZES_ENABLE_SYSMAN='1', B70_HOST_CACHE='0', B70_PROF='0', B70_TP_P2P='1')
prompts = {k: tokenize(engine, MODEL, s, env, effort='low') for k, s in PROMPTS.items()}
cursor = journal_cursor()
for rep in range(2):
    for split in ('0', '1') if rep == 0 else ('1', '0'):
        e = dict(env, B70_MUSE_DRAFT_SPLIT=split)
        cmd = [engine, '--model', MODEL, '--ctx', '12288', '--kv', 'f16', '--mode', 'lossless', '--lookup', '0',
               '--reasoning-effort', 'low', '--cards', cards, '--draft', DRAFT, '--spec', '3']
        with Worker(cmd, e, Path(f'prompt_clock_{cards.replace(",", "-")}_{split}_{rep}.log'), cursor) as w:
            for gap in (0.0, 0.0):
                row = []
                for tag, ids in prompts.items():
                    time.sleep(gap)
                    w.command('R')
                    t0 = time.monotonic()
                    fed = w.command('F ' + ' '.join(map(str, ids)), '@@FED ', timeout=300)
                    t1 = time.monotonic()
                    w.generate_after_feed(int(fed.split()[2]), 256)
                    win = [s for s in samples if t0 <= s[0] <= t1]
                    f = [round(statistics.mean(s[1 + 2 * c] for s in win)) for c in range(len(base))]
                    thr = sorted({s[2 + 2 * c] for s in win for c in range(len(base))} - {'none'})
                    row.append(f"{tag}={float(fed.split()[3]):.1f}ms mhz={f} thr={thr}")
                print(f'split={split} rep={rep}', ' | '.join(row), flush=True)
stop.set()
