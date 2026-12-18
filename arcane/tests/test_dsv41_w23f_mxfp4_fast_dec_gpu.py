#!/usr/bin/env python3
"""Wave-23F Track B standalone zero-drain small-hit MXFP4 decode gate."""
import concurrent.futures
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arcane_include import include_flags

SOURCE = Path(__file__).resolve().with_suffix('.cpp')
ICPX = shutil.which('icpx') or '/opt/intel/oneapi/compiler/latest/bin/icpx'
SCRATCH = Path('/mnt/fast-ai/tmp/w23f_mxfp4' if os.access('/mnt/fast-ai/tmp', os.W_OK) else '/tmp/w23f_mxfp4')
NEO = Path('/mnt/fast-ai/neo-26.44/root')
FLAGS = ['-std=c++20', '-O2', '-Wall', '-Wextra', '-Werror', '-Wno-null-character', *include_flags()]
SYCL = ['-fsycl', '-fsycl-device-code-split=per_source', '-Wno-overriding-option', '-fp-model=precise',
        '-ffp-contract=off', '-foffload-fp32-prec-div', '-foffload-fp32-prec-sqrt']
AOT = ['-fsycl-targets=spir64_gen', '-Wno-unused-command-line-argument', '-Xs', '-device bmg-g31']
FAULTS = re.compile(r'Fault response|CAT error|engine reset|exec queue reset|GPU HANG|'
                    r'(?:dev)?coredump(?! has been deleted)|job timed out|timed out job|job timeout', re.I)
GPU = '--gpu' in sys.argv
if GPU:
    sys.argv.remove('--gpu')


def run(cmd, env=None, cwd=None, timeout=300):
    p = subprocess.run([str(x) for x in cmd], env=env, cwd=cwd, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    print(p.stdout, end='', flush=True)
    p.check_returncode()
    return p.stdout


def env_for(directory, card=False):
    env = dict(os.environ, TMPDIR=str(directory))
    env.pop('ONEAPI_DEVICE_SELECTOR', None)
    if card:
        comp = Path(ICPX).resolve().parents[1]
        libs = [str(NEO / 'usr/lib/x86_64-linux-gnu'), str(NEO / 'usr/local/lib'), str(comp / 'lib'),
                str(comp.parents[1] / 'umf/latest/lib')]
        if env.get('LD_LIBRARY_PATH'):
            libs.append(env['LD_LIBRARY_PATH'])
        env.update(ZE_AFFINITY_MASK='5', ONEAPI_DEVICE_SELECTOR='level_zero:0',
                   ZE_ENABLE_PCI_ID_DEVICE_ORDER='1', SYCL_UR_USE_LEVEL_ZERO_V2='1',
                   UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD='1',
                   ZE_ENABLE_ALT_DRIVERS=str(NEO / 'usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1'),
                   B70_PROF='0', LD_LIBRARY_PATH=os.pathsep.join(libs))
    return env


def journal(*args):
    p = subprocess.run(['journalctl', '-k', '-b', '--no-pager', '-o', 'cat', *args],
                       text=True, capture_output=True, timeout=60)
    if p.returncode:
        raise AssertionError(p.stderr)
    return p.stdout


def cursor():
    return journal('-n', '1', '--show-cursor').partition('-- cursor: ')[2].strip()


def audit(exe):
    data = Path(exe).read_bytes()
    # (number of specializations, execution_env SIMD width). ESIMD is SIMD 1.
    expected = {b'Mxfp4MoeInlineDecKernel': (8, 16), b'Mxfp4MoeInlineDpasKernel': (2, 1)}
    checked = {family: set() for family in expected}
    for block in re.split(rb'\n  - name:\s*', data)[1:]:
        name = block.split(b'\n', 1)[0].strip()
        family = next((key for key in expected if key in name), None)
        if family is None:
            continue
        info = block.split(b'\0', 1)[0]
        _, marker, tail = info.partition(b'\n    execution_env:')
        if not marker:
            continue  # kernels_misc_info repeats the names without execution_env
        env = re.split(rb'\n    \S', tail, maxsplit=1)[0]
        for field, want in ((b'grf_count', 128), (b'simd_size', expected[family][1])):
            values = re.findall(rb'^      ' + field + rb':[ \t]*(\d+)[ \t]*$', env, re.M)
            if values != [str(want).encode()]:
                raise AssertionError(f'{name!r}: expected execution_env.{field.decode()}={want}, got {values}')
        if re.search(rb'\b(?:spill|private|scratch)(?:_mem)?_size:\s*[1-9]', info):
            raise AssertionError(f'{name!r}: nonzero spill, private or scratch size')
        if b'per_thread_memory_buffers:' in info:
            raise AssertionError(f'{name!r}: per-thread memory buffer present')
        if name in checked[family]:
            raise AssertionError(f'duplicate .ze_info kernel: {name!r}')
        checked[family].add(name)
    for family, (count, simd) in expected.items():
        if len(checked[family]) != count:
            raise AssertionError(f'expected {count} {family.decode()} entries, found {checked[family]}')
        print(f'ZEINFO_PASS {family.decode()} kernels={count} grf=128 simd={simd} '
              'spill=0 private=0 scratch=0 ptmb=0', flush=True)


class W23F(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(prefix='run-', dir=SCRATCH)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_check(self):
        env = env_for(self.root)
        host = self.root / 'host'
        asan = self.root / 'asan'
        jobs = {
            'host-O2': ['g++', *FLAGS, '-ffp-contract=off', '-DB70_SHARED_HOST_ONLY=1', SOURCE, '-o', host],
            'host-asan-ubsan': ['g++', *FLAGS, '-O1', '-g', '-fsanitize=address,undefined',
                                '-fno-sanitize-recover=all', '-DB70_SHARED_HOST_ONLY=1', SOURCE, '-o', asan],
        }
        if Path(ICPX).is_file():
            jobs['BMG-G31'] = [ICPX, *FLAGS, *SYCL, *AOT, '-fsyntax-only', SOURCE]
            jobs['Xe-LPG'] = [ICPX, *FLAGS, *SYCL, '-fsycl-targets=spir64_gen',
                              '-Wno-unused-command-line-argument', '-Xs', '-device mtl-u',
                              '-DB70_XE_LPG=1', '-fsyntax-only', SOURCE]
        else:
            print('SKIPPED icpx syntax checks (oneAPI unavailable)', flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futures = {name: pool.submit(run, cmd, env, self.root, 300) for name, cmd in jobs.items()}
            for name, future in futures.items():
                future.result()
                print('OFFLINE_PASS', name, flush=True)
        asan_env = dict(env, ASAN_OPTIONS='detect_leaks=1:abort_on_error=1')
        run([host], env, self.root, 60)
        run([asan], asan_env, self.root, 60)
        print('W23F_CHECK_PASS', flush=True)

    @unittest.skipUnless(GPU, 'SKIPPED Card-5 GPU gate (use --gpu)')
    def test_gpu(self):
        if subprocess.run(['pgrep', '-x', 'b70_engine'], capture_output=True).returncode == 0:
            raise AssertionError('b70_engine running')
        exe = SCRATCH / 'w23f_mxfp4_aot'
        c0 = cursor()
        run([ICPX, *FLAGS, *SYCL, *AOT, SOURCE, '-o', exe], env_for(SCRATCH), SCRATCH, 300)
        audit(exe)
        env = env_for(SCRATCH, True)
        out = run([exe], env, SCRATCH, 120)
        match = re.search(r'GPU_PASS parity_comparisons=(\d+) values=(\d+) max_ulp=0', out)
        # Each mode compares act, full down and down-only for six hit counts,
        # then compares act and output for M=2..7 against M=1.
        if not match or int(match.group(1)) != 2 * (6 * 3 + 6 * 2):
            raise AssertionError('incomplete 0-ULP parity gate')
        for dpas in (0, 1):
            self.assertIn(f'M_INVARIANCE M=1..7 dpas={dpas} memcmp=0', out)
            for hits, m in ((1, 1), (6, 1), (7, 7), (12, 2), (24, 4), (36, 6)):
                for gate_up in (0, 1):
                    self.assertIn(f'PARITY dpas={dpas} gate_up={gate_up} hits={hits} M={m} ', out)
        print(f'ZERO_ULP_PASS comparisons={match.group(1)} values={match.group(2)} memcmp=0', flush=True)

        for M in (1, 2, 4, 6):
            for candidate, baseline in (('inline_lossless', 'lossless'), ('inline_dpas', 'dpas')):
                times = {}
                for mode in (candidate, baseline, baseline, candidate):
                    text = run([exe, '--bench', str(M), mode], env, SCRATCH, 120)
                    value = float(re.search(r'\bus=([\d.]+)', text).group(1))
                    times.setdefault(mode, []).append(value)
                inline = sum(times[candidate]) / 2
                base = sum(times[baseline]) / 2
                print(f'COLD_ABBA M={M} hits={6*M} candidate={candidate} baseline={baseline} baseline_us={base:.3f} '
                      f'inline_us={inline:.3f} inline_speedup={base/inline:.4f}x fresh_processes=4', flush=True)

        faults = FAULTS.findall(journal('--after-cursor', c0))
        if faults:
            raise AssertionError(f'new GPU faults: {faults}')
        print('TOTAL_NEW_GPU_FAULTS=0\nW23F_GPU_PASS', flush=True)


if __name__ == '__main__':
    unittest.main(verbosity=2)
