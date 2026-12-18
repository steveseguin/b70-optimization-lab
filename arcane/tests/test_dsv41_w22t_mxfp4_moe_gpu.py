#!/usr/bin/env python3
"""Wave-22T Track C standalone grouped MXFP4 routed-MoE Card-5 gate."""
import os,re,shutil,subprocess,sys,tempfile,time,unittest,concurrent.futures
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from arcane_include import include_flags
SOURCE=Path(__file__).resolve().with_suffix('.cpp')
ICPX=shutil.which('icpx') or '/opt/intel/oneapi/compiler/latest/bin/icpx'
SCRATCH=Path('/mnt/fast-ai/tmp/w22t_c' if os.access('/mnt/fast-ai/tmp',os.W_OK) else '/tmp/w22t_c')
NEO=Path('/mnt/fast-ai/neo-26.44/root')
FLAGS=['-std=c++20','-O2','-Wall','-Wextra','-Werror','-Wno-null-character',*include_flags()]
SYCL=['-fsycl','-fsycl-device-code-split=per_source','-Wno-overriding-option','-fp-model=precise','-ffp-contract=off','-foffload-fp32-prec-div','-foffload-fp32-prec-sqrt']
AOT=['-fsycl-targets=spir64_gen','-Wno-unused-command-line-argument','-Xs','-device bmg-g31']
FAULTS=re.compile(r'Fault response|CAT error|engine reset|exec queue reset|GPU HANG|(?:dev)?coredump(?! has been deleted)|job timed out|timed out job|job timeout',re.I)
GPU='--gpu' in sys.argv
if GPU:sys.argv.remove('--gpu')
if '--check' in sys.argv:sys.argv.remove('--check')
def run(cmd,env=None,cwd=None,timeout=900):
    p=subprocess.run([str(x) for x in cmd],env=env,cwd=cwd,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=timeout)
    print(p.stdout,end='',flush=True);p.check_returncode();return p.stdout
def env_for(d,card=False):
    env=dict(os.environ,TMPDIR=str(d));env.pop('ONEAPI_DEVICE_SELECTOR',None)
    if card:
        comp=Path(ICPX).resolve().parents[1]
        libs=[str(NEO/'usr/lib/x86_64-linux-gnu'),str(NEO/'usr/local/lib'),str(comp/'lib'),str(comp.parents[1]/'umf/latest/lib')]
        if env.get('LD_LIBRARY_PATH'):libs.append(env['LD_LIBRARY_PATH'])
        env.update(ZE_AFFINITY_MASK='5',ONEAPI_DEVICE_SELECTOR='level_zero:0',ZE_ENABLE_PCI_ID_DEVICE_ORDER='1',
            SYCL_UR_USE_LEVEL_ZERO_V2='1',UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD='1',
            ZE_ENABLE_ALT_DRIVERS=str(NEO/'usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1'),B70_PROF='0',LD_LIBRARY_PATH=os.pathsep.join(libs))
    return env
def journal(*args):
    p=subprocess.run(['journalctl','-k','--no-pager',*args],text=True,capture_output=True,timeout=60)
    if p.returncode:raise AssertionError(p.stderr)
    return p.stdout
def cursor():return journal('-n','1','--show-cursor').partition('-- cursor: ')[2].strip()
def audit(exe):
    data=Path(exe).read_bytes();seen=[]
    for block in re.split(rb'\n  - name:\s*',data)[1:]:
        name=block.split(b'\n',1)[0].decode('ascii','replace').strip()
        if 'dsv41_mxfp4_moe' not in name:continue
        info=block.split(b'\0',1)[0]
        if b'\n    execution_env:' not in info:continue
        vals={k.decode():int(v) for k,v in re.findall(rb'\b((?:spill|private|scratch)\w*?_size|slm_size|grf_count):\s*(\d+)',info)}
        bad=[f'{k}={v}' for k,v in vals.items() if (k=='grf_count' and v!=128) or (k=='slm_size' and v>32768) or (k not in ('grf_count','slm_size') and v)]
        if vals.get('grf_count')!=128:bad.append('missing_grf128')
        if b'per_thread_memory_buffers:' in info:bad.append('per_thread_memory_buffers')
        if bad:raise AssertionError(f'{name}: {bad}')
        seen.append(name)
    if len(seen)<4:raise AssertionError(f'only {len(seen)} new kernels in ze_info')
    print(f'ZEINFO_PASS kernels={len(seen)} grf=128 spill=0 private=0 scratch=0 ptmb=0 slm<=32768',flush=True)
class W22T(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True,exist_ok=True);tmp=tempfile.TemporaryDirectory(prefix='run-',dir=SCRATCH);self.addCleanup(tmp.cleanup);self.root=Path(tmp.name)
    def test_check(self):
        env=env_for(self.root);host=self.root/'host';asan=self.root/'asan'
        jobs={'host-O2':['g++',*FLAGS,'-ffp-contract=off','-DB70_SHARED_HOST_ONLY=1',SOURCE,'-o',host],
              'host-asan-ubsan':['g++',*FLAGS,'-O1','-g','-fsanitize=address,undefined','-fno-sanitize-recover=all','-DB70_SHARED_HOST_ONLY=1',SOURCE,'-o',asan]}
        if Path(ICPX).is_file():
            jobs['BMG-G31']=[ICPX,*FLAGS,*SYCL,*AOT,'-fsyntax-only',SOURCE]
            jobs['Xe-LPG']=[ICPX,*FLAGS,*SYCL,'-fsycl-targets=spir64_gen','-Wno-unused-command-line-argument','-Xs','-device mtl-u','-DB70_XE_LPG=1','-fsyntax-only',SOURCE]
        else:
            print('SKIPPED icpx syntax checks (oneAPI unavailable)',flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            fs={n:pool.submit(run,c,env,self.root,timeout=300) for n,c in jobs.items()}
            for n,f in fs.items():f.result();print('OFFLINE_PASS',n,flush=True)
        asan_env=dict(env,ASAN_OPTIONS='detect_leaks=1:abort_on_error=1')
        run([host],env,self.root,timeout=60);run([asan],asan_env,self.root,timeout=60);print('W22T_CHECK_PASS',flush=True)
    @unittest.skipUnless(GPU,'SKIPPED Card-5 GPU gate (use --gpu)')
    def test_gpu(self):
        if subprocess.run(['pgrep','-x','b70_engine'],capture_output=True).returncode==0:raise AssertionError('b70_engine running')
        exe=SCRATCH/'w22t_c_aot';c0=cursor();run([ICPX,*FLAGS,*SYCL,*AOT,SOURCE,'-o',exe],env_for(SCRATCH),SCRATCH,timeout=300)
        audit(exe);env=env_for(SCRATCH,True);out=run([exe],env,SCRATCH,timeout=60)
        if 'GPU_PASS' not in out or out.count('memcmp=0')<11:raise AssertionError('incomplete parity gate')
        for m in (1,6,64,256):
            arms=[]
            for mode in ('lossless','balanced','balanced','lossless'):
                text=run([exe,'--bench',str(m),mode],env,SCRATCH,timeout=60)
                us=float(re.search(r'us=([\d.]+)',text).group(1));arms.append((mode,us))
            l=(arms[0][1]+arms[3][1])/2;b=(arms[1][1]+arms[2][1])/2
            print(f'ABBA M={m} lossless_us={l:.3f} balanced_us={b:.3f} balanced_speedup={l/b:.4f}x',flush=True)
        faults=FAULTS.findall(journal('--after-cursor',c0))
        if faults:raise AssertionError(f'new GPU faults: {faults}')
        print('TOTAL_NEW_GPU_FAULTS=0\nW22T_GPU_PASS',flush=True)
if __name__=='__main__':unittest.main(verbosity=2)
