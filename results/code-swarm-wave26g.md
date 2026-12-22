# Wave-26G Report — Qwen4 Full-Chain FP16-`Xn` + SLM-Shared HC Prefill (**`XeBit4 P4096 8,658.4 tok/s [1.121× vs W26F / 2.129× vs W26D]`**, **`P8192 8,494.8 tok/s [2.515× vs W26D]`**, **`UD-Q4_K_XL P4096 6,689.4 tok/s [1.096×]`**, **`6×1 8K shared 1,450.7 tok/s / 66,931.1 PF`**, **`4×1 Q4G shared 1,014.0 tok/s [broke 1K!]`**), 8 Draft PRs Landed (`#597`, `#596`, `#562`, `#561`, `#560`, `#559`, `#557`, `#552`), & Issue `#595` Qualified (`88` scored, `0` `new_only_fail`)

- **Date:** 2026-12-22
- **Base Commit:** `de49d51654` (Wave-26F)
- **Tracked Source, Test, CI & Result Files (strict 1-TU `qwen4_tu.o` rebuild: `7/8` TUs reused!):**
  - Track A (`qwen4_tu.o`): `arcane/src/models/qwen4_hc_prefill_fast.hpp` (new), `arcane/src/models/qwen4_graph.hpp` (`hc_prefill_fast()` predicate, explicit `xn_is_fp16 = false`, 2 audit guards)
  - Track B (host Python/CI/CPU-test only): `.github/workflows/repository-hygiene.yml`, `arcane/scripts/partition_pack_images.py` (`100755`), `arcane/tests/test_pack_partition_cache.py` (new), `arcane/serve/universal_server.py`, `arcane/serve/test_universal_server.py`, `arcane/serve/test_wave15l_serving.py`, `arcane/serve/test_windows_pipe_serving.py`, `arcane/tests/test_dsv41_w25x_ep_spin_cpu.cpp`, `tools/analyze_arcane_tu_coupling.py`, `tools/test_analyze_arcane_tu_coupling.py`
  - Reports: `results/code-swarm-wave26g.{md,json}`, `results/w26g-issue595-sparse-qsa-qual.json`
- **Final Static Unified Binary (`arcane/build/b70_engine` & `/home/steve/.local/bin/b70_engine`):**
  - SHA-256: `cd94b6a7c67e81547d9f61e9b4a261dfc55eacadfc3f2b145bb9753b345e36b8` (`214 MiB`, `W26G_BUILD_SEC=804`, **`7/8` TUs reused**)
  - `.ze_info` vs W26F (`e1debff4...`): **`images=61 (+0) kernels=5080 (+12) spills=6 (+0, all pre-existing) private_kernels=21 (+0) thread_buffer_kernels=33 (+0) new_or_changed=[]`**
  - `CLEAN_LPG_SYNTAX_RC=0`: `intel_gpu_lnl_m -DB70_XE_LPG -fsyntax-only -Wall -Wextra -Werror` `rc=0` (with `-Wno-unused-command-line-argument -Wno-unused-parameter` for pre-existing `xe2_ops.hpp:2682`).
- **Independent Read-Only Audits (Gemini 4 Carbon Pro):**
  - Track A (`14229913`): **`GO`** (`0 P0 / 0 P1`, 1 minor `[P2]` env toggle `B70_XEBIT4_FUSE_HC_UP_PREFILL`, 4 `[P3]`s) — applied both 1-line guards in `qwen4_graph.hpp` (`xebit4_hc_up_fwht_prefill_enabled()` and `emit_cur_fp16 && !cfg.is_xebit4_hf`).
  - Track B (`a1a43f29`): **`GO`** (`0 P0 / 0 P1`, 1 runner-note `[P2]`, 5 `[P3]`s) — applied 3 `[P3]` hardening edits (strict ASCII digits + negative-ID `"outside vocabulary"` message preserved in `TokHelper.encode`, guarded stderr print in `_PipeReaders.close()`, safe `for group in self.readers:` cleanup in `test_windows_pipe_serving.py`).
- **Host Hygiene & Safety:**
  - `arcane/serve/` full discovery: **`603/603 OK (skipped=5)`**; `VocabularyHandshakeTest`: **`7/7 OK`**; `test_windows_pipe_serving` + `test_single_slot_stall_565`: **`33/33 OK (skipped=5)`** (`_PipeWriter` `#572` byte-identical to HEAD)
  - `tools/analyze_arcane_tu_coupling.py --check`: **`0` violations**; `test_analyze_arcane_tu_coupling.py`: **`22/22 OK`**; `test_pack_partition_cache.py`: **`OK`**; `tools.test_repository_hygiene`: **`16/16 OK`**; `LINT_DNR_OK`
  - `.github/workflows/repository-hygiene.yml`: **`YAML_OK`** (`hygiene: 151 steps, dups=[]`; `windows-engine-pipe: 2 steps, dups=[]`; Wave-26E & Wave-26F steps preserved)
  - Local `g++ -fsanitize=address,undefined` CPU tests: `test_dsv41_w25x_ep_spin_cpu` PASS, pack ABI PASS (`134` checks), Engram PASS (`3` PASS + intentional external MXFP8 skip), W25P PASS.
  - **Kernel Fault Audit:** **`TOTAL_NEW_GPU_FAULTS_IN_RUNS=0`** across all active Wave-26G runs (1 single `18:08:29` `guc_id=18` CCS reset on `0000:03:00.0` was triggered by `pkill -9` on orphaned PID `2364302` left over from canceling the first Part 4B script attempt; zero faults during Part 4A, active Part 4B, or Part 4C).

---

## 1. Track A — Qwen4 Full-Chain FP16-`Xn` + SLM-Shared HC Prefill (`Claude Opus 5.6 high`, **18-for-18**, Card `4` `0000:a3:00.0`)

Replaces `HcPostCombineAndNorm2048Kernel` + `launch_hc_down_inject_silu_xmx` + `hc_up` for single-card non-Lossless flat prefill at `M >= 192` (`B70_QWEN4_HC_PREFILL_FAST=1`, default ON; `=0` restores Wave-26F path):
- Keeps `Xn` FP16-only inside existing `rk.d_hc_xn` (`-5.12 GB/step` combine write, `-2.56 GB/step` up read).
- Single-launch (`ks=1`, zero `dKS`, zero reduce launch) SLM-shared `HcDownInjectSlmFp16Kernel` with row-count-tuned tiles (`>1024: <8,1,2,128>`, `>512: <4,1,3,256>`, `>256: <2,2,4,256>`, else `<1,1,3,256>`).
- `HcUpPreMeanFp16XnKernel<FWHT>` reads `P_lo_fp16` from `rk.d_hc_lo` (freeing `dP` for `CurP16` with zero `q.memcpy` relocation on `UD-Q4_K_XL`!).
- All 12 new kernels: `GRF=128`, `0 B` spill/priv/scr/thread-buffer. NaN preserved in `to_half` & `HcNormFp16Base`.

### 1.1 Live Card-0 Parity, Coherence & `PROF=0` ABBA (`restored=0`, NEO 26.44)
- **`0-ULP` Lossless Parity (`3/3 EXACT=True` vs W26F):** `xeb_df2_ll` (`next=71093`), `xeb_p4096_ll` (`next=18034`, fast flags forced ON), `q4g_spec0_ll` (`next=71093`).
- **Coherence:** `xeb_p4096_bal_q8` (`39/48`), `xeb_p4096_spd_q8` (`39/48`), `q4g_p4096_bal_q8` (`38/48`), `q4g_p4096_bal_f16` (`41/48`) all `bad=False`; `xeb_p4096_bal_f16` emitted clean natural EOS `'strings and unit tests.<|im_end|>'` (`6/6` uniq).
- **Wide `s32` Decode Non-Regression:** `xeb_s32_bal_q8` (`EXACT_ROWS=True`, `26.37→26.44 ms`), `q4g_s32_bal_q8` (`EXACT_ROWS=True`, `29.07→29.16 ms`).

| Test (`--dflash DBlaze-FT --spec 7`) | W26F Base ms | W26G `H0` ms | **W26G `H1` ms (`tok/s`)** | Speedup vs `H0` / W26F |
|---|---:|---:|---:|---:|
| **`XeBit4 P4096 Bal q8_0`** | `530.4` | `527.7` | **`473.1` (`8,658.4`)** | **`1.115×` / `1.121×`** (`2.129×` vs W26D!) |
| **`XeBit4 P8192 Bal q8_0`** | `1,078.5` | `1,077.1` | **`964.4` (`8,494.8`)** | **`1.117×` / `1.118×`** (`2.515×` vs W26D!) |
| **`XeBit4 P4096 Spd q8_0`** | `528.2` | `528.8` | **`473.2` (`8,655.5`)** | **`1.118×` / `1.116×`** |
| **`XeBit4 P4096 Bal f16`** | `540.9` | `532.4` | **`472.4` (`8,670.3`)** | **`1.127×` / `1.145×`** |
| **`UD-Q4_K_XL P4096 Bal q8_0`** | `671.0` | `668.1` | **`612.3` (`6,689.4`)** | **`1.091×` / `1.096×`** |
| **`UD-Q4_K_XL P8192 Bal q8_0`** | `1,359.9` | `1,358.1` | **`1,249.9` (`6,554.4`)** | **`1.087×` / `1.088×`** |
| **`UD-Q4_K_XL P4096 Bal f16`** | `670.1` | `669.8` | **`612.7` (`6,685.3`)** | **`1.093×` / `1.094×`** |

### 1.2 Live `[B70_PROF:prefill]` (`P4096 Bal q8_0`, `2,048` tok/step, `H0 → H1`)
- **`XeBit4`:** `wall` **`256.843 → 230.501 ms/step` (`-26.34 ms`, `1.114×`, `1,541.5 → 1,459.5 lnch [-82]`)**
  - `hc_combine`: `→ 26.621 ms` (`552.1 GB/s`)
  - `hc_down_inject`: `24.446 → 10.885 ms` (**`2.246×`**, `162.5 → 80.5 lnch`, `7.5 → 263.3 GB/s`)
  - `hc_up`: `18.560 → 13.651 ms` (**`1.360×`**)
- **`UD-Q4_K_XL`:** `wall` **`324.212 → 295.479 ms/step` (`-28.73 ms`, `1.097×`, `1,511.5 → 1,349.5 lnch [-162]`)**
  - `hc_combine`: `35.790 → 25.999 ms` (`565.3 GB/s`)
  - `hc_down_inject`: `25.078 → 10.910 ms` (**`2.299×`**, `162.5 → 80.5 lnch`, `7.3 → 262.7 GB/s`)
  - `hc_up`: `21.222 → 14.915 ms` (**`1.423×`**, `160.5 → 80.5 lnch` — eliminated 80 `memcpy` launches)
- **Top Wave-26H Prefill Targets:**
  - `UD-Q4_K_XL`: **`gdn_qkv_gate` (`41.27 ms`, `13.97%`!) + `gdn_out` (`16.40 ms`, `5.55%`) + `qsa_qkv` (`10.86 ms`) = `68.5 ms/step`**
  - `XeBit4`: `moe_gate_up` (`29.65 ms`) + `hc_combine` (`26.62 ms`) + `moe_down` (`23.43 ms`) + `qsa_attn` (`21.78 ms`) + `gdn_qkv_gate` (`18.17 ms`)

---

## 2. Issue `#595` Sparse QSA `4K–32K` Quality Qualification (`results/w26g-issue595-sparse-qsa-qual.json`)

- Same Wave-26G binary, fixed MoE/HC fast paths (`=1`), `--spec 0`, `temp=0`, `B70_HOST_CACHE_MB=0` (`restored=0`), fresh process per arm across `Q8_0` (`4K–32K`) and `F16` (`4K–16K` + bonus `XeBit4 Bal F16 32K`, `ctx=32000`):
  - **Lossless Exclusion:** `needle_early EXACT=True`, `bound_2085 EXACT=True`.
  - **Sparse Dispatch Proof (`B70_PROF=1`, `4K`):** `Q8_0 qsa_attn 141.086 → 15.722 ms (8.97×)`, `F16 qsa_attn 87.772 → 11.968 ms (7.33×)`.
  - **Outcome:** **`total_scored=88`, `both_pass=84`, `legacy_only_fail=0`, `new_only_fail=0`, `both_fail=4`, `unqualified=[]`**, **`SAME_SHA=89/106` (`84.0%`)**.
  - All 4 `both_fail` were the `32K tool_json` prompt where both arms retrieved `[API_SPEC]` verbatim (`Service "metrics-gw" runs on port 9418 with mode "strict" and retries 3.`) and truncated mid-JSON (`{"servic`) at the 48-token cap.
  - **Speedups:** `Q8_0` **`1.57–2.31×`** (`32K XeBit4 Spd 9,652 → 4,187 ms`, `7,504 tok/s`); `F16` **`1.31–1.72×`** (`32K XeBit4 Bal F16 7,209 → 4,241 ms`, `7,409 tok/s`).

---

## 3. Live `8K` HTTP Code-Swarm Showcase (`run_neo2644.sh`, `slots=32`, `bal`, `q8_0`, `B70_HOST_CACHE_MB=256`, **`err=0, faults=0`**)

| Model / Topo | Workload (`ctx`) | Prompt | C | N | Out tok/s | Steady tok/s | Prefill tok/s | Hit % | Tasks/min | TTFT p50/p95 ms | ITL p50/p95 ms | Peak VRAM/card |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`XeBit4 6×1`** | `shared_prefix` (`10240`) | `7301` | 96 | 96/96 | **`1,450.7`** | `1,779.6` | **`66,931.1`** | `71.8%` | **`340.0`** | `5,783 / 8,774` | `25.6 / 112.8` | `23.298 GiB` |
| **`XeBit4 6×1`** | `independent` (`12288`) | `7615` | 48 | 48/48 | **`683.2`** (`+4.2%` vs W26F / `+15.0%` vs W26E) | `1,267.7` | **`29,533.7`** (`+5.7%` vs W26F / `+23.0%` vs W26E) | `0.0%` | **`160.1`** | `10,825 / 12,203` | `22.3 / 24.0` | `22.317 GiB` |
| **`UD-Q4_K_XL 4×1`** | `shared_prefix` (`10240`) | `6244` | 64 | 64/64 | **`1,014.0`** (broke 1K! `+5.3%` vs W26E) | `1,377.0` | **`41,491.5`** (`+8.3%` vs W26E) | `68.1%` | **`237.7`** | `6,692 / 8,390` | `26.4 / 84.8` | `27.041 GiB` |
| **`UD-Q4_K_XL 4×1`** | `independent` (`12288`) | `7565` | 32 | 32/32 | **`396.6`** | `755.7` | **`16,262.4`** | `0.0%` | **`92.9`** | `12,816 / 14,647` | `22.8 / 25.9` | `26.104 GiB` |

---

## 4. Track B — 8 Open Draft PRs Synthesized (`Kimi K3.2 Flash high`, `omp/19.8.10`, **`3m 33s`**, Host Python/CI/CPU-Test ONLY)

- **`#597`** (`TokHelper.encode` strict validation + `test_wave15l_serving.py` mock fix + P3 ASCII-digit/negative-ID preservation)
- **`#596`** (`_PipeReaders` bounded retirement with private `os.dup` fd; `_PipeWriter` `#572` byte-identical + P3 guarded stderr log)
- **`#562`** (`partition_pack_images.py` `B70_REUSE_OBJ=1` cache discipline + `test_pack_partition_cache.py` + CI step)
- **`#560`** (`analyze_arcane_tu_coupling.py` pack adapter boundary rule + tests)
- **`#561`, `#559`, `#557`, `#552`** (4 existing host CPU regressions verified locally under ASan/UBSan and registered in `.github/workflows/repository-hygiene.yml`)
