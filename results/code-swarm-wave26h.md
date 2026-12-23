# Wave-26H Report — Qwen4 `Q8_0_P` Dense Prefill Fast Path (**`UD-Q4_K_XL P4096 7,400.2 tok/s [1.107×]`**, **`P8192 7,293.5 tok/s [1.102×]`**, **`6×1 8K shared 1,422.3 tok/s / 66,666.4 PF`**, **`4×1 indep 404.4 tok/s / TTFT -6.7%`**, `6/6` Paired Quality `same=True`), & 9 Draft PRs Landed (`#599`, `#598`, `#556`, `#549`, `#545`, `#581`, `#551`, `#558`, `#548`)

- **Date:** 2026-12-22
- **Base Commit:** `0166071383` (Wave-26G)
- **Tracked Source, Test, CI & Result Files (strict 1-TU `qwen4_tu.o` rebuild: `7/8` TUs reused!):**
  - Track A (`qwen4_tu.o`): `arcane/src/models/qwen4_q8p_prefill_fast.hpp` (new), `arcane/src/models/qwen4_graph.hpp` (+75/-3 across 6 sites + `[P2]` `tp == 1 &&` guard in `q8p_prefill_ok()`)
  - Track B (host Python/CI/docs only — 15 files): `.github/workflows/repository-hygiene.yml`, `arcane/benchmarks/{bench_code_swarm,qualify_wide_tasks,test_bench_code_swarm,test_qualify_wide_tasks}.py`, `tools/{build-family-pages,test_build_family_pages}.py`, `models/{deepseek-coder-v2,glm-4-7,inkling-2-mini,ornith-1-5}.html`, `results/{code-swarm-baseline-wave25a,code-swarm-wave25f,code-swarm-wave25u}.md`, `suggestions/findings/sources.md`
  - Reports: `results/code-swarm-wave26h.{md,json}`
- **Final Static Unified Binary (`arcane/build/b70_engine` & `/home/steve/.local/bin/b70_engine`, plus `arcane_tokenizer`):**
  - SHA-256: `6b5c552bf9f094f7ff8d6d52e738800d54622156982087f180cdd18250d839a6` (`214 MiB`, `W26H_BUILD_SEC=803`, **`7/8` TUs reused**)
  - `.ze_info` vs W26G (`cd94b6a7...`): **`images=61 (+0) kernels=5085 (+5) spills=6 (+0, all pre-existing) private_kernels=21 (+0) thread_buffer_kernels=33 (+0) new_or_changed=[]`**
  - `CLEAN_LPG_SYNTAX_RC=0`: `intel_gpu_lnl_m -DB70_XE_LPG -fsyntax-only -Wall -Wextra -Werror` `rc=0`.
- **Independent Read-Only Audits (Gemini 4 Carbon Pro):**
  - Track A (`b6e691b5`): **`GO-WITH-FIXES`** (`0 P0 / 0 P1 / 1 P2`) — applied `[P2]` (`tp == 1 &&` in `q8p_prefill_ok()`) + `[P3]` `M >= 1` comment before building.
  - Track B (`56ad58a3`): **`GO`** (`0 P0 / 0 P1 / 0 P2`, 6 minor `[P3]`s).
- **Host Hygiene & Safety:**
  - `test_qualify_wide_tasks + test_bench_code_swarm`: **`37/37 OK`**; `tools.test_build_family_pages`: **`71/71 OK`** (`build-family-pages.py --check` 0 drift); `tools.test_repository_hygiene`: **`16/16 OK`**
  - `tools/analyze_arcane_tu_coupling.py --check`: **`0` violations**; `tools/check-doc-links.py`: **`0` new broken** across 299 docs; `LINT_DNR_OK`
  - `.github/workflows/repository-hygiene.yml`: **`YAML_OK`** (`hygiene: 151 steps / 150 named / dups=[]`; `windows-engine-pipe: 2/2 dups=[]`)
  - **Kernel Fault Audit:** **`TOTAL_NEW_GPU_FAULTS=0`** since `2026-12-22 18:37:16` (across build, Part 4A Card-0 verification/profiling, and all 4 Part 4B `4×1`/`6×1` live HTTP swarms).

---

## 1. Track A — Qwen4 `Q8_0_P` Dense Prefill Fast Path (`Claude Opus 5.6 high`, **19-for-19**, Card `4` `0000:a3:00.0`)

Replaces legacy `Q8_0_P` dense prefill projections at 6 single-card non-Lossless flat prefill sites (`gdn_qkv_gate`, `gdn_out`, `qsa_qkv`, `qsa_gate_out`, `shexp_gate_up`, `shexp_down`; `B70_QWEN4_Q8P_PREFILL_FAST=1`, default ON; `=0` restores legacy path):
- `min_m=64` (`N<4096`) / `128` (`N>=4096`), `K % 256 == 0`, `N % 64 == 0`, `tp == 1`, not Lossless/wide/tree/repacked.
- Decoded weights staged in SLM (faster than activation staging on large shapes); FP32 inputs use 1,024-row-sliced ESIMD `PackKernel` (NaN-preserving clamp `±65504`).
- Standalone Card-4 verification: `0` differing bits across **`338,182,144` values per driver** (NEO 26.44 & System L0), 5/5 kernels `GRF=128` / `0 B` spill/priv/scr/tb, `0` Card-4 faults.

### 1.1 Live Card-0 Parity, Paired Quality, Coherence & `PROF=0` ABBA (`restored=0`, NEO 26.44)
- **`0-ULP` Lossless Parity (`3/3 EXACT=True` vs W26G):** `q4g_spec0_ll` (`next=71093`, `77.55→77.52 ms`), `q4g_p4096_ll` (`next=18034`, `1,217.59→1,219.95 ms`), `xeb_df2_ll` (`next=71093`, `69.07→66.35 ms`).
- **Paired `UD-Q4_K_XL` Quality (`4K` & `8K` needle early/late + `tool_json`, `B70_HOST_CACHE_MB=0`, `gen_n=64`, `Q0` vs `Q1`):** **`6/6 PASS`, `6/6 same=True` (`1.093×–1.099×` faster!)**.
- **Coherence (`UD-Q4_K_XL P4096`):** `bal_q8` (`38/48`, `557.22 ms`), `bal_f16` (`41/48`, `556.12 ms`), `spd_q8` (`34/48`, `557.22 ms`) — all `bad=False`.
- **Wide `s32` Decode Non-Regression:** `q4g_s32_bal_q8` (`EXACT_ROWS=True`, `29.22→29.17 ms`), `xeb_s32_bal_q8` (`EXACT_ROWS=True`, `26.50→26.48 ms`).

| Test (`--dflash DBlaze-FT --spec 7`) | W26G Base ms | W26H `Q0` ms | **W26H `Q1` ms (`tok/s`)** | Speedup vs `Q0` / W26G |
|---|---:|---:|---:|---:|
| **`UD-Q4_K_XL P4096 Bal q8_0`** | `614.0` | `615.0` | **`557.2` (`7,351.2`)** | **`1.104×` / `1.102×`** |
| **`UD-Q4_K_XL P8192 Bal q8_0`** | `1,251.8` | `1,251.6` | **`1,132.1` (`7,235.8`)** | **`1.106×` / `1.106×`** |
| **`UD-Q4_K_XL P4096 Spd q8_0`** | `616.0` | `616.4` | **`559.5` (`7,321.5`)** | **`1.102×` / `1.101×`** |
| **`UD-Q4_K_XL P4096 Bal f16`** | `612.7` | `612.8` | **`553.5` (`7,400.2`)** | **`1.107×` / `1.107×`** |
| **`UD-Q4_K_XL P8192 Bal f16`** | `1,237.7` | `1,233.8` | **`1,123.2` (`7,293.5`)** | **`1.099×` / `1.102×`** |
| **`XeBit4 P4096 Bal q8_0`** | `475.1` | `481.7` | **`474.7` (`8,628.8`)** | `1.015×` / `1.001×` (non-reg) |

### 1.2 Live `[B70_PROF:prefill]` (`UD-Q4_K_XL P4096 Bal q8_0`, `2,048` tok/step, `Q0 → Q1`)
- **`wall`:** **`295.331 → 268.409 ms/step` (`-26.922 ms`, `1.100×`)**
  - `gdn_qkv_gate`: `41.007 → 26.573 ms` (**`1.543×`**, `30.0` lnch, `19.6 → 30.2 GB/s`)
  - `gdn_out`: `16.364 → 10.788 ms` (**`1.517×`**, `60 → 120` lnch, `16.3 → 24.8 GB/s`)
  - `qsa_qkv`: `10.781 → 6.884 ms` (**`1.566×`**, `40 → 30` lnch, `18.6 → 29.1 GB/s`)
  - `qsa_gate_out`: `7.271 → 5.382 ms` (**`1.351×`**, `30 → 50` lnch, `150.7 → 203.6 GB/s`)
  - `shexp_gate_up`: `5.117 → 3.523 ms` (**`1.452×`**, `80.0` lnch, `115.8 → 168.2 GB/s`)
  - `shexp_down`: `3.126 → 2.541 ms` (**`1.230×`**, `80 → 160` lnch, `14.3 → 17.5 GB/s`)
- **Top Remaining `UD-Q4_K_XL` Buckets (`268.4 ms/step`):** `moe_gate_up` (`42.63 ms`, `15.9%`), `moe_down` (`28.86 ms`, `10.8%`), `gdn_qkv_gate` (`26.57 ms`, `9.9%`), `hc_combine` (`26.38 ms`, `9.8%`, `557.2 GB/s`), `qsa_attn` (`22.35 ms`, `8.3%`, `1,533.4 GB/s`), `hc_up` (`14.84 ms`, `5.5%`), `gdn_step` (`12.60 ms`, `4.7%`), `gdn_conv1d` (`11.79 ms`, `4.4%`), `gdn_out` (`10.79 ms`, `4.0%`).

---

## 2. Live `8K` HTTP `UD-Q4_K_XL` Code-Swarm Showcase (`run_neo2644.sh`, `slots=32`, `bal`, `q8_0`, `B70_HOST_CACHE_MB=256`, **`err=0, faults=0`**)

| Model / Topo | Workload (`ctx`) | Prompt | C | N | Out tok/s | Steady tok/s | Prefill tok/s | Hit % | Completed req/min | TTFT p50/p95 ms | ITL p50/p95 ms | Peak VRAM/card |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`UD-Q4_K_XL 4×1`** | `shared_prefix` (`10240`) | `6244` | 64 | 64/64 | `954.2`* | `1,208.6` | `38,057.7` | `68.1%` | `223.7` | **`6,042` (`-9.7%` vs W26G)** / `9,009` | `26.4 / 88.3` | `27.041 GiB` |
| **`UD-Q4_K_XL 4×1`** | `independent` (`12288`) | `7569` | 32 | 32/32 | **`404.4`** (`+2.0%` vs W26G) | `735.9` | **`16,741.5`** (`+2.9%` vs W26G) | `0.0%` | **`94.8`** | **`11,957` (`-6.7%`)** / **`13,828`** | `22.7 / 25.4` | `26.104 GiB` |
| **`UD-Q4_K_XL 6×1`** | `shared_prefix` (`10240`) | `7301` | 96 | 96/96 | **`1,422.3`** | `1,762.5` | **`66,666.4`** | `72.7%` | **`333.4`** | `6,219 / 8,851` | `27.2 / 115.5` | `27.046 GiB` |
| **`UD-Q4_K_XL 6×1`** | `independent` (`12288`) | `7617` | 48 | 48/48 | **`601.0`** | `1,106.7` | **`24,938.9`** | `0.0%` | **`140.8`** | `12,600 / 13,930` | `22.9 / 24.2` | `26.075 GiB` |

*\*`4×1 shared_prefix`: `prime_ttft` improved `1,372.3 → 1,345.9 ms` (`prime_ok=True`) and `TTFT p50` dropped `-650 ms` (`6,692 → 6,042 ms`, `-9.7%`); `wall_s` shifted `16.16 → 17.17 s` due to replica-2 chunk-interleaving tail (`wide_chunk_steps` `70 → 94`, `384` wide steps vs max `374` in W26G).*

---

## 3. Track B — 9 Open Draft PRs Synthesized (`Kimi K3.2 Flash high`, `omp/19.8.10`, **`1m 14s`**, Host Python/CI/Docs ONLY)

- **`#599`** (`.github/workflows/repository-hygiene.yml` — serving test deps timeout `5 → 15 min`)
- **`#598`** (`qualify_wide_tasks.py` / `test_qualify_wide_tasks.py` — 33-token Ring9 completeness checks reconciled with W26F)
- **`#549` & `#545`** (`bench_code_swarm.py` / `test_bench_code_swarm.py` / `code-swarm-baseline-wave25a.md` — `prime_ok` / `(prime failed)` and `Completed requests/min` header)
- **`#556`** (`tools/build-family-pages.py` + tests + 4 HTML pages — pinned wave evidence revision `a795b19f...`)
- **`#581` & `#551`** (`suggestions/findings/sources.md` — Dec 22 leads & EPYC port experiment outcomes)
- **`#558` & `#548`** (`results/code-swarm-wave25u.md` & `results/code-swarm-wave25f.md` — clarified L0 scaling and matched/unmatched baselines)
