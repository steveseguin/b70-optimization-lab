# Wave-29M — DeepSeek-V4.1-Flash-1214 Direct `FP16` `wq_b + RoPE → MLA` Handoff + Dead `out_sx` Skip (`B70_DSV41_MLA_Q_HF=1`, `0` New `HostCacheKey` Bits)

- **Date (UTC):** 2026-12-26
- **Binary SHA-256:** `bb80167470c884553c18990896b54c8614c0e7f7904b93f96ca504ebb722a83c` (`242 MiB`, baseline W29L `d2e9db9e87787080b9eedf5c1aca864883c2b40ceaa1885067b73289ab052165`, backup `/tmp/w29l_b70_engine.bak`)
- **Build:** `mla_moe_tu.o` + rebased `muse_tu.o` (`6/8` reused), `images=63`, `kernels=5735 (+23)`, `spills=6`, `priv=21`, `tb=33`, **`new_or_changed=[]`**, **`W29M_HALF_KERNELS_CHECKED=46 BAD=0`** (all `grf=128, spill=0, priv=0, sc=0`)
- **Syntax:** `BMG rc=0` (`80s`, `0` warnings), `XELPG rc=0` (`56s`, `0` warnings)
- **Flag:** `B70_DSV41_MLA_Q_HF=1` (Balanced/Speed only, `0` in Lossless, exact-`"0"` disables, **`0` new `HostCacheKey` bits** [next free: **`24`**], `0 B` extra VRAM)
- **Parity / Coherence / Faults:** **`10/10` exact `0-ULP` parity** (`4/4` Lossless + `6/6` Balanced across ALL 4 arms), `ll_banner_mla_q_hf_zero=True`, `bal_banner_ok=True`, **`0` WARN** across all logs, **`C=20` coherence `20/20 OK`**, **`165.98 GiB` LL / `166.21 GiB` Bal / `161.66 GiB` s32 `spec=none` (`0 B` extra)**, **`TOTAL_NEW_GPU_FAULTS=0`**.
- **Decision:** **KEEP `B70_DSV41_MLA_Q_HF=1` default-ON** — clean, bit-exact `0-ULP` step-up across EVERY prefill & `s32` swarm workload (`+1.81%..+2.37%` `slots=1` prefill, **`-118.4 ms` `s32 shared`**, **`-564.1 ms` `s32 independent`**!). This closes out single-kernel `P2K–P8K` prefill micro-fusions; next waves pivot strictly to the **Tier 1–5 High-ROI Roadmap**.

## Shipped Design (`deepseek41_{q8p_int8_fast,q6k5k_int8_fast,mla_int8_fast,graph}.hpp`)

- Direct **FP16** `wq_b + RoPE → MLA` handoff (`q_hf`) across all 40 layers at `M=512` & `M=32`, eliminating dead `q_lo` materialization (`-2.56 GiB`/chunk at `M=512`, `-4 MiB/layer` at `M=32`).
- `0-ULP` skip of dead `out_sx` writes in `RaggedH64Kernel` (`-80 MiB`/chunk).
- Card-4 cold-DRAM ABBA (`wq_b + RoPE + MLA`, ALL widths & both formats WIN):
  - `Q8_0_P`: `M=17..32` **`1.020–1.025×`** (`MLA 1.035–1.051×`), `M=256` **`1.122×`** (`MLA 1.141×`), `M=384` **`1.104×`** (`MLA 1.132×`), **`M=512` `1.100×` (`1,732.5→1,575.5 µs`, `MLA 1,200.9→1,052.6 µs = 1.141×`)**
  - `Q6_K`: `M=17..32` **`1.015–1.021×`** (`MLA 1.032–1.050×`), `M=256` **`1.119×`** (`MLA 1.141×`), `M=384` **`1.099×`** (`MLA 1.130×`), **`M=512` `1.099×` (`1,743.6→1,586.9 µs`, `MLA 1,196.7→1,051.7 µs = 1.138×`)**
- Card-4 gate (`qhf3`): **`OK mla_q_hf: 340 cases, 0 failed`**, `.ze_info` `339/339` `spills=0, priv=0, tb=0`.

## Dual Audits + Periodic Astra 6.3 `xhigh` Cumulative Sweep (`W29J..W29M`)

- **Gemini 4 Carbon Pro (`c2890c59`):** **`GO`** (`0 P0 / 0 P1 / 2 P2`).
- **Codex Astra 6.3 `xhigh` Cumulative `W29J..W29L`:** **`GO`** (`0 P0 / 0 P1 / 3 P2` — zero cross-wave barrier, pinned-memory drain, scratch-lifetime, arithmetic-order, or cache-bit regressions). Inherited P2 hardening backlog:
  - `dsv41_ep.hpp:2061–2064`: keep `size_t` for Vec8 subgroup index.
  - `dsv41_ep.hpp:2180–2186`: add `require(h < size_t(n_slots))` on inline maps.
  - `deepseek41_graph.hpp:4913–4923`: require an eligible owner with all five outbound edges before enabling bit 23 / banner.
- **Codex Astra 6.3 `xhigh` Wave-29M:** initial `FIX-FIRST` (`0 P0 / 1 P1 / 4 P2`) — **all 5 fixed & re-verified (`qhf3` `340/340` `0-ULP`, `zeinfo_qhf3` `339/339` clean, `BMG/XELPG 0w`)**:
  - P1 `deepseek41_mla_int8_fast.hpp:1304`: moved FP32 `q_m` pointer arithmetic inside `else` of `if constexpr (Q_HF)`.
  - P2 `deepseek41_mla_int8_fast.hpp:1595`: moved `check_wide_q_hf()` before slot offset loop.
  - P2 `deepseek41_graph.hpp:1603,4261,4766`: cached `mla_local_mem_128k_` across all ranks at init (no throwing `get_info()` in `noexcept`).
  - P2 `deepseek41_q8p_int8_fast.hpp:961`: span-checked `io_ok(..., 2)` in `try_wqb_rope`.
  - P2 `test_w29m_dsv41_mla_qhf_gpu.cpp:235`: added `Q6_K v2=0` regular+prequant (`special=0/1`) + overlap rejection.

## Live `6× B70 EP=6` `slots=1` ABBA (`10/10` Exact `0-ULP`)

| Metric | `off (mla_q_hf=0)` ABBA | `on (mla_q_hf=1)` ABBA | Delta (`on` vs `off`) |
|---|---:|---:|---:|
| Lossless `canon_mean` / `P2048` | `67.82` / `337.97` (`6059.8 ms`) | `67.72` / `337.46` (`6069.0 ms`) | neutral (`mla_q_hf=0`) |
| Balanced `canon_mean` | `100.48` | `100.44` | `-0.04%` (flat) |
| **Balanced `P2048`** | `1,887.40` (`1085.09 ms`) | **`1,921.48` (`1065.85 ms`, peak `1,922.65` ATH!)** | **`+1.81%` (`-19.24 ms`)** |
| **Balanced `P4096`** | `2,039.51` (`2008.33 ms`) | **`2,087.81` (`1961.86 ms`, peak `2,089.20` ATH!)** | **`+2.37%` (`-46.47 ms`)** |
| **Balanced `P8192`** | `2,335.98` (`3506.89 ms`) | **`2,385.24` (`3434.46 ms`, peak `2,385.89` ATH!)** | **`+2.11%` (`-72.43 ms`)** |
| **`ep_prof_P4096`** | `1,916.75` (`2136.95 ms`, `d2h 1.264s`) | **`1,961.13` (`2088.59 ms`, `d2h 1.220s`)** | **`+2.32%` (`-48.36 ms`, `d2h -44 ms`)** |

## Live `6× B70 EP=6` `1×6 s32` Code-Swarm ABBA (`C=32`, `32/32 OK`, `0` err)

| Workload | Arm | Wall (s) | Out | Steady | PF | RPM | TTFT p50/p95 (ms) | ITL p50/p95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `shared_prefix` | `off` avg (`a,a2`) | `17.8781` | `448.43` | `469.83` | `7,122.94` | `107.40` | `3539.5/6100.9` | `45.56/176.24` |
| **`shared_prefix`** | **`on` avg (`b1,b2`)** | **`17.7597 (-118.4 ms)`** | **`450.83`** | **`472.44`** | **`7,178.68` (pk `7,227.0` ATH!)** | **`108.11` (pk `108.15` ATH!)** | **`3519.3/6058.6`** | **`45.32/174.10` ATH!** |
| `independent` | `off` | `46.5354` | `176.04` | `285.31` | `1,656.73` | `41.26` | `32010.6/34660.6` | `46.01/187.01` |
| **`independent`** | **`on`** | **`45.9713 (-564.1 ms)`** | **`178.20`** | **`288.42`** | **`1,681.70` (`+1.51%`)** | **`41.77`** | **`31516.2/34145.9` (`-494/-515`)** | **`45.77/186.21`** |

## `BLOCK_PROFILE=1` (`shared_prefix C=32`, `355` chunks, `17,082` tok)

| Metric | W29L (`17,222` tok) | W29M (`17,082` tok) | Delta |
|---|---:|---:|---:|
| **`qkv_proj_s`** | `2.003300 s` | **`1.983804 s`** | **`-19.5 ms`** |
| **`mla_attn_s`** | `1.979870 s` | **`1.938667 s`** | **`-41.2 ms`** |
| **`qkv_proj_s + mla_attn_s`** | `3.983170 s` | **`3.922471 s`** | **`-60.7 ms`** |
| `ep_moe_s` | `9.452865 s` | `9.439094 s` | `-13.8 ms` |
| `wo_ab_s` | `2.454603 s` | `2.439483 s` | `-15.1 ms` |
| `shexp_s` | `2.059256 s` | `2.047201 s` | `-12.1 ms` |
| `hc_norm_s` | `1.415080 s` | `1.443093 s` | `+28.0 ms` |
| `handoff_engram_s` | `0.915200 s` | `0.895052 s` | `-20.1 ms` |
| `router_top6_s` | `0.470533 s` | `0.465460 s` | `-5.1 ms` |
| `head_s` | `0.438228 s` | `0.439136 s` | `+0.9 ms` |
| `select_topk_s` | `0.422463 s` | `0.420452 s` | `-2.0 ms` |
| `commit_src_s` | `0.111554 s` | `0.108760 s` | `-2.8 ms` |

## Companion Fixes Included in Commit (`#645`, `#646`)

- **`#645` (`arcane/tests/test_dsv41_w21s_causal_cone_cpu.py`):** updated regex tail for `direct_streams` + assertions for `float* direct_streams = nullptr;` and `std::exchange(direct_streams, nullptr)`. Verified `SOURCE_CONTRACT_OK`, `test_address_undefined` & `test_optimized` (`CPU checks=978652 failures=0 ALL PASS`), `test_cold_row_policy ok`.
- **`#646` (`arcane/tests/test_dsv41_w21x_prompt_lookup_cpu.cpp`, `arcane/tests/test_dsv41_w28n_f32_shadow_fail_cpu.py`, `.github/workflows/repository-hygiene.yml`):** added `poisoned_f32_shadows_stay_invalid()` (`DSV41_PROMPT_LOOKUP_CPU_OK steps=1299 (4.410s)`) + new ASan+UBSan `-Werror` failure-path contract test (`DSV41_F32_SHADOW_FAIL_CPU_OK (1.204s)`) registered in `repository-hygiene.yml`.
