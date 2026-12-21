# Code-Swarm Wave-25N Results

- **Generated (UTC):** `2026-12-21T22:10:12Z`
- **Engine SHA-256:** `5c1e9fca1453b817ee0477f6ccee261df2e86b253905c48c2b2cd20306ae3e7f` (`2/8` TUs compiled: `qwen4_tu.o`, `mla_moe_tu.o`; `6/8` reused; `215,906,008 B`, `206 MiB`)
- **Base:** Wave-25M `51a3f14e0a`
- **ELF `.ze_info`:** `images=61 kernels=4888 (+17) spills=6 private_kernels=21 thread_buffer_kernels=33` (`0` new spills)
- **Health:** `6` configs, `16` cells, `errors=0`, `earlyoom_kills=0`, `total_new_gpu_faults=0`, `journalctl_new_gpu_faults=0`
- **Showcase Env:** Zero manual env flags (all B70_* wide/dsv41 tuning flags unset; qwen4exp WC default restored to 256, deepseek41 WC kept at 512).

## 1. `6× B70` Code-Swarm Showcase (Wave-25N vs Wave-25M)

| Config | Workload | P | C | W25M Out | W25N Out | Delta | W25N Steady | W25N PF | W25M Hit% | W25N Hit% | W25M ITL p50 | W25N ITL p50 | TTFT p50 ms | Err |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dsv41_iq2_1x6_s32_balanced_2k` | independent | 2048 | 16 | 106.2 | **105.7** | -0.5% | 157.1 | 1161.7 | 0.0% | 0.0% | 54.6 | 54.9 | 22074 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | independent | 2048 | 32 | 111.6 | **112.7** | +1.0% | 173.0 | 1146.9 | 0.0% | 0.0% | 90.3 | 86.6 | 47420 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | independent | 2048 | 64 | 110.1 | **112.8** | +2.4% | 152.0 | 961.5 | 0.0% | 0.0% | 90.3 | 86.8 | 73942 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | shared_prefix | 2048 | 16 | 211.0 | **211.5** | +0.2% | 226.7 | 4277.9 | 81.6% | 81.6% | 54.1 | 54.1 | 3515 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | shared_prefix | 2048 | 32 | 245.4 | **252.5** | +2.9% | 263.1 | 4575.1 | 84.5% | 84.5% | 89.1 | 85.4 | 5892 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | shared_prefix | 2048 | 64 | 254.8 | **262.4** | +3.0% | 268.8 | 3024.8 | 88.5% | 88.5% | 89.4 | 85.8 | 20814 | 0 |
| `dsv41_iq2_1x6_s32_balanced_8k` | shared_prefix | 8192 | 16 | 116.7 | **116.7** | +0.0% | 177.4 | 5394.5 | 80.0% | 80.0% | 56.0 | 56.0 | 19024 | 0 |
| `dsv41_iq2_1x6_s32_balanced_8k` | shared_prefix | 8192 | 32 | 135.9 | **138.3** | +1.8% | 211.5 | 6405.7 | 83.9% | 83.9% | 92.8 | 89.0 | 32445 | 0 |
| `dsv41_iq2_1x6_s32_lossless_2k` | shared_prefix | 2048 | 32 | 73.5 | **73.5** | +0.0% | 77.3 | 1400.8 | 84.5% | 84.5% | 309.9 | 309.8 | 19509 | 0 |
| `qwen4_xb4_6x1_s32_balanced_2k` | independent | 2048 | 96 | 1279.7 | **1324.9** | +3.5% | 2212.9 | 15411.8 | 0.0% | 0.0% | 27.1 | 26.3 | 10236 | 0 |
| `qwen4_xb4_6x1_s32_balanced_2k` | independent | 2048 | 192 | 1586.8 | **1593.5** | +0.4% | 2696.0 | 16773.3 | 0.0% | 0.0% | 36.5 | 35.4 | 19591 | 0 |
| `qwen4_xb4_6x1_s32_balanced_2k` | shared_prefix | 2048 | 96 | 2328.9 | **2231.6** | -4.2% | 2368.6 | 47486.6 | 75.5% | 72.6% | 26.6 | 25.9 | 2157 | 0 |
| `qwen4_xb4_6x1_s32_balanced_2k` | shared_prefix | 2048 | 192 | 3111.3 | **3330.8** | +7.1% | 3430.1 | 48672.5 | 71.6% | 74.3% | 34.7 | 33.9 | 3226 | 0 |
| `qwen4_xb4_6x1_s32_balanced_8k` | shared_prefix | 8192 | 48 | 708.4 | **885.9** | +25.1% | 1252.0 | 34727.5 | 55.3% | 62.2% | 22.2 | 22.3 | 5202 | 0 |
| `qwen4_xb4_6x1_s32_balanced_8k` | shared_prefix | 8192 | 96 | 927.9 | **1092.9** | +17.8% | 1504.0 | 45618.2 | 69.8% | 72.5% | 30.4 | 29.8 | 8902 | 0 |
| `qwen4_xb4_6x1_s16_balanced_2k` | shared_prefix | 2048 | 96 | 2221.7 | **2305.6** | +3.8% | 2448.6 | 50801.9 | 73.6% | 75.5% | 26.5 | 25.6 | 2144 | 0 |

## 2. Track B: Qwen4 Wide Fast Ops (`qwen4_wide_fast.hpp`) + `universal_server.py` (`qwen4exp default_chunk=256`)

- **Codex Astra 6.3 `high` (Card 5), Carbon Pro audit `CLEAN` (`5e11ed84`, `0 P0 / 0 P1`).**
- Restored `qwen4exp` `default_chunk=256` (matching `prefill_chunk_cap=256`), kept `deepseek41=512`, `_MAX_LEADER_STREAK=32`, and late-peer LCP probe. `173/173` `test_universal_server.py` PASS.
- `5/5` new kernels `GRF=128`, `SIMD=16`, `0 B` spill/private/scratch; `0-ULP` across `M=16..32` on both G31 and bmg; strictly non-Lossless.

| AOT | M | HC down + inject | MoE router | GDN beta/alpha |
|---|---:|---:|---:|---:|
| G31 | 16 | 18.704 → 12.770 (1.46×) | 11.392 → 8.867 (1.28×) | 6.745 → 3.404 (1.98×) |
| G31 | 17 | 18.739 → 13.022 (1.44×) | 13.298 → 10.780 (1.23×) | 8.161 → 3.855 (2.12×) |
| G31 | 25 | 18.823 → 14.803 (1.27×) | 17.769 → 13.181 (1.35×) | 12.038 → 4.122 (2.92×) |
| G31 | 32 | 18.744 → 14.874 (1.26×) | 17.245 → 13.592 (1.27×) | 12.506 → 4.213 (2.97×) |
| bmg | 16 | 18.508 → 13.116 (1.41×) | 12.799 → 8.876 (1.44×) | 8.461 → 4.205 (2.01×) |
| bmg | 17 | 18.537 → 13.377 (1.39×) | 15.190 → 11.962 (1.27×) | 8.164 → 3.862 (2.11×) |
| bmg | 25 | 18.624 → 15.153 (1.23×) | 20.269 → 14.383 (1.41×) | 12.044 → 4.121 (2.92×) |
| bmg | 32 | 18.538 → 15.222 (1.22×) | 22.784 → 13.592 (1.68×) | 12.509 → 4.214 (2.97×) |

**Live Card-0 Qwen4 Gates (default flags, NEO 26.44):**
- `s16` Lossless `f16` `ctx=16384`: **`16/16 (144/144) [EXACT PASS]`**, `544.32 tok/s` (`29.39 ms/step`, W25M `543.43`)
- `s32` Lossless `f16` `ctx=8192`: **`32/32 (288/288) [EXACT PASS]`**, `578.76 tok/s` (`55.29 ms/step`, W25M `577.78`)
- `s16` Balanced `q8_0`: **`642.49 tok/s`** (`24.90 ms/step`, **+3.0%** vs W25M `623.71`, `95/144`, `7/16` exact)
- `s32` Balanced `q8_0`: **`969.69 tok/s`** (`33.00 ms/step`, **+3.2%** vs W25M `939.50`, `211/288`, `17/32` exact)
- `B70_PROF:wide_decode` `s32`: **`1318.0` launches/step (`-80/step`)**, `wall=38.101 ms`, `gpu_busy=30.681 ms`, `hc_down_inject=1.556 ms`, `moe_router=0.716 ms`, `gdn_beta_alpha=0.199 ms` (`6.62 us/lnch`).
- `WC512 -> WR -> W` FP16 `HostPrefixCache`: **`WR slot1 restore @@WROK 512 0 6.93`, `WC512_VS_WR_MATCH=16/16` (`QWEN4_W25M_WC512_WR_W_PASS`)**

## 3. Track A: DeepSeek `M=17..32` Single-Pass Dense (`deepseek41_unsloth_bal_m32.hpp`)

- **Claude Opus 5.5 `high` (Card 4, system driver), Carbon Pro audit `CLEAN` (`b09731f5`, `0 P0 / 0 P1`).**
- `42/42` `0-ULP` bitwise parity (`bit_diff=0`), `12/12` new kernels `GRF=128`, `0 B` spill/private/scratch on both system & NEO 26.44. Strictly Balanced wide `M=17..32` (`B70_DSV41_BAL_M32_FAST_Q8P=1`), never Lossless/verify.

| Block (Layers) | M=17 | M=24 | M=32 | M=32 µs (2×M16 → M32) |
|---|---|---|---|---|
| wo_b Q8_0_P (27L) | 1.92× / 1.89× | 1.88× / 1.85× | **1.84× / 1.79×** | 177 → 97 |
| dual QKV Q8_0_P (27L) | 1.19× / 1.17× | 1.21× / 1.21× | **1.27× / 1.27×** | 41.7 → 32.9 |
| shexp gate/up/SwiGLU Q8_0_P (27L) | 1.36× / 1.35× | 1.36× / 1.36× | **1.41× / 1.41×** | 93.8 → 66.6 |
| sh_down Q8_0_P (27L) | 1.47× / 1.48× | 1.41× / 1.50× | **1.34× / 1.42×** | 40.4 → 30.2 |
| wq_b+RoPE XMX-Q6_K (13L) | 1.69× / 1.69× | 1.68× / 1.67× | **1.59× / 1.62×** | 168 → 105 |
| dual QKV XMX-Q6_K (13L) | 1.34× / 1.34× | 1.34× / 1.34× | **1.22× / 1.22×** | 55.2 → 45.1 |

**Live `6× B70 EP=6` Gates (NEO 26.44):**
- `s32` Lossless `f16`: **`DSV41_W25N_S32_LOSSLESS_0ULP_PASS`** (`16/16`, `16/16`, `1/1`, `1/1`).
- `s32` Balanced A/B (`B70_DSV41_BAL_M32_FAST_Q8P=0 → 1`): **`69.31 → 61.92 ms/step` (`461.7 → 516.8 tok/s`, +11.9%)**, `forward_s: 6.231 → 5.991 s` (W25M default `6.182 s`, `-3.1%` total / **`-3.6%` pure GPU** discounting `+24 ms` cold Engram wait!).
  - `qkv_proj_s`: `0.838 → 0.733 s` (W25M `0.771 s`, `-5.0%` vs W25M)
  - `wo_ab_s`: `1.107 → 0.991 s` (W25M `1.102 s`, `-10.0%` vs W25M)
  - `shexp_s`: `0.540 → 0.490 s` (W25M `0.542 s`, `-9.6%` vs W25M)
  - `mla_attn_s`: `0.270 → 0.245 s` (W25M `0.258 s`, `-5.4%` vs W25M)
  - `BAL_M32_TOKEN_IDENTITY=6/8` between `flag=0` and `flag=1` (because W25J's non-bitwise `wo_a`/`wq_b` fast paths share `B70_DSV41_BAL_M32_FAST_Q8P`).

**Closed levers (recorded in `notes/deepseek41-1214/DO-NOT-REPEAT.md`):**
- FP32-X M32 dual QKV (Q8 1.06-1.10x; Q6_K 0.93x at M=32): L2 activation-bound (73 MB X re-read vs 9.5 MB weights); FP16-X halves that load
- Existing fast_q8p (M>=33) kernels at M=17..32: 0.58-1.01x vs 2xM16 (32-row panels leave too few WGs)

## 4. Wave-25O Next Targets
1. **Qwen4 `moe_gate_up` + `moe_down` (`17.23 ms` = `45.2%` of card step) & `gdn_fused` (`3.97 ms` = `10.4%`, `570 GB/s`).**
2. **DeepSeek `6× EP6` `ep_moe_s` (`2.31 s`), `wo_ab_s` (`0.99 s`), `qkv_proj_s` (`0.73 s`), `hc_norm_s` (`0.35 s`), and `router_d2h` (`0.265 s`).**
3. **Split `B70_DSV41_BAL_M32_FAST_Q8P` or audit W25J `wo_a`/`wq_b` vs Track A token-identity isolation if desired.**
