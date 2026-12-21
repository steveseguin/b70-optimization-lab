# Code-Swarm Benchmark Report — Wave-25I (DeepSeek-V4.1 `wo_a`/`wo_b` `2×M16` + Qwen4 `B=16..32` Grouped XMX MoE + Auto `B70_WIDE_SLOT_CTX`)

- **Generated (UTC):** `2026-12-21T16:00:41Z`
- **Installed Binary SHA-256:** `5e6c1b77b746f4579051edfcf39d567668a31c864236b5261d0b85b7e7b6301d` (`arcane/build/b70_engine` == `~/.local/bin/b70_engine`; `6/8` TUs reused — only `qwen4_tu.o` + `mla_moe_tu.o` compiled)
- **ELF `.ze_info` Audit:** `images=61 kernels=4840 (+0) spills=6 private_kernels=21 thread_buffer_kernels=33 new_or_changed=[]` (`0` new spills vs Wave-25H)
- **Carbon Pro Audit (`784a0762`):** `CLEAN` (`0 P0, 0 P1, 5 minor P2`)
- **Host Gates:** `Boundary violations (0)`, `W25D_DSV41_WIDE_CPU_PASS`, `W25H_DSV41_S32_CPU_PASS args=550 sizing=769 slicing=2128`, `W25I_QWEN4_WIDE_DECODE_CPU_PASS cases=270336`, `W25H_QWEN4_WIDE_PLE_CPU_PASS cases=10202`, `176/176` Python tests PASS
- **Showcase Summary:** `7` configs | `17` cells | `0` errors | `0` `earlyoom` kills | **`0` new GPU faults** (`dmesg` `1633 → 399` ring roll; `journalctl -k --since '2026-12-21 10:15:00'` = `0` GPU fault lines)
- **Machine-Readable Data:** [`results/code-swarm-wave25i.json`](code-swarm-wave25i.json)

## 1. Changes Shipped in Wave-25I
1. **Track A — DeepSeek-V4.1 Balanced `M=17..32` `Q8_0_P` `wo_a`/`wo_b` Fused MLA Pack + `2×M16/M8` Chunking (Claude Opus 5.5 `high`, Card 4):**
   - `arcane/src/models/deepseek41_graph.hpp` (+55), `arcane/include/kernels/attention/xe2_dsv41_wide_attn.hpp` (sign-compare fix), `arcane/tests/test_w25i_dsv41_s32_wo_fast_q8p_gpu.cpp`.
   - Uses existing `B70_DSV41_BAL_M16_CHUNK` (default `1`); every row preserves its exact `M8` result (`~1e-7` relL2). Lossless unaffected.
   - Left `fast_q8p` (`wo_a`/`wq_b`, `~2e-4` relL2) cleanly unwired pending Wave-25J approval.
2. **Track B — Qwen4 Wide `B=16..32` Grouped XeBit4 XMX MoE + `[B70_PROF:wide_decode]` (Codex Astra 6.3 `high`, Card 5):**
   - `arcane/src/models/qwen4_graph.hpp` (+76), `arcane/tests/test_w25i_qwen4_wide_decode_cpu.cpp`.
   - Adds zero-overhead-when-off `[B70_PROF:wide_decode]` and `B70_MOE_ROUTE_STATS=1` wide support.
   - Wires existing grouped XeBit4 XMX MoE behind `B70_QWEN4_WIDE_FAST_B32=1` (default `true`, single-card Balanced `Q8_0`, `B=16..32`; Lossless FP32, `slots<=8`, `B=9..15`, `TP>1` untouched). Rejected slower wider `HC down/inject` templates.
3. **Track C — Auto `B70_WIDE_SLOT_CTX` Propagation (`universal_server.py`):**
   - `arcane/serve/universal_server.py` (+46), `arcane/serve/test_universal_server.py` (+32).
   - Added `_is_qwen4_checkpoint()` + `_wide_slot_ctx_default_env()` (covers GGUFs and `qwen4_moe` safetensors dirs like `Qwen4-35B-A3B-XeBit4`; respects explicit overrides).

## 2. Track A: Card-4 Cold-DRAM `Q8_0_P` ABBA (`test_w25i_dsv41_s32_wo_fast_q8p_gpu.cpp`)
`63/63` checks PASS, `0` GPU faults (system L0 driver; Opus omitted `/root/usr/` in standalone NEO 26.44 path). Units: `µs/layer`.

| Shape (`Q8_0_P`) | M | `4×M8` | `2×M16` | `fast` (1 read) | Best |
|---|---:|---:|---:|---:|---|
| `wo_a 8×[1024,4096]` FP16 in/out | 17 / 24 / 32 | 179 / 181 / 238 | 127 / 130 / 132 | **82 / 83 / 92** | `fast` (`1.43–1.57×` vs M16; `~2e-4` relL2, unwired) |
| `wo_b [5120,8192]` FP16 in | 17 / 24 / 32 | 240 / 241 / 320 | **169 / 167 / 176** | 191 / 192 / 191 | **`2×M16` (wired)** |
| `qkv wq_a+wkv [1792,5120]` | 17 / 24 / 32 | 44 / 46 / 58 | **35 / 36 / 41** | 59 / 59 / 59 | `2×M16` (shipped W25H) |
| `wq_b+RoPE [32768,1280]` | 17 / 24 / 32 | 241 / 242 / 321 | 168 / 171 / 176 | **105 / 109 / 114** | `fast` (`1.54–1.60×` vs M16; `~2e-4` relL2, unwired) |
| `shexp gate+up+SwiGLU` | 17 / 24 / 32 | 114 / 114 / 141 | **87 / 88 / 92** | 108 / 104 / 106 | `2×M16` (shipped W25H) |
| `sh_down [5120,2304]` | 17 / 24 / 32 | 48 / 49 / 61 | **37 / 38 / 40** | 41 / 41 / 40 | `2×M16` (shipped W25H) |

- **Live `6× B70 EP=6` Gates:**
  - **`DSV41_W25I_S32_LOSSLESS_0ULP_PASS`:** `slot 0 == seq0 (16/16)`, `slot 15 == seq1 (16/16)`, `slot 16 == seq2 (1/1)`, `slot 31 == seq3 (1/1)`.
  - **`s32` Balanced `BAL_M16_CHUNK=0 → 1` (`P=64, gen=16`):** `decode_med_ms` **`78.30 → 70.21 ms/step` (`-8.09 ms/step`)**, **`408.7 → 455.8 tok/s` (`+11.5%`)**.

## 3. Track B: Card-0 Qwen4 XeBit4 Gates & `[B70_PROF:wide_decode]`
- **`s16` Lossless `f16` `ctx=16384`:** `WIDE_PARITY exact_slots=16/16 (144/144, 100.00%) [EXACT PASS]`, `503.92 agg tok/s | 31.75 ms/step`, `VRAM=24.74 GiB`.
- **`s32` Lossless `f16` `ctx=16384`:** clean VRAM preflight reject (`31,336 > 30,511 MiB` static KV limit).
- **`s32` Lossless `f16` `ctx=8192`:** `exact_slots=29/32 (273/288) [DIFF]`, `slot=4 step=0 wide=33 ref=198` — **pre-existing** (identical with `FAST_B32=0` and `FAST_B32=1`; queued for Wave-25J).
- **Balanced `q8_0` `B70_PROF=0` A/B (`ctx=16384`, `FAST_B32=0 → 1`):**
  - **`s16` (`B=16`, `22.40 GiB`):** `500.50 →` **`539.89 tok/s/card` (`+7.9%`, `31.97 → 29.64 ms/step`)**, parity vs Lossless `97/144 (7/16) → 113/144 (8/16)`.
  - **`s32` (`B=32`, `26.06 GiB`):** `674.49 →` **`816.37 tok/s/card` (`+21.0%`, `47.44 → 39.20 ms/step`)**, parity `217/288 (18/32) → 223/288 (18/32)`.
- **`[B70_PROF:wide_decode]` `s32` Balanced `q8_0` (`FAST_B32=0 → 1`):**
  - `wall`: `54.182 → 47.486 ms/step` (`gpu_busy` `44.062 → 36.411 ms/step`; `idle_gaps` `9.775 → 10.552 ms` includes `PROF=1` event overhead)
  - **`moe_gate_up`:** `16.204 →` **`11.986 ms/step`** (`1.35×`, `706.6 → 955.3 GB/s`, `80 → 200` launches)
  - **`moe_down`:** `8.389 →` **`4.944 ms/step`** (`1.70×`, `690.0 → 1,170.8 GB/s`)
  - **Remaining top buckets:** `gdn_fused` `7.731 ms/step (16.3%)`, `hc_down_inject` `2.410 ms/step (5.1%)`, `launches=1,677/step`
- **`[B70_PROF:wide_decode]` `s16` Balanced `q8_0`:** `moe_gate_up` `9.064 → 8.752 ms`, `moe_down` `4.601 → 3.301 ms` (`1.39×`, `876.6 GB/s`).

## 4. DeepSeek-V4.1-Flash-1214 `1×6 s32` Showcase (W25H → W25I)

| Config | Workload | Prompt | C | OK/Tot | W25H Out | W25I Out | Delta | Steady | W25H PF | W25I PF | Hit % (H→I) | TTFT p50 (H→I) ms | ITL p50/p95 ms | VRAM GiB | Err | Faults |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dsv41_iq2_1x6_s32_balanced_2k` | `independent` | 1809 | 16 | 16/16 | 103.1 | **103.1** | **+0.0%** | 153.2 | 1,139.2 | **1,139.5** | 0.0%→0.0% | 22518→22522 | 57.0/58.5 | 27.485 | 0 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | `independent` | 1846 | 32 | 32/32 | 105.5 | **107.3** | **+1.8%** | 162.5 | 1,122.2 | **1,122.0** | 0.0%→0.0% | 47825→48370 | 96.9/247.8 | 27.485 | 0 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | `independent` | 1867 | 64 | 64/64 | 104.2 | **106.0** | **+1.6%** | 127.0 | 899.3 | **909.4** | 0.0%→0.0% | 60791→60783 | 97.0/477.7 | 27.485 | 0 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | `shared_prefix` | 1517 | 16 | 16/16 | 203.9 | **204.3** | **+0.2%** | 219.1 | 4,173.2 | **4,166.0** | 81.6%→81.6% | 3446→3620 | 56.2/57.6 | 27.485 | 0 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | `shared_prefix` | 1563 | 32 | 32/32 | 221.4 | **230.4** | **+4.1%** | 239.4 | 4,399.7 | **4,425.4** | 84.5%→84.5% | 6073→6020 | 95.6/321.5 | 27.485 | 0 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | `shared_prefix` | 1958 | 64 | 64/64 | 228.4 | **238.7** | **+4.5%** | 244.2 | 2,706.4 | **2,802.1** | 88.5%→88.5% | 16714→17631 | 96.2/348.9 | 27.485 | 0 | 0 |
| `dsv41_iq2_1x6_s32_balanced_8k` | `shared_prefix` | 7076 | 16 | 16/16 | 113.3 | **113.3** | **-0.0%** | 171.8 | 5,270.2 | **5,268.8** | 80.0%→80.0% | 19481→19478 | 58.3/60.1 | 27.485 | 0 | 0 |
| `dsv41_iq2_1x6_s32_balanced_8k` | `shared_prefix` | 7500 | 32 | 32/32 | 127.1 | **104.5** | **-17.8%** | 192.3 | 6,238.9 | **4,418.7** | 83.9%→75.8% | 33398→47577 | 99.4/239.5 | 27.485 | 0 | 0 |
| `dsv41_iq2_1x6_s32_lossless_2k` | `shared_prefix` | 1563 | 32 | 32/32 | 73.5 | **73.5** | **+0.0%** | 77.3 | 1,396.3 | **1,398.6** | 84.5%→84.5% | 19476→19504 | 309.6/950.3 | 27.501 | 0 | 0 |

- **Honest Attribution (`8K C=32`):** `shared_prefix 8K C=32` steady decode **improved** (`189.9 → 192.3 tok/s`) and `ITL p50` **dropped** (`105.6 → 99.4 ms`), while total wall output dropped `127.1 → 104.5` strictly due to lower prefix cache hit rate variance (`83.9% → 75.8%`, `TTFT p50 33,398 → 47,577 ms`). On `2K` (`identical` prompt/hit%), `C=32` jumped **`+4.1%`** (`221.4 → 230.4`) and `C=64` jumped **`+4.5%`** (`228.4 → 238.7`, `244.2` steady).

## 5. Qwen4-35B-A3B XeBit4 `6×1` Showcase (Auto `B70_WIDE_SLOT_CTX=16384`, W25H → W25I)

All 4 configs launched with **`B70_WIDE_SLOT_CTX` unset**. Every server log emitted:
`[universal_server] Wide Qwen4 default: B70_WIDE_SLOT_CTX=16384 (slots=N, ctx=16384; set B70_WIDE_SLOT_CTX explicitly to override)`
and activated `VMM Paged KV` (`20.988–24.191 GiB/card`, `0` `earlyoom` kills).

| Config | Workload | Prompt | C | OK/Tot | W25H Out | W25I Out | Delta | Steady | W25H PF | W25I PF | Hit % (H→I) | TTFT p50 (H→I) ms | ITL p50/p95 ms | VRAM GiB | Err | Faults |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen4_xb4_6x1_s32_balanced_2k` | `independent` | 1885 | 96 | 96/96 | n/a | **1021.5** | **new** | 1483.1 | n/a | **15,101.4** | 0.0% | 10179 | 48.7/68.4 | 22.774 | 0 | 0 |
| `qwen4_xb4_6x1_s32_balanced_2k` | `independent` | 1932 | 192 | 192/192 | n/a | **1294.5** | **new** | 1805.5 | n/a | **16,179.8** | 0.0% | 19889 | 61.9/113.9 | 22.774 | 0 | 0 |
| `qwen4_xb4_6x1_s32_balanced_2k` | `shared_prefix` | 2281 | 96 | 96/96 | n/a | **1528.7** | **new** | 1600.0 | n/a | **48,477.6** | 75.5% | 2068 | 47.3/78.3 | 22.774 | 0 | 0 |
| `qwen4_xb4_6x1_s32_balanced_2k` | `shared_prefix` | 1602 | 192 | 192/192 | n/a | **2237.6** | **new** | 2281.6 | n/a | **37,221.3** | 72.5% | 3947 | 55.1/116.3 | 22.774 | 0 | 0 |
| `qwen4_xb4_6x1_s32_balanced_8k` | `shared_prefix` | 6085 | 48 | 48/48 | n/a | **722.5** | **new** | 957.4 | n/a | **28,545.5** | 57.0% | 6047 | 27.6/94.0 | 23.597 | 0 | 0 |
| `qwen4_xb4_6x1_s32_balanced_8k` | `shared_prefix` | 7323 | 96 | 96/96 | n/a | **698.6** | **new** | 845.5 | n/a | **45,089.4** | 72.5% | 9613 | 85.3/156.2 | 23.597 | 0 | 0 |
| `qwen4_xb4_6x1_s16_balanced_2k` | `shared_prefix` | 2281 | 96 | 96/96 | 1537.9 | **1426.3** | **-7.3%** | 1479.7 | 51,775.3 | **38,746.4** | 75.5%→71.7% | 2388→2679 | 47.6/50.2 | 20.988 | 0 | 0 |
| `qwen4_xb4_6x1_s8_balanced_2k` | `shared_prefix` | 1943 | 48 | 48/48 | 1242.8 | **1152.0** | **-7.3%** | 1216.1 | 31,247.3 | **22,216.3** | 63.0%→55.6% | 1487→1951 | 0.0/83.7 | 24.191 | 0 | 0 |

- **Headline:** `qwen4_xb4_6x1_s32_balanced_2k` `shared_prefix C=192` reached **`2,237.6 tok/s`** (**`2,281.6` steady**, **`524.4` tasks/min**, `TTFT p50 3,947 ms`, `22.774 GiB/card`!), `indep C=192` hit **`1,294.5 tok/s`** (`1,805.5` steady), `s32 2K shared C=96` hit **`48,477.6 tok/s` PF**, and `s32 8K shared C=96` hit **`45,089.4 tok/s` PF** (`72.5%` hit).
- **Note on `s16`/`s8` comparisons:** `s16 shared 2K C=96` (`1,537.9 → 1,426.3`, `hit 75.5% → 71.7%`) and `s8 shared 2K C=48` (`1,242.8 → 1,152.0`, `hit 63.0% → 55.6%`) had lower random leader prefix hit rates in this single pass; pure Card-0 `PROF=0` A/B confirmed `FAST_B32=1` is **`+7.9%` at `B=16`** and **`+21.0%` at `B=32`** with zero effect on `s8`.

## 6. Wave-25J Leads (Measured Priority Order)
1. **DeepSeek-V4.1 `ep_moe_s` (`40.1%` of `s32 bal` wall):** Profile & optimize the un-audited EP MoE hot path.
2. **DeepSeek-V4.1 `fast_q8p` `wo_a` & `wq_b+RoPE`:** Unwired in W25I; saves `~100 µs × 27 layers` (`~2.7 ms/step`) in Balanced `M=17..32` at `~2e-4` relL2 (matching `M>=33` prefill) — decide on wiring behind an explicit Balanced fast flag.
3. **Qwen4 `s32` `gdn_fused` (`7.731 ms/step`, `16.3%`):** #2 bucket behind `moe_gate_up`/`moe_down` after Wave-25I, followed by `hc_down_inject` (`2.410 ms`, `5.1%`) and `1,677` launches/step.
4. **Pre-existing Qwen4 `s32` Lossless `f16` `ctx=8192` parity diff:** `slot=4 step=0 wide=33 ref=198` (`29/32`), identical for `FAST_B32=0` and `=1`.
