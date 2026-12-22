# Wave-25X Report — Qwen4 Fused Peer Barrier (`4×` LL **`+2.59%`** vs `X(0)` / **`+4.56%`** vs W25W, `4×` Bal **`+2.19%`** / **`+3.30%`**, `0-ULP`) + DeepSeek-V4.1 `6× EP6` Fused HC Combine (**`+0.92%`** Bal `W32`, `0-ULP`) & Single-Wave Spin Pool (LL `W32` **`+1.94%`**, `WC512` **`+1.44%`**, Default `0` on Bal Gate)

- **Date:** 2026-12-22
- **Base Commit:** `0fe551c708` (Wave-25W)
- **Tracked Source & Test Files (strict 2-TU isolation: `qwen4_tu.o` + `mla_moe_tu.o` only; `tp_allreduce.hpp` untouched):**
  - Track A (`qwen4_tu.o`): `arcane/include/runtime/tp_p2p_hc_fused.hpp`, `arcane/src/models/qwen4_graph.hpp`
  - Track B (`mla_moe_tu.o`): `arcane/include/runtime/dsv41_ep.hpp`, `arcane/src/models/deepseek41_graph.hpp`, `arcane/tests/test_dsv41_w25x_ep_spin_cpu.cpp` (new)
- **Final Unified Binary (`arcane/build/b70_engine` & `/home/steve/.local/bin/b70_engine`):**
  - SHA-256: `39246f3d04b71176062254f9a83e06417d6c78a731fe86f4325ec45bf35e0e2b`
  - Size: `209 MiB` (`W25X_BUILD_SEC=1036`, `6/8` TUs reused — `qwen4_tu.o` + `mla_moe_tu.o` only)
- **ELF `.ze_info` Spill Audit (`/tmp/w25x_zeinfo.json`):** `images=61 kernels=4960 (+12: 7 Track A + 5 Track B) spills=6 private_kernels=21 (+0) thread_buffer_kernels=33 (+0) W25X_BAD_OFFENDERS=[]`.
- **Independent Read-Only Audits (Gemini 4 Carbon Pro):**
  - Track A (`bf8af779`): `NEEDS_FIX` (`0 P0 / 1 formal P1 / 3 P2`) — **all applied** before build: (1) `it.barrier(local_space)` → `it.barrier(global_space)` (`CrossWorkgroupMemory`) in `TpP2pWithBarrier`, (2) `group_barrier(it.get_group())` → `sycl::memory_scope::system` in `TpP2pPackBf16InlineBarrier`, (3) `if (failed) return;` + `Claim(own[rank * stride]).store(seq)` on `!many_groups` to prevent `2^32 - 1` wrap deadlock, (4) mirrored `discard_events` + preconditions (`tp==2||4`, `!diag_on`, `count<=p2p_gpu_max_elems`, `(count&3)==0`, `!bf16||p2p_bf16_storage`) + RAII `ResetHandover` guard.
  - Track B (`84717772`): **`CLEAN` (`0 P0 / 0 P1`)** — applied `std::min<uint32_t>(iters, 1000000u)` clamp on `B70_DSV41_EP6_SPIN_ITERS` in `dsv41_ep.hpp`.
- **Hygiene & Safety:** `test_tu_decoupling.py` (`2/2 OK`), `test_vit_fast_fp16.py` (PASS), `test_pack_abi_cpu.cpp` (ASan/UBSan, `checks=125` PASS), `test_dsv41_w25x_ep_spin_cpu.cpp` (ASan/UBSan, `hot_waves=10000`, `allocations=0`, `idle_cpu=0.0%` PASS), `lint-do-not-repeat.py` (OK), `journalctl -k --since "2026-12-22 05:53:43"`: **`TOTAL_NEW_GPU_FAULTS=0`**.

---

## 1. Track A — Qwen4-35B-A3B Fused Peer Barrier (`Claude Opus 5.6 high`, **9-for-9**, Cards `0,1,2,3`)

Root-caused Wave-25T `tp_sync=1.724 ms/step`: `0.825 ms` was the fused reduce kernel itself (true rendezvous cost `~0.89 ms/step = 11.1 µs/coll`), zero `shexp` skew (`had_block=128`, `FF=512` split 4-way). Shipped behind **`B70_TP_P2P_FUSED_BARRIER=1`** (default `1`; `0` restores separate mailbox):
- **FP32 wire (Lossless, `M=1..8`):** peer rendezvous fused inside `reduce + HC + norm` (**`-80` mailbox launches/step**).
- **BF16 wire (Balanced, `M=1..16`):** lighter `pack + barrier` (peers only, single release fence).

### 1.1 Live Qwen4 `PROF=0` Verification (NEO 26.44, `Qwen4-35B-A3B-XeBit4` + `DBlaze-FT`, `DF2=7`, `gen=256`)
- **`0-ULP` Lossless parity (`1×/2×/4×` vs W25W):** `spec=0` **`match=True`** (`W25W_1x=250.93`, `W25X_1x=249.66`, `W25X_2x=326.25`, `W25X_4x=402.31 tok/s`); `DF2=7` **`match=True`** (`W25W_1x=238.88`, `W25X_1x=242.19`, `W25X_2x=279.08`, `W25X_4x=345.84 tok/s`).
- **`1×` `s32` Balanced non-regression sanity:** `W25W=22.320 ms (1,433.7 tok/s)` → `W25X=22.225 ms (1,439.8 tok/s)`, **`1.0043×`**, `EXACT_ROWS=True`.

*Note: On all three ABBA sweeps, `w25w_1` was the cold first process (`w25w_2` closely tracks `X(0)`). `X(1)` vs `X(0)` isolates the warmed-system effect of `B70_TP_P2P_FUSED_BARRIER=1` even with Audit A's formal `global_space` / `memory_scope::system` barriers retained.*

| Config (`DF2=7`, `gen=256`) | `W25W` (`r1 / r2`, avg) | `W25X fb=0` (`r1 / r2`, avg) | **`W25X fb=1` (`r1 / r2`, avg)** | **`fb=1` vs `fb=0`** | `fb=1` vs `W25W` | Exact Toks |
|---|---:|---:|---:|---:|---:|:---:|
| **`4×` Lossless `f16`** (`80` steps) | `400.86 / 415.78` (`408.32`) | `416.05 / 416.27` (`416.16`) | **`424.18 / 429.73` (`426.96`)** | **`+2.59%`** | **`+4.56%`** | **`True`** |
| **`4×` Balanced `q8_0`** (`99` steps) | `343.77 / 352.06` (`347.91`) | `351.26 / 352.15` (`351.70`) | **`358.41 / 360.38` (`359.39`)** | **`+2.19%`** | **`+3.30%`** | **`True`** |
| **`2×` Lossless `f16`** (`80` steps) | `336.71 / 340.42` (`338.56`) | `340.13 / 339.96` (`340.04`) | **`343.34 / 342.99` (`343.16`)** | **`+0.92%`** | **`+1.36%`** | **`True`** |

### 1.2 Live `B70_PROF=1` `4×` Decode Breakdown (`W25X fb=0 → fb=1`)
- **Lossless (`47` steps, `2.70 tok/step`):** `wall` **`7.865 → 7.550 ms/step` (`-0.315 ms`, `-4.0%`)**, `tp_sync` **`1.737 → 1.463 ms/step`**, `gpu_busy` **`72.2% → 74.9%`**, host `tp_allreduce_moe` **`0.641 → 0.456 ms` (`16.03 → 11.41 µs/call`)**, host `tp_allreduce_attn` **`0.636 → 0.443 ms` (`15.89 → 11.08 µs/call`)**. `tp_p2p_hc_fused` rises `0.825 → 1.151 ms` as expected (now absorbs peer wait).
- **Balanced (`44` steps, `2.89 tok/step`):** `wall` **`7.966 → 7.791 ms/step` (`-0.175 ms`)**, `tp_sync` **`1.679 → 1.467 ms/step`**, `gpu_busy` **`72.7% → 74.4%`**.

---

## 2. Track B — DeepSeek-V4.1 `6× EP6` Fused HC Combine + Hybrid Spin Pool (`Codex Astra 6.3 high`, Card `5` + Host)

1. **`0-ULP` fused `ep_combine + hc_post_combine_collapse_rmsnorm` (`B70_DSV41_EP_FUSED_HC_COMBINE=1` default for qualified `M=6` & `M=32`; `M=512` skipped at `1.007–1.045×`):** Standalone Card-5 cold-DRAM ABBA: `M=6` FP32 `2.113×/2.129×`, FP16 `2.105×/2.144×`; `M=32` FP32 `1.440×/1.434×`, FP16 `1.522×/1.518×`; `140,083,200` FP32 values `0-ULP`, `5/5` kernels `grf=128 spill=0 tb=0`.
2. **Single-wave hybrid atomic spin-then-park `EpRankWorkerPool` (`B70_DSV41_EP6_SPIN_ITERS=8192`, clamped `<= 1,000,000`, `B70_DSV41_EP6_PARALLEL_DISPATCH` kept default `0`):** Host microbench: prepack-on b2b `17.33 → 1.23 µs` (`14.04×`), 500 µs gap `20.46 → 7.60 µs` (`2.69×`), voluntary ctx switches `128,201 / 126,079 → 0 / 0`, `0` allocs, `0.0%` idle CPU after park.

### 2.1 Live `6× EP6` Verification (NEO 26.44, `UD-IQ2_XXS` + `engram-MXFP8` + `DSpark-MRE-IQ2_XXS`)
- **`1×` DSpark (`--spec 5`) Lossless `0-ULP` parity (`exact=True`):** `w25w=78.65`, `f0s0=79.57`, `f1s0=79.33`, `f1s1=79.36 tok/s` (`96` tok, `next=1794`, `head=[1794, 201, 15, 223]`).
- **`1×` DSpark (`--spec 5`) Balanced parity (`exact=True`):** synthetic prompt hit EOS at 2 tok (`next=1794`, `head=[1794, 201]`).
- **Wide `W32 + WC512` Lossless `0-ULP` parity (`exact_dec=True exact_pf=True`, single pass/arm):**
  - `W25W`: `W32=192.68 ms (166.1 tok/s)` | `WC512=277.3 tok/s`
  - `W25X f0s0`: `W32=193.48 ms (165.4 tok/s)` | `WC512=276.9 tok/s`
  - `W25X f1s0`: `W32=192.91 ms (165.9 tok/s)` | `WC512=277.2 tok/s` (`-0.57 ms` vs `f0s0`)
  - **`W25X f1s1` (spin pool opt-in):** **`W32=189.01 ms (169.3 tok/s, +1.94% vs W25W / +2.06% vs f1s0)`** | **`WC512=281.3 tok/s (+1.44% vs W25W / +1.48% vs f1s0)`**
- **Wide `W32 + WC512` Balanced `PROF=0` ABBA (`BAL_EXACT: dec=True pf=True`):**

| Arm | `W32` (`r1 / r2`, avg) | `W32 tok/s` | vs `W25W` | `WC512` (`r1 / r2`, avg) | vs `W25W` |
|---|---:|---:|---:|---:|---:|
| `W25W` | `70.52 / 70.36` (`70.44 ms`) | `454.3` | `1.0000×` | `1301.2 / 1304.5` (`1302.9`) | `1.0000×` |
| `W25X f0s0` | `70.40 / 70.27` (`70.33 ms`) | `455.0` | `1.0015×` | `1304.3 / 1307.6` (`1305.9`) | `1.0024×` |
| **`W25X f1s0`** (default) | **`69.71 / 69.88` (`69.80 ms`)** | **`458.5`** | **`1.0092×`** | `1305.2 / 1304.3` (`1304.7`) | `1.0014×` |
| `W25X f1s1` (opt-in) | `69.98 / 70.32` (`70.15 ms`) | `456.2` | `1.0041×` | `1307.0 / 1307.8` (`1307.4`) | `1.0035×` |

- **Honesty-gate decision:** Keep `B70_DSV41_EP_FUSED_HC_COMBINE=1` default (**`+0.92%` Balanced `W32`**, `-0.53 ms` vs `f0s0`, flat/non-regressing `WC512`). Keep `B70_DSV41_EP6_PARALLEL_DISPATCH` **default `0`** (`=1` opt-in): while it gained **`+2.06%` `W32` / `+1.48%` `WC512` on Lossless**, on Balanced `W32` it ran `+0.35 ms` slower than `f1s0` (`70.15` vs `69.80 ms`; `WC512` `+0.21%`). Logged honestly in `notes/deepseek41-1214/DO-NOT-REPEAT.md`; Lossless-mode auto-enable is a clean follow-up candidate after a full Lossless ABBA.
