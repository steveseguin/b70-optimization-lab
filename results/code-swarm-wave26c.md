# Wave-26C Report — Qwen4 `0-ULP` GGUF `paired128` GDN Wide (`B=4..32`) + `RoutePlan` + `HeadQ6K` Overflow Fix (**`s32` Bal `+10.93%` / `1,262.6 tok/s` [`+46.3%` over W26A!]**, **`s32` Speed `+10.47%` / `1,374.3`**, **`s32` LL `+4.81%`**, **`gdn_fused` `634.4 GB/s`**, **`4×1` HTTP `C=64` `shared: 1,515.7` / `indep: 1,019.4`, `ITL p50 23.4 ms [-24.8%]`**) & Issue `#565` Single-Slot Stall Hardening (**`200/200` + `24/24` Hammer Turns, `589/589` Serve Tests**, `TOTAL_NEW_GPU_FAULTS=0`)

- **Date:** 2026-12-22
- **Base Commit:** `2836256cde` (Wave-26B)
- **Tracked Source & Test Files (5 files, strict `qwen4_tu.o`-only GPU rebuild: `7/8` TUs reused!):**
  - Track A (`qwen4_tu.o`): `arcane/include/kernels/ssm/xe2_gdn_fused.hpp`, `arcane/src/models/qwen4_wide_fast.hpp`, `arcane/src/models/qwen4_graph.hpp`
  - Track B (host Python only): `arcane/serve/universal_server.py`, `arcane/serve/test_single_slot_stall_565.py` (new)
- **Final Static Unified Binary (`arcane/build/b70_engine` & `/home/steve/.local/bin/b70_engine`):**
  - SHA-256: `b4b17f4c57907bc82a0f71c0536a474d5e604281434c01128b779a8bbe4e6eb3` (`213 MiB`, `W26C_BUILD_SEC=791` [`13m11s`], **`7/8` TUs reused**)
  - `.ze_info` (`/tmp/w26c_zeinfo.json`): **`images=61 kernels=5058 (+3 vs W26B 5055) spills=6 (+0, all pre-existing) private_kernels=21 (+0) thread_buffer_kernels=33 (+0) new_or_changed=0`**
- **Independent Read-Only Audits (Gemini 4 Carbon Pro):**
  - Track A (`7daf97a6`): `NEEDS_FIX` (`0 P0 / 1 P1 / 5 P2`) — A1 (`paired128`) **`CLEAN`**, A3 (`RoutePlan`) **`CLEAN`** (applied `q.is_in_order()`, `int64_t` multiply, `cfg.expert_count == 256` guards), A2 (`HeadQ6K`) P1 fixed before build (`unit` dynamic rescaling down to `1.f / 8192.f` -> `2×` headroom even at `|d|=65504, sb=-128, q=0`); syntax re-verified on both `intel_gpu_bmg_g31` and `intel_gpu_lnl_m -DB70_XE_LPG`.
  - Track B (`0a45c6ed`): `NEEDS_FIX` (`0 P0 / 1 P1 / 4 P2`) — applied P1 (`_quit_write_deadline` bounded to `min(quit_timeout, _stall_timeout)` without recursive `_close_locked()`, preserving 1-arg `_write_all(self, data)` signature for existing tests), P2 #1 (moved test from `arcane/tests/test_universal_server.py` → `arcane/serve/test_single_slot_stall_565.py`, added `test_close_quit_write_timeout_does_not_recurse`), P2 #3 (`is not None` deadline checks), and P2 #4 (exact flag/env names in `#565` update).
- **Hygiene & Safety:**
  - `arcane/serve` unittest discover: **`589/589 OK`** (`36.718 s`, including `8/8` in `test_single_slot_stall_565.py`)
  - `test_tu_decoupling.py`: `2/2 OK` (`3.359 s`)
  - `test_vit_fast_fp16.py`: PASS
  - `lint-do-not-repeat.py`: OK
  - ASan/UBSan `test_pack_abi_cpu.cpp`: `PACK_ABI_CPU_PASS bytes=256 checks=134`
  - **Kernel Fault Audit (`journalctl -k --since "2026-12-22 13:06:00"`):** **`TOTAL_NEW_GPU_FAULTS=0`**

---

## 1. Track A — Qwen4 `0-ULP` GGUF `paired128` GDN Wide, `HeadQ6K` Overflow Fix & `RoutePlan` (`Claude Opus 5.6 high`, **14-for-14**, Card `4`)

1. **A1 (`xe2_gdn_fused.hpp`, `B70_GDN_WIDE_OPT=1`):** Templated `paired128` on `bool Grouped` (`Grouped=false` maps GGUF `h_k` to `h_v = h_k, h_k + 16`) and widened `B` from `{16, 32}` to **`4..32`** for both GGUF & XeBit4, FP32 (Lossless) & FP16 (Bal/Speed) state. `0` mismatched bytes across `528` cases/driver × 2 drivers. Card-4 isolated `B=32` GGUF FP16: **`186.6 → 117.9 µs` (`1.58×` NEO / `1.60×` sys)**; `B=1..3` kept on original kernel.
2. **A2 (`qwen4_wide_fast.hpp` `HeadQ6K`):** Replaced `esx::fma(v, s2, s2 * hf(-32))` with `(v - hf(32)) * s2` AND added dynamic power-of-two `unit` rescaling (`256.f → 1.f → 1.f/8192.f` for `|d| > 15.99f`, `2×` headroom at `d = ±65504, sb = -128, q = 0`). Stress test: **`169,024 → 0` non-finite logits**; real `UD-Q4_K_XL` `output.weight` **bit-identical** (`0` changed bits, neutral speed).
3. **A3 (`qwen4_wide_fast.hpp` `RoutePlan` + `qwen4_graph.hpp`):** Replaced serial 256-expert `launch_moe_group_plan` with 16-thread rank sort (`28.2 → 7.2 µs/layer`, **`3.94×` NEO / `3.72×` sys**, `768/768` exact, `0` differing floats). All other K-quant MoE ideas honestly dropped (already DRAM-bound at `513–537 GB/s` gate/up and `473–497 GB/s` down).

### 1.1 Live `0-ULP` Parity Sweep (NEO 26.44, `B=4..32`)
- `Q4G spec=0 LL`: **`EXACT=True`** | `Q4G DF2=7 LL`: **`EXACT=True`** (`193.32 → 193.46`) | `XeBit4 DF2=7 LL`: **`EXACT=True`** (`242.73 → 238.68`) | `XeBit4 s32 Bal`: **`EXACT_ROWS=True`** (`22.66 → 22.46 ms`)
- `Q4G` Lossless `g0 → g1` (all **`EXACT_ROWS=True`**): `s4` `12.37→12.21 ms` (**`1.013×`**), `s8` `21.33→20.73` (**`1.029×`**), `s12` `27.21→26.48` (**`1.028×`**), `s16` `31.87→30.73` (**`1.037×`**), `s24` `41.61→39.80` (**`1.045×`**), `s32` **`48.97→46.67 ms` (`1.049×`)**.
- `XeBit4` Lossless `g0 → g1` (all **`EXACT_ROWS=True`**): `s12` `24.59→23.69 ms` (**`1.038×`**), `s24` `39.23→37.55` (**`1.045×`**), `s32` **`50.94→48.73 ms` (`1.045×`)**.
- Coherence (`coh_q4g_s32_bal`): `rc=0 ok=True tokens=96` (zero `NaN`/`Inf`).

### 1.2 Live Card-0 `PROF=0` ABBA (`Qwen4 UD-Q4_K_XL`, `W26B → C_g0 [RoutePlan] → C_g1 [RoutePlan + paired128]`)
| Config | `W26B` (ms / tok/s) | `C_g0` (ms / tok/s) | **`C_g1` (ms / tok/s)** | vs `W26B` | vs `C_g0` | Cumulative vs W26A | Exact Rows |
|---|---:|---:|---:|---:|---:|---:|:---:|
| **`s32` Balanced `q8_0`** | `28.12` / `1,138.2` | `27.13` / `1,179.4` | **`25.34` / `1,262.6`** | **`1.109× (+10.93%)`** | `1.071×` | **`+46.3%`** | **`True`** |
| **`s16` Balanced `q8_0`** | `20.12` / `795.0` | `19.48` / `821.5` | **`18.73` / `854.2`** | **`1.074× (+7.45%)`** | `1.040×` | **`+40.0%`** | **`True`** |
| **`s32` Speed `q8_0`** | `25.72` / `1,244.0` | `25.05` / `1,277.7` | **`23.29` / `1,374.3`** | **`1.105× (+10.47%)`** | `1.076×` | **`+47.9%`** | **`True`** |
| **`s32` Lossless `f16`** | `49.11` / `651.6` | `49.03` / `652.6` | **`46.86` / `683.0`** | **`1.048× (+4.81%)`** | `1.046×` | — | **`True`** |

### 1.3 Live `B70_PROF:wide_decode` (`Q4G s32 Balanced`, `W26B → W26C`)
- **`wall`:** `27.812 →` **`25.345 ms/step` (`0.792 ms/tok`, `-2.467 ms` vs W26B / `-11.583 ms` vs W26A!)**, `gpu_busy 26.653 → 24.155 ms` (`97.4%`), `launches 889.0` (unchanged).
- **`gdn_fused`:** **`5.393 → 3.570 ms` (`1.511×` / `-1.823 ms`, `420.0 → 634.4 GB/s` via L2!)**
- **`moe_gate_up` (`RoutePlan`):** **`7.603 → 6.981 ms` (`-0.622 ms`, `1,730 → 1,884 GB/s`)**

### 1.4 Live `4×1` HTTP Showcase (`Qwen4 UD-Q4_K_XL`, `0;1;2;3`, `slots=32`, `ctx=8192`, `balanced`, `kv=q8_0`, `drafter=none`, `B70_HOST_CACHE_MB=256`, `err=0`, `faults=0`, Peak VRAM **`26.493 GiB/card`**)
| Workload | C | N | W26B `B0` | W26B `B1` | **W26C Out / Steady / ITL p50/p95** | vs W26B `B0` | PF tok/s | Hit % | Tasks/min |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **`shared_prefix`** (`2045`) | 64 | 64/64 | `1,436.2` | `1,502.7` | **`1,515.7` / `1,596.1` / `23.4 / 28.9 ms`** | **`+5.5%` (`ITL -24.8%`)** | `26,996.2` | `72.8%` | **`355.2`** |
| **`independent`** (`1945`) | 64 | 64/64 | `915.6` | `994.2` | **`1,019.4` / `1,598.4` / `24.1 / 30.3 ms`** | **`+11.3%` (`ITL -23.7%`)** | `12,630.9` | `0.0%` | **`238.9`** |

---

## 2. Track B — Issue `#565` Single-Slot Stall & Queue-Strand Hardening (`Codex Astra 6.3 high`, Card `5` + Card `0`)

Three confirmed failure paths fixed in `arcane/serve/universal_server.py` (zero C++/kernel edits; original native stall in `#565` did not reproduce on unmodified baseline — queue strand reproduced via controlled silent worker):
1. **Silent worker holds only engine lock forever:** Added configurable **`--stall-timeout` / `B70_SERVER_STALL_TIMEOUT`** (default `300 s`, includes silent prefill; nonblocking POSIX writes + complete-reply deadlines; Windows stdin stays blocking). On timeout, retires/closes worker, releases lock, fails waiters with `502`, and honors `--exit-on-replica-exhaustion` (`503` otherwise). Shutdown `b"Q\n"` write uses `_quit_write_deadline` bounded to `min(quit_timeout, _stall_timeout)` with zero recursive `_close_locked()` re-entry.
2. **Timed-out queued non-streaming clients still started full generations:** Added pre-`R` socket-EOF peek (`closing_clients`-safe) to skip abandoned waiters cleanly.
3. **Healthy draining worker retired prematurely at `15 s`:** Renews `--drain-timeout` / `B70_SERVER_DRAIN_TIMEOUT` only on complete numeric `@@TOK` records within finite remaining token budget.

- **Verification:**
  - `arcane/serve/test_single_slot_stall_565.py`: **`8/8 OK`** (`0.479 s`); full `arcane/serve` unittest discover: **`589/589 OK`** (`36.718 s`).
  - Card 5 (Track B): **`200/200`** hammer turns (`c=4` `48/48`, `c=8` `96/96`, incident `32/32 + 24/24`), live **`48.4 s` / `12,000`-token abort drain** survived under `15 s` idle setting, `0` GPU faults.
  - Card 0 (installed Wave-26C binary, `--slots 1 --mode balanced --mtp 2 --ctx 65536 --kv q8_0`, `B70_HOST_CACHE_MB=512`, `B70_SERVER_DRAIN_TIMEOUT=15`, `B70_SERVER_EXIT_ON_REPLICA_EXHAUSTION=1`): **`HAMMER_SMOKE ok=24/24 err=0 wall=45.1s`, `FOLLOWUP_OK finish=stop content='OK'`, `SMOKE_565_PASS=1`**.
