# Wave 13 Receipt (`steve-b70s`): CI Step 130 Fix, K3/K4/K5/I5/I4/I6 Ref Oracles, Qwen4 K1 Phase 2 (`WCS`/`WCA` + `has_ple` Live on `Agent-Venus`), NemoChonk K6 Audit

- **Host:** `steve-b70s` (4× Intel Arc Pro B70 `devId=0xe223`, `BMG-G31`, `128 GiB` VRAM; Card 0 = `0000:23:00.0`, `115 GiB` RAM, `32` cores)
- **Toolchain:** `icpx 2026.3.0`, `ocloc 26.44.40734.11`, driver `1.18.40734+11`
- **Base:** `0f2df9a3ec` (Wave 12), rebased onto `e85a684492` (`origin/main`)
- **Mandatory Wave Stamp:** `models: opus=claude-opus-5-6(high,13b) kimi=k3.2-flash(high,13a) astra=gpt-6.3-astra(xhigh,13a+13b) carbon=gemini-4-carbon-pro(13c-scout+13a+13b+delta) neon=self(step130-fix,13c-bench,1tu-build,13b-live,gates,ship)`
- **Scope Guardrails:** Zero edits to `deepseek41_*`, `mla_moe_tu.cpp`, `hybrid/`, `universal_server.py`, `GGML_MXFP8 = 43`, `/tmp/v212_final/out/`, `/tmp/v212_rel/zeinfo_base.json`, or shared kernel headers (`xe2_ops.hpp`, `xe2_gemv.hpp`). Zero `.ikcvec`/`.bin` files committed.
- **Health:** `dmesg` `xe` fault/reset/hang count `162 → 162` (`DELTA=0`); root disk free `64G` (`>= 40G` floor).

---

## 1. CI Step 130 Fix (`repository-hygiene #3841/#3842`)
- **File:** `arcane/tests/test_windows_portability_cpu.py`
  - Updated `L492-505` to match `arcane/scripts/make-release.sh:341-346` (`tts_browser_demo.html` 3-entry `examples` loop).
  - Added `inline int _putenv_s(...)` and `inline DWORD GetModuleFileNameA(...)` stubs at `L604-605` under `-D_WIN32 -DSIMULATED_WIN32` (matching `arcane/include/runtime/platform.hpp:79,89`).
- **Verification:** `python3 -m unittest arcane/tests/test_windows_portability_cpu.py` → **`Ran 18 tests in ... OK`**.

---

## 2. Track 13A — K3, K4, K5, I5, I4, I6 Reference Oracles Vendored
- **New headers (`arcane/include/runtime/`):** `k3_wddm_oracle.h`, `k4_moe_streaming.h`, `k5_s8x8_guard.h`, `ikc_exl3_verify.h`, `ikc_legacy_ocpmx.h`, `ikc_flagship_ops.h`.
- **New test harnesses (`arcane/tests/ref_oracles/`):** `k3_wddm_batch_and_cache/`, `k4_b580_moe_streaming/`, `k5_s8x8_prefill_guard/`, `ikc_exl3_mul1_verify/`, `ikc_legacy_ocpmx/`, `ikc_flagship_ops/`, plus unified runner `arcane/tests/test_wave13_ref_oracles.py`.
- **Reconciliation & Fixes:**
  - `K3`/`K4`/`K5`/`I5`: vendored byte-identical.
  - `I6` (`ikc_flagship_ops.c:3194-3195`): fixed Clang `-Wsign-conversion` with explicit `(uint32_t)` cast (`0` warnings, `nm -u=[]`).
  - `I4` (`ikc_legacy_ocpmx.{h,c}`): renamed planar SoA layout to `soatile16`, prefixed colliding public symbols `ikc_lo_*` (`0` collisions with `ikc_core.h`/`ikc_xetile16.h`), added fail-closed `ikc_lo_dtype_to_xetile16_type` (`MXFP8=44u`) and `ikc_lo_dtype_to_ggml_type` (`MXFP8=43u`) bridges, fixed Carbon Pro ILP32 P1 (`uint64_t` range checks before `size_t` cast at `ikc_vec_parse_case:2596` and `ikc_vec_validate_pack:2650-2666`), and fixed Astra P2 #4 (require 32 descriptor bytes before `h.toc_offset`, reject nonzero `e.golden_f64_offset` when `e.golden_f64_bytes == 0u`, and bail out in `test_ikc_legacy_ocpmx.c` on header/case parse errors before forming pointers).
- **Verification:** `python3 -B arcane/tests/test_wave13_ref_oracles.py` → **`Ran 7 tests in 20.111s OK`** (`533,657` C99 ASan+UBSan checks, `0` failures: `k3=237,972`, `k4=265`, `k5=19,059`, `i5=4,096`, `i4=259,539`, `i6=12,726`; GCC freestanding `nm -u=[]` for all 6; Clang strict `-Wconversion -Werror` `i4=[]`, `i6=[]`; C99 & C++17 co-include + `16×256` `xetile16_v0` delegation `50/50` each).

---

## 3. Track 13B — Qwen4 K1 Phase 2 (`WCS`/`WCA` + `has_ple` Support)
- **Modified files:** `arcane/src/models/qwen4_wide_cache_api.hpp` (`#include <cstdint>` only), `arcane/src/models/qwen4_tu.cpp`, `arcane/src/models/qwen4_graph.hpp`, `arcane/tools/b70_engine.cpp`.
- **New test:** `arcane/tests/test_qwen4_k1_phase2_slice_cpu.cpp`.
- **Design:**
  - Extends `WCS`/`WCA` layer-sliced prefill to `has_ple` Qwen4 models (`Agent-Venus-35BA3B-IQ2_S.gguf`, `ple.layers=[1]`, `16` heads, `n_trunk=40`): slice 0 spans `min(max(prefill_layer_slice_, slice_ple_end()), n_trunk)` (`2` for Venus), stages PLE identically to `run_prefill_chunk()` (including compacted PLE ring path `M=256..512, ple_n_heads <= 16`), and drains `q`, `ple_ring`, `ple_pool`, and `ple_ev_valid[0]` before yielding.
  - Lazy stash/backup buffers (`d_slice_res_stash`, `d_slice_xn_stash`, `d_slice_conv_backup`, `d_slice_ssm_backup`, `d_slice_ple_conv_backup`) owned by `devs[0].allocs`; `pos0 > 0` backs up & restores GDN + PLE recurrent state on `WCA`/error; `pos0 == 0` zeroes only in slice 0 & on drop.
  - Shared `kQwen4ActiveSliceText` refusal prefix so refused `W`/`WN`/`WM`/`WC`/`WR`/`F` never force reset or disturb active slices.
- **Audit Fixes Applied (Astra 6.3 `xhigh` + Carbon Pro + Carbon Pro Delta):**
  - **Astra P1 + Carbon P2 #3:** Added `qwen4_abort_prefill_slot_slice_checked(g, &rollback_failed)` and `bool drop_slice_job() noexcept`; `b70_engine.cpp` refreshes `eng.cur_pos` on abort and sets `needs_reset = true` (`@@ERR failed WCA: recurrent state rollback failed; send R`) when rollback fails instead of reporting `@@WCAOK 1`.
  - **Carbon Pro Delta P1:** Guarded `ple_ev_valid[0] = 0` in `drop_slice_job()` with `has_ple && drained && !ple_ev_valid.empty()` (fixing empty-vector deref UB on `!has_ple` models) and updated the CPU test mock so `ple_upload_evs`/`ple_ev_valid` start empty when `!has_ple` (also guarded mock `pass()` line 414).
  - **Astra P2 #1:** Moved `refuse_active_slice(...)` ahead of continuity validation in `prefill_slot_chunk()`, `forward_wide_batch_impl()`, and `forward_wide_batch_mtp()`.
  - **Carbon P2 #1/#2/#5:** Added checked overflow arithmetic (`mul_ok`/`add_to`) in `ensure_slice_buffers()`, fixed `keep_lcp_target` on `pos0 == 0` abort, and added `json_active()` / `!devs[0].q.is_in_order()` to `log_prefill_layer_slice()`.
  - **Honest P2 Follow-Up Logged:** Astra P2 #2 noted a conditional FP16 saturation parity edge case (`|x| >= 65504`, `65536 → inf` vs `65504`) at Q8 slice boundaries with `M >= 33` between `xe2_ops.hpp:3759-3764` and `xe2_gemv.hpp:2762-2765`. Left untouched in Wave 13 to avoid editing giant shared headers; live Card-0 Venus verified `ndiff=0` in both Balanced and Lossless modes.
- **CPU Verification:** `g++ -std=c++20 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined arcane/tests/test_qwen4_k1_phase2_slice_cpu.cpp` → **`PASS: 1859/1859 checks`**.
- **Incremental Build & `.ze_info` Audit:**
  - `B70_REUSE_OBJ=1 bash arcane/scripts/build.sh` → **`BUILD_RC=0`** (`291M`, `6/8` GPU TUs reused; rebuilt `qwen4_tu.o` + stale `other_models_tu.o` from Wave 11 rebase `be43863e91` + host-only `b70_engine_main.o` w/ 0 warnings).
  - `arcane_zeinfo.py --baseline /tmp/v212_rel/zeinfo_base.json /tmp/b70-engine-build/b70_engine` → **`ZEINFO_RC=0`**, `images=76`, `kernels=6729`, `spills=19`, `private_kernels=17`, `thread_buffer_kernels=42`, **`new_or_changed=[]`**.
  - **Dual-Installed Binary SHA-256** (`/tmp/b70-engine-build/b70_engine` == `arcane/build/b70_engine` == `~/.local/bin/b70_engine`):
    `e440d4e5baf30572287dcbb5ec48a4c4df026af721d5cd59b87f6007b7715c98`.

### Live Card-0 `Agent-Venus-35BA3B-IQ2_S.gguf` K1 Phase 2 Results
(`--card 0 --slots 2 --ctx 8192 --mtp 0 --serve`, `B70_WIDE_SLOT_CTX=5120`, `VRAM=12.33 GiB`, `10.71s–10.87s` load, `dmesg xe 162→162`, `W13_QWEN4_K1_P2_LIVE_PASS`)

| Check | Result |
|---|---|
| `@@CAP prefill_slice` | absent (`SLICE=0`) vs `1` (`SLICE=2`), first slice `next_layer=2/40` (covers PLE layer 1) |
| Balanced `512×2 = 1024` tok (`M=512` compacted PLE ring + `pos0=512` continuation) — Slot 0 parity | **`ndiff=0/65`** |
| Balanced `512×2 = 1024` tok — Slot 1 parity | **`ndiff=0/9`** |
| Slot 0 inter-token TBT (`WC` baseline) | `p50=9.83 ms` / **`p99=573.01 ms`** / **`max=578.86 ms`** (`raw W p50=9.82 ms`, `WC p50=328.74 ms`) |
| Slot 0 inter-token TBT (`WCS SLICE=2`) | `p50=28.96 ms` / **`p99=64.38 ms` (`8.90×`↓)** / **`max=70.43 ms` (`8.22×`↓)** (`raw W p50=9.92 ms`, slice `p50=20.36 ms`, `max=60.29 ms`, `n=40`) |
| Fail-closed refusals during active `WCS` (`W(1)`, `WC@128`, `F`, `G`, `S`, `J`) | **`PASS`** (all rejected, active slice intact, no reset needed) |
| `WCA` rollback (`pos0 == 0`) | **`EXACT`** (`tok=83`) |
| `WCA` rollback (`pos0 > 0`, `pos0 = 128`, GDN + PLE state) | **`EXACT` (`ndiff=0/9`)** |
| Lossless smoke (`256`-tok chunk, `SLICE=2` vs `0`) | **`ndiff=0/5`** (`20` slices) |

*(Note: `/mnt/raid-models` is NTFS-3G `fuseblk`; an initial `512×8=4096` attempt stalled on random cold PLE reads and was scaled to `512×2=1024` to stay fast while still exercising the `M=512` compacted PLE ring and `pos0=512` continuation.)*

---

## 4. Track 13C — NemoChonk MXFP4 K6 Audit (`ALREADY_BRANCHLESS_NO_CHANGE`)
- Carbon Pro scout (`38f79a79`): `nemochonk_ops.hpp:201-206` (`mxfp4_code_top` + `e8m0_half`) already matches K6's branchless 3-op FP32 SWAR, handles `e8m0 >= 129`, and intentionally preserves `0xFF → 2^127` per `llama.cpp b12588` (`ggml_e8m0_to_fp32_half`). Swapping K6's `0xFF → qNaN` would break `run_edge_scale_tests`. `xe2_gemv.hpp` already uses branchless `0xC8643210u` register-LUT behind 17 B byte loads.
- Live Card-0 `test_nemochonk_mxfp4_xetile16_gpu.cpp` baseline (`14.436s`): **`NEMOCHONK_MXFP4_XETILE16_GPU_PASS checks=311 fails=0`**, `pack 1.86×` (`0.0148→0.0080 ms`), `up M1/M8/M64 = 3.06× / 6.53× / 11.08×`, `down M1/M8/M64 = 2.20× / 4.38× / 7.28×`.

---

## 5. Wave 14+ Queued Kits (SHA-256 Verified, Not Yet Vendored)
- `m8_dory2_looped_gdp_ref.tar.gz` (`57953982...`)
- `m9_nemotron_h_mamba2_ref.tar.gz` (`279594dc...`)
- `k13_launch_budget_and_kl_gate.tar.gz` (`ba105fb1...`)
- `seam_tensorbridge_ref.tar.gz` (`acf14c18...`)
- `m7_tier1_presets_and_loop_breaker.tar.gz` (`185d1d56...`)
- `i2_ikc_audit_pack_cli.tar.gz` (`d2f44a1f...`)
- `spec_wave14_vendor_reconciliation_2027.md` (`a3983b27...`)
- Follow-ups: `test_k10_gpu_sampler.c` MSVC `C4127`/`C4310` fix; Astra P2 #2 conditional FP16 saturation parity edge case (`xe2_ops.hpp` vs `xe2_gemv.hpp`).
