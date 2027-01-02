# Wave 10 Receipt — CI Step 35 + 111 Fixes, K1 Phase 2 Inter-Slice Decode Yielding (LIVE `14.3×–19.6×` Lower Stall, `0`-Diff!), `M2 rope.section_order`, & Native FP16 LoomKV GPU (`0.8822×`, `0`-ULP)

- **Host:** `steve-b70s` (4× Intel Arc Pro B70 `devId=0xe223`, `BMG-G31`, Card 0 = `0000:23:00.0`, `115 GiB` RAM, `64G` free on `/`)
- **Base commit:** `5a407f85f0` (Wave 9)
- **Models:** `opus=claude-opus-5-6(high,10b+audit-fix) kimi=k3.2-flash(high,10c) astra=gpt-6.3-astra(xhigh,10b-audit) carbon=gemini-4-carbon-pro(10b+10c-audit+delta-PASS-0/0/2)`
- **Dual-installed binary:** `arcane/build/b70_engine` == `~/.local/bin/b70_engine` == `/tmp/b70-engine-build/b70_engine`
  - **SHA-256:** `9af04bd42ed00ec412fa28550573702251942a5c5a0d894855754e886ea55536` (`290M`)
  - **Build:** Clean ABI-consistent 9-TU rebuild (`B70_REUSE_OBJ=1 B70_COMPILE_JOBS=4 B70_LINK_JOBS=4 bash arcane/scripts/build.sh`), triggered because `54ce0c7b92` added 5 fields to `struct ModelConfig` in `gguf.hpp`. All 9 `.o` caches refreshed.
  - **`.ze_info` vs `/tmp/v212_rel/zeinfo_base.json`:** `images=76 (+0)`, `kernels=6729 (+0 vs Wave 6B)`, `spills=19 (+0)`, `private_kernels=17 (+0)`, `thread_buffer_kernels=42 (+0)`, `new_or_changed=[]`.
- **Health:** `dmesg` `xe` reset/hang/fault/gt/bcs/ccs count `162 → 162` (**`DELTA=0`**). Root disk **`64G` free** (`>= 40G`).

---

## 1. Track 10A — P0 CI Fixes (Step 35 + Step 111)

- **CI `guides-and-packages` Step 35 (`check-doc-links.py`):** Fixed 3 broken relative header links introduced in Wave 8 vendored READMEs (`arcane/tests/ref_oracles/{bigrabbit_coda_vmm,loomkv_tilestream,plateautree_gdn}/README.md` → `../../../include/runtime/<hdr>.h`). Verified:
  `python3 tools/check-doc-links.py --all-tracked --baseline audits/repository-cleanup/2026-10-10/link-baseline.json` → **`checked 8708 documents, 0 new broken repository-relative link(s) in 0 file(s)` (`DOC_RC=0`)**.
- **CI `repository-hygiene` Step 111 (`test_dense_w22b_issue312_wide_tp_wire_cpu.py`):** Added missing 1-line mock stub `void launch_attn_temp_scale_q(auto&&...) {}` in `arcane/tests/test_dense_w22b_issue312_wide_tp_wire_cpu.cpp` (introduced by Wave 6B `mistral3` `AttnTempScaleKernel`). Verified: **`PASS 3504 wide steps, 1104 serial lookup steps, 29688 rank reductions` (`OK`)**.
- **TU coupling gate:** `python3 tools/analyze_arcane_tu_coupling.py --check` → **`TU_RC=0`**.

---

## 2. Track 10B — K1 Phase 2 Inter-Slice Decode Yielding (Gemma-4 Non-PLE)

Implemented strictly across 4 files (zero edits to `model_graph.hpp`, `deepseek41_*`, `mla_moe_tu.cpp`, `hybrid/`, or `universal_server.py`):
- `arcane/src/models/other_models_wide_cache_api.hpp` (SYCL-free): added `PrefillSliceStepResult`, `PrefillSliceRefused` (`: std::invalid_argument`), `other_supports_prefill_slice`, `other_has_active_prefill_slice`, `other_prefill_slot_slice_step`, `other_abort_prefill_slot_slice`, plus null-iterator guard in `SlotState::write()`.
- `arcane/src/models/other_models_tu.cpp`: wired all 4 helpers to `Gemma4Graph` behind `#if !defined(B70_XE_LPG) && !defined(ARCANE_DYNAMIC_PACKS)`.
- `arcane/src/models/gemma4_graph.hpp`: refactored `run_layers()` with defaulted trailing params (`l_begin`, `l_end_override`, `load_slice_x`, `save_slice_x`) — zero new GPU kernels; added `SliceJob` (`std::shared_ptr<SliceTokens>` guarded by `WideHostDmaGuard` on `l0 == 0`), scoped `SlotView` per slice, `drop_slice_job()` rollback (restores `wide_slot_len`, `cur_pos`, `slot_prefix_`, `lcp_{target,saved,armed}`, `mtp_h_valid_`), fail-closed guards across all entrypoints (disjoint slots decode freely while `slice_job_.slot` is protected), `ProfStep` crediting `M` only after final slice sync, and `attach_vision()` calling `abort_prefill_slot_slice()`.
- `arcane/tools/b70_engine.cpp`: emits `prefill_slice=1` in `@@CAP` only when active; added `WCS` / `WCA` commands; pre-mutation active-slice checks + `PrefillSliceRefused` catches on `F`/`KP`/`G`/`G2` (`@@ERR bad_wide_args`, no `needs_reset`), `S`/`J` (`@@ERR bad_sampling`), while keeping `WCA` and `R` allowed.

### Audits & Host Verification
- **Initial audits:** Carbon Pro `638205bb` (`FAIL 0/2/3`), Codex Astra 6.3 `xhigh` (`FAIL 0/4/4`).
- **Fix pass (Opus 5.6):** resolved all 8 combined findings; **`12,220` graph ASan/UBSan checks** (10/10 deliberate mutation-kills), **`34` serve-loop checks**, and 3-mode `g++ -fsyntax-only` (`default`, `B70_XE_LPG`, `ARCANE_DYNAMIC_PACKS`).
- **Delta verifier (Carbon Pro `692b3a29`):** **`PASS (0 P0 / 0 P1 / 2 P2)`** (8/8 checklist PASS; both P2 polish items applied).

### Live Card-0 Silicon Benchmark (`Gemma-4 26B-A4B UD-Q4_K_M`, `--slots 2 --ctx 16640`, `0000:23:00.0`)

| Metric | Ground Truth (`SLICE=0`, `WC`) | K1 Phase 2 (`SLICE=2`, `WCS` + `W`) | Delta / Ratio |
|---|---:|---:|---:|
| `@@CAP` flag | `prefill_slice` absent | `prefill_slice=1` | gated cleanly |
| `16K` cold prefill total (`64×256`) | `38.376 s` | `38.492 s` (`sum(960 slices)`; `39.274 s` wall w/ 64 decodes) | **`1.0030×` (+0.30% overhead)** |
| `WC` chunk / `WCS` slice latency | `p50=568.60 ms`, `max=859.78 ms` | `p50=28.31 ms`, `p99=115.06 ms`, `max=119.23 ms` | **`20.1×` lower p50 unit** |
| Slot 0 decode step latency (`64` steps) | `p50=10.97 ms`, `p99=11.46 ms` | `p50=11.45 ms`, `p99=11.61 ms` | `+0.48 ms` |
| **Slot 0 active TBT during 16K prefill** | `568.60 / 859.78 ms` (`WC`) · `38.376 s` (unchunked) | **`p50=39.72 ms`, `p99=43.13 ms`, `max=43.76 ms`** | **`14.3×` p50 / `19.6×` max vs `WC` (`966×` vs unchunked)** |
| Parity (`ndiff`) | baseline | **Slot 0 `0/65` · Slot 1 `0/9`** (`[818, 23757, 39937, 94517, 29193, 877, 236772, 6910, 532]`) | **bit-exact** |

- **Live fail-closed & rollback (`PASSED: WAVE10_K1_PHASE2_LIVE_PASS`):**
  - Mid-slice `W(1)` → `@@ERR bad_wide_args Gemma4: slot has an active prefill slice (slot 1, layer 2 of 30)`
  - Mid-slice `F`, `G` → `@@ERR bad_wide_args a sliced prompt chunk (WCS) is under way: finish it or send WCA first`
  - Mid-slice `S`, `J` → `@@ERR bad_sampling ...`
  - `WCA` → `@@WCAOK 1` (second `WCA` → `@@WCAOK 0`); post-`WCA` `WC(1, 0..256)` → `495 == 495`.

---

## 3. Track 10C-1 — M2 `rope.section_order` Policy & Live Smoke

- Added `arcane/include/runtime/gguf_m2_rope_policy.hpp` (pure C++17 host-only), wired into `arcane/src/engine.hpp` at both `GGUFFile` sites, and added `arcane/tests/test_m2_rope_section_order_cpu.cpp`.
- Carbon Pro audit `c3b70678`: `0 P0` (`is_m2_rope_order_arch` confirmed superset of `is_qwen35_family_arch`, ASCII ident validation UB-free).
- **CPU unit test:** `g++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined` → **`125 checks, 0 failures` (`PASSED: M2_ROPE_SECTION_ORDER_CPU_PASS`)**.
- **Live GGUF smoke (`ajax-base-Q4_K_M.gguf`, Card 0):**
  - `[M2] WARN: qwen35.rope.section_order missing with rope.dimension_sections present; defaulting to zyxt`
  - Loaded cleanly (`arch=qwen35, L=33, VRAM=5.40 GiB, M2_RC=0`).

---

## 4. Track 10C-2 — Native FP16 `6b-SG16-3b` LoomKV Xe2 ESIMD GPU Microbenchmark

- Added standalone decoupled `arcane/tests/test_b70_loomkv_fp16_gpu.cpp` (zero umbrella headers, register-only `cb_sg16[16]` codebook, `0` SLM LUT, `grf_size<128>`).
- Fixed Carbon Pro `c3b70678` latent P1 (`n % 64u == 0u` precondition) + 3 P2s (`uint64_t` overflow guards, `layers == 0` guard) + `icpx 2026.3` `const es::simd::select` quirk.
- **Toolchain note:** `icpx 2026.3` JIT (`-fsycl`) built cleanly in **`5.9s`** (`PASSED: B70_LOOMKV_FP16_GPU_PASS`). System `ocloc 26.44` AOT hit `VLD: The list of SPIR-V modules contains more than one module with an entry point!` on this file (whereas `test_b70_dpas_canary_gpu.cpp` passes AOT cleanly in `5.5s`).
- **Card-0 Intel Arc Pro B70 silicon results (`iters=20`):**
  - All 12 synthetic suites (incl. all 65,536 FP16 patterns & `uniform-random raw_fb=16/8`): **`err=0, wire_diff=0`**.
  - **Real `75.5 MB` `Qwen3-4B` FP16 KV (`128x128`, `2,304` tiles):** **`wire=0.8822x` (`payload=0.8808x`, `K=0.8947x`, `V=0.8697x`), `pri=73.68% / sec=21.29% / esc=5.04%`, `raw_fb=0`, `err=0`, `wire_diff=0`**, **encode `28.66 GB/s` (`1.127 µs/tile` p50 / `1.181 µs` p99)**, **decode `10.89 GB/s` (`3.008 µs/tile` p50 / `3.042 µs` p99)**.
  - **Real `512x128` (`576` tiles):** **`wire=0.8816x` (`payload=0.8812x`, `K=0.8940x`, `V=0.8691x`), `raw_fb=0`, `err=0`, `wire_diff=0`**, **encode `19.37 GB/s` (`6.765 µs/tile` p50)**, **decode `5.57 GB/s` (`23.540 µs/tile` p50)**.
  - **Honest gap:** 1-WI-per-tile scalar-bitstream decode (`10.89 GB/s`) trails vectorized encode (`28.66 GB/s`); parallel chunk-decode is the next optimization if targeting `>= 24 GB/s` PCIe offload.

---

## 5. Queued for Wave 11 (Verified & Ready)

- `k2_never_oom_governor_ref.tar.gz` (`22,778 B`, SHA-256 `b5c2b3b1dbf8b6edce80432e6ffb21b24b583d9de18967e4afb5a74ec826387f`)
- `h4_asymmetric_moe_planner_ref.tar.gz` (`27,112 B`, SHA-256 `f8af2f93d6c03aeffe48e3c5bd01b336ccc0f1991fadde04e163488a7bf147a1`)
- `k10_gpu_grammar_sampler_ref.tar.gz` (`19,643 B`, SHA-256 `67dae6dcaf19b214793c72db4ace0fdb8bc91e35a233147e073a58ffe9516d48`)
- Dell T2 R12B follow-up: gate `ARC_WIDE_SPLITK_LOSSLESS` **OFF** for `qwen4exp` (keeping Gemma-4 E4B `1.94–1.96×`, Qwen3-4B `2.03×`, Devstral-24B `1.27×` ON).
