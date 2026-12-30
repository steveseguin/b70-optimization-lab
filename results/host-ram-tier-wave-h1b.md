# Wave-H1B — Generalized `other_models_tu.o` `WR` + `HostKvChecksumSidecar` + `DenseGraph` Anonymous-RAM `PARK`/`UNPARK`

- **Date:** 2026-12-29 (UTC)
- **Host:** `steve-b70s` (`1× Intel Arc Pro B70`, `0000:43:00.0`, BMG-G31, `32 GiB`, `icpx 2026.3.0`, NEO `26.44.40734.11`)
- **Base commit:** `454b99cb6c` (Wave-H1A)
- **models:** `opus=track-b-cpp kimi=track-a-py+h1b-cpu-test astra=track-b-r2-aliasing-catch(filter-hit) carbon=scout+track-a-r4-pass+track-b-r2-pass`
- **playbook:** `updated(playbook/PATTERNS.md,playbook/hardware/intel-bmg-g31.md)`

## Summary

Wave-H1B generalizes checksummed multi-slot host-RAM prefix restore (`WR` + `HostKvChecksumSidecar`) to `DenseGraph` and `Gemma4Graph` without editing protected shared headers (`hc_glue.hpp`, `xe2_host_cache.hpp`, `device.hpp`, `deepseek41_*.hpp`, `mla_moe_tu.o`, `arcane/include/kernels/**`), adds warm anonymous-RAM `PARK`/`UNPARK` with per-16 MiB `XXH64` `SlabDigestTable` verification for single-card `DenseGraph` (plus `residency.py` / `universal_server.py` orchestration with `warm_ram_budget_mib=0` default), and diagnoses Intel NEO `1.18.40734`'s per-process `< 32 MiB` BO reuse cache behavior on `PARK`.

## Build, Spill & Static Gates

- **Incremental 2-TU build:** `B70_REUSE_OBJ=1 bash arcane/scripts/build.sh` rebuilt only `other_models_tu.o` and `b70_engine_main.o` (7 other TUs including `mla_moe_tu.o` reused).
- **Dual-installed binary SHA-256:** `6719ccf7091cb09bee647c57fd73a1293859fad7dc5412d5c1e86709755161f2` (`arcane/build/b70_engine` + `/home/steve/.local/bin/b70_engine`).
- **`.ze_info --baseline`:** `71/6423/19/17/42`, `new_or_changed=[]` (baseline `ca09ddbb…`, zero new spills/priv/tb).
- **Blueprint env gate:** `arcane_kernel_gate.py env-check --no-allowlist` → `ok: true (66/0/0/0/0)`.
- **TU coupling:** `tools/analyze_arcane_tu_coupling.py` exit `0`.

## Audits & Fixes

- **Track A (Python `residency.py`, `universal_server.py`, `test_park_residency_cpu.py`):** Carbon Pro R4 **`0/0/0 PASS`** after fixing R3 P1 (`_maybe_park()` keeping `"draining"` on `_mem_available()` exception) + R3 P2s/nits (`pool_stopped_by_unpark=(was_retired is False)` on `Exception`/`BaseException`, locked sanitized `ModelUnavailableError`, `last_unpark_was_retired` guarded inside `self.lock`, no double `"evicting idle model"` log, direct `UNPARK` broken/`_retired` check, `OverflowError` on huge timeout).
- **Track B (C++ `dense_graph.hpp`, `gemma4_graph.hpp`, `other_models_tu.cpp`, `other_models_wide_cache_api.hpp`, `b70_engine.cpp`):**
  - Carbon Pro R1 (`0/1/7 FAIL`) → fixed P1 (`EngineJson& json = *json_state` C++20 `[basic.life]/8` UB across `json_state.emplace` on `UNPARK`, replaced with `json_state->` / `*json_state` + `json_state.reset()` on `PARK`) and all 7 P2s (overflow saturation in `page_padded`/`anonymous_bytes`/`mem_available_bytes`, `plan_blobs` `>= kNoBlob`, `SlotState::write` null guard, `lcp_target` overflow guard, `reset_slot_prefix` helper, pointer nulling before `sycl::free`).
  - Moved `static_assert(hc_glue::ChecksSnapshots<DenseGraph/Gemma4Graph>)` into `other_models_tu.cpp` so `test_dense_w22b_issue312_wide_tp_wire_cpu.py` extraction marker stays intact.
  - Codex Astra 6.3 `xhigh` R1–R3 hit OpenAI server-side benign safety-filter false positives (`exit 1`); before exiting, R2 caught `forward_wide_batch_masked` `out_next_tokens` aliasing against `tokens`/`slots`/`pos_arr` in both `DenseGraph` and `Gemma4Graph` — fixed by saving `saved_tok`/`saved_slots`/`saved_pos` before `run_layers()`.
  - Carbon Pro R2 **`0/0/2 PASS`**; added portable `if (!path) return 0;` guard before `std::fopen(path, "r")` in `other_models_wide_cache_api.hpp`.

## CPU / Python Verification

- Track A Python suites (`test_park_residency_cpu` 31/31 + `host_ram` + `residency` + `phase3b_wire` + `ecosystem_bridges`): **`191/191 OK` (`16.803s`)**.
- `arcane/tests/test_other_models_h1b_cpu.cpp` (pure host C++20, zero SYCL, ASan+UBSan): **`229/229 PASS`**.
- `arcane/tests/test_ram_integrity_cpu.cpp` (ASan+UBSan): **`617/617 PASS`**.
- Extraction & regression suites: `test_dense_w22b_issue312_wide_tp_wire_cpu.py` **`PASS`** (`3504/1104/29688`), `test_gemma4_w24j_ring_wide_reject_cpu.py` **`PASS`**, `test_gemma4_w23c_exact_prefix_257.py` **`PASS`**, `test_lfm3_shortconv_and_dense_safety.py` **`PASS`**.
- *Gemma-4 note:* No local Gemma-4 GGUF is stored on `steve-b70s`; `Gemma4Graph` `WR`/checksum hooks were verified via `icpx` compile and CPU suites.

## Live Card-0 Verification (`Qwen3-4B-Q4_K_M.gguf`)

`--slots 4 --ctx 4096 --kv f16 --mode lossless --serve`, `B70_HOST_CACHE=1 B70_HOST_CACHE_MB=2048`, `ZE_AFFINITY_MASK=0`:

- `@@CAP`: `wide_cache=1 fork_kv=1 park=1 pci_bdfs=0000:43:00.0`; rollback `B70_OTHER_PARK=0` → `park=0`, `PARK` → `@@ERR no_park`.
- **Multi-slot `WR` warm host-RAM KV restore** (`192` tokens, *warm restore only — never prefill speed*):
  - `RAM_INTEGRITY=1`: **`5.80 ms`**, `12/12` `0-ULP` exact vs cold (`2a345d88920b88277e4b1f033c6ec25903824e84b63774769c488244e523dc3d`).
  - `RAM_INTEGRITY=0`: **`2.09 ms`**, `12/12` `0-ULP` exact (same SHA-256).
- **`PARK` / `UNPARK`** (`2,491,768,832 B` = `2,376 MiB` private anonymous RAM, `cold_load = 2.07 s`):
  - `RAM_INTEGRITY=1`: `park_ms = 1443.43 ms`, **`unpark_ms = 757.15 ms`**, `16/16` `0-ULP` exact pre==post (`eb01fb443f5a2fcb92640a5dabf57abe906ef08d3aa1a7105236aa524bf8a6df`).
  - `RAM_INTEGRITY=0`: `park_ms = 1450.68 ms`, **`unpark_ms = 741.94 ms`**, `16/16` `0-ULP` exact pre==post (same SHA-256).
- **Safety:** `swap_delta_kib = 0` (`3,124,388 → 3,124,388`), `TOTAL_NEW_GPU_FAULTS = 0` (`3 → 3`), Card 0 returned to `44 MiB` idle on exit.

### Honest NEO `< 32 MiB` BO-Cache VRAM Disclosure

- `SYCL_UR_TRACE=2` confirmed **`485/485` `urUSMFree` + `1/1` `urContextRelease`** (zero leak in `DenseGraph` or `b70_engine`).
- Across 3 consecutive `PARK`/`UNPARK` cycles, VRAM stayed completely flat: parked `2,631 / 2,634 / 2,632 MiB`, unparked `4,976 / 4,984 / 4,985 MiB`, exit `44 MiB` (KV allocations `>= 32 MiB`, `-2,238 MiB`, returned immediately to Xe KMD).
- Cross-process co-residency confirmed Intel NEO `libze_intel_gpu.so.1.18.40734` retains freed `< 32 MiB` per-layer weight BOs (`~2.24 GiB` `drm-resident-vram0`) in the process reuse cache until process exit (`A_loaded=4869, A_parked=2631, A_parked+B_loaded=7455, after_B_exit=2631, idle=44`).
- Because `warm_ram_budget_mib` defaults to `0` (`PARK` opt-in) and `residency.py` budgets from real `_vram_free()`, this is safe as-is. Future improvement: allocate weights inside `>= 64 MiB` contiguous slabs so `PARK` releases full weight VRAM to Xe KMD.
