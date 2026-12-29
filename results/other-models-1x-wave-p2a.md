# Wave-P2A — Other-Models (`other_models_tu.o`) Batched Single-Launch `fork_slot_kv` + `WC`/`WN` + `FK`

- **Date (UTC):** 2026-12-29
- **Base commit:** `15c68e1263` (Wave-P2B, rebased over upstream Wave-73A `b914fdd817`)
- **models:** `opus=impl kimi=none(track-b-p2b) astra=r1+r2+r3-xhigh-audit(PASS) carbon=scout+r1+r2-audit`
- **playbook:** `updated(playbook/PATTERNS.md)`

## Scope (7 files; zero edits to `arcane/include/**`, `deepseek41_*.hpp`, `mla_moe_tu.o`, `model_graph.hpp`, `muse_*`)
- `arcane/src/models/other_models_wide_cache_api.hpp` (new) — SYCL-free `fork_kv` validation/planning (`check_args`, subtraction-form `uint64_t` overflow-safe `make_plan`, `find_span`, `item_offset`) + engine bridge declarations (`other_supports_fork_slot_kv`, `other_fork_slot_kv`).
- `arcane/src/models/dense_graph.hpp` — `ForkKvBroadcastKernel<T>` (`uint4` + `uint16_t`, `grf_size<128>`, `sub_group_size<16>`, zero subgroup shuffles, device-memory descriptors in dead `d_x` scratch, alias-safe `std::memcpy` load/store, pre-mutation `q.is_in_order()` check), `SlotView`, `WC`/`WN` overrides, `fork_slot_kv`. Merged cleanly with Wave-73A `ProfStep`/`ProfSection`.
- `arcane/src/models/gemma4_graph.hpp` — `SlotView`, `WC`/`WN` (staging `saved_slots`/`saved_pos` before writing `out_next_tokens`), `fork_slot_kv` skipping `!lw.has_kv` shared-KV layers, VMM `ensure_vmm_kv(dst, n_pos)` pre-mapping, `wide_slot_floor` SWA rewind/re-fork guards (also wired into `hc_after_restore`, `hc_before_restore`, `reset`).
- `arcane/src/models/other_models_tu.cpp` — Fail-closed `#if !defined(B70_XE_LPG) && !defined(ARCANE_DYNAMIC_PACKS)` dispatch.
- `arcane/tools/b70_engine.cpp` — `@@CAP fork_kv=%d`, `FK <src> <n_pos> <dst0,dst1,...>` handler (capped `parse_wide_tokens(..., kMaxDst)`, `json.active()`/`needs_reset` guards, `slot 0` sync), `WC` setting `pending_tok = -1` on `slot == 0`. Broad `WC`/`W`/`WM`/`WN` `invalid_argument`/`out_of_range` catches removed so DeepSeek/Qwen4 post-mutation throws still hit `failed(e)` (`needs_reset = true`).
- `arcane/tests/test_other_fork_kv_cpu.cpp` (new) — `96,528 passed, 0 failed` (`-Wall -Wextra -Werror`).
- `playbook/PATTERNS.md` — Merged batched single-launch `ForkKvBroadcastKernel` + `SlotView` + SWA restore-floor pattern.

## Binary, `.ze_info` & Audits
- **Dual-installed SHA-256:** `762729616df091e724ece11e35c7dda56be6663dc4b673d37c18196d44f73a4d` (`arcane/build/b70_engine` + `~/.local/bin/b70_engine`; `arcane -> b70_engine` preserved; Wave-P1B backup `7ce0cec1…` at `/tmp/wave_p2/backup/b70_engine_wave_p1b`).
- **`.ze_info --baseline`:** `images=71 (+0), kernels=6423 (+2), spills=19 (+0), private=17 (+0), thread_buffer=42 (+0), new_or_changed=[]`.
- **`env-check --strict-allowlist`:** `ok: true` (`scanned=65, total_env_headers=22, mutable_sites=7, violations=[], stale_allowlist=[]`).
- **`icpx -fsyntax-only`:** `PASS_XE2`, `PASS_LPG`, `PASS_DYN`, `PASS_MAIN`.
- **Audits:** Carbon R1 `adb915ce` (`0/0/6` PASS) + Astra R1 `task-23157` (`0/4/5` FAIL) → all 4 P1s folded → Carbon R2 `ab36c56e` (`0/1/4` FAIL) + Astra R2 `task-23208` (`0/1/2` FAIL) converged on 1 P1 (`WC`/`W` broad catches) → fixed + `is_in_order()` moved pre-mutation + `#include <cstring>` + overflow test tightened → **Astra R3 `task-23257` (`0/0/1`, `VERDICT: PASS`)**, final P2 fixture (`0x20000000u → 18u`) folded & re-verified `96,528/0`.

## Live Card-0 Smoke (`Qwen3-4B-Q4_K_M.gguf`, `--slots 8 --ctx 4096 --kv f16 --mode lossless`)
- **`@@CAP`:** `fork_kv=1`, `slot_chunk=1`, `wide_mask=1`, `cancel=1`, `json_schema=1`.
- **Shared prefix (`80` tok, `WC 0 0 0`):** `73.85 ms`.
- **`FK 0 80 1,2,3,4,5,6,7`:** first call `1.43 ms`, **warm steady-state `0.41 ms` (`410 µs`)**.
- **Exact `0-ULP` parity (identical suffix across all 8 slots vs serial single-slot):** `all_slots_match_s0=true`, `s0_matches_serial=true` (`16/16` exact token match).
- **Refusal checks (`7/7`):** `ok=true` (self, dup, oob, `n_pos > len`, empty dst, `n_pos == 0`, `>16` dst).
- **8-language distinct fan-out:** `distinct_outputs=8`, `agg_tok_s=257.45 tok/s` (`decode_15steps_ms=466.12 ms`; smoke fed suffixes via 8 separate `WC` calls = `231.62 ms`, while Wave-P2C feeds suffixes in lockstep via `WN`!).
- **Rollback `B70_OTHER_FORK_KV=0`:** `fork_kv=0`, `@@ERR no_fork_kv`.
- **Health:** `stderr_faults=[]`, `journal_new_gpu_faults=0`, **`LIVE_SMOKE_P2A=PASS`**.
