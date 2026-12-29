# Wave-P1B Receipt — Muse Glimmer 1.5 Multi-Slot `WR` Burst-LCP Prefix Reuse & `WS` Per-Slot Sampling (`slots_ > 1`, Zero New GPU Kernels)

- Date: `2026-12-29` (UTC) · Host: `steve-b70s` Card `0` (`0000:43:00.0`) · Base commit: `dcebfbca64` (Wave-P1A) · Model: `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` · KV cache: full 16-bit precision (`f16` for Lossless parity; full 16-bit KV untouched).
- **Verdict: `functional_verification: PASS`**, **`TOTAL_NEW_GPU_FAULTS=0`** (`journal_new_gpu_faults=0`, `journal_fault_hits=[]`), **`TOTAL_STDOUT_FAULTS=0`** (`total_stdout_faults=0`, all per-section `stdout_faults=[]`).
- models: opus=impl+r1-fix kimi=tests+r1-fix+r3-fix+receipt astra=r1+r2+r3-xhigh-audit carbon=scout+r1+r2+r3-audit
- playbook: updated(playbook/PATTERNS.md)
- Machine-readable receipt: [`results/muse-glimmer-1x-wave-p1b.json`](muse-glimmer-1x-wave-p1b.json). Raw live smoke JSON: `/tmp/wave_p1b/live_smoke_p1b.json`.

## 1. Scope, Binary, Build & `.ze_info --baseline`

- **Scope:** Muse Glimmer 1.5 `slots_ > 1` **`WR` burst-LCP prefix reuse** and **`WS` per-slot sampling**. **Zero new GPU kernels** and **zero edits** to `arcane/include/**`, `deepseek41_*.hpp`, `mla_moe_tu.o` source, or `model_graph.hpp`.
- **Binary:** Clean 2-TU incremental rebuild (`muse_tu.o` + `b70_engine_main.o`, all 7 other TUs reused, `BUILD_P1B_EXIT=0`). Dual-installed to `arcane/build/b70_engine` and `/home/steve/.local/bin/b70_engine` (`arcane/build/arcane -> b70_engine` symlink preserved), SHA-256 **`7ce0cec1e5acaffc8e3a5cf4c979d38cffe70ddec061a423594667242bd2bdb9`**, size **`293,241,968` bytes**. Wave-P1A backup binary saved at `/tmp/wave_p1b/backup/b70_engine_wave_p1a` (SHA-256 `9d3df4a13267072295ba3b3355507d10e024a5370963fb38db78936a1dc5fd9d`).
- **`.ze_info --baseline`** (`/tmp/wave_p1b/zeinfo_p1b.log`, baseline SHA `9d3df4a1…9d`):
  - `images=71 (+0)`, `kernels=6421 (+0)`, `spills=19 (+0)`, `private=17 (+0)`, `thread_buffer=42 (+0)`, **`new_or_changed=[]`**.
- **Changed files (7 total):**
  - New (3, untracked in `git diff`): `arcane/src/models/muse_wide_cache_api.hpp`, `arcane/tests/test_muse_wide_cache_cpu.cpp`, `arcane/serve/test_muse_wide_sampling_serve.py`.
  - Modified (4, `git diff --stat dcebfbca64`: 4 files changed, `710 insertions(+)`, `158 deletions(-)` — `git diff --stat` on a commit lists tracked modified files only): `arcane/src/models/muse_glimmer_graph.hpp` (`+479/-126`), `arcane/src/models/muse_tu.cpp` (`+37/-0`), `arcane/tools/b70_engine.cpp` (`+59/-4`), `arcane/serve/universal_server.py` (`+135/-28`).

## 2. Mechanisms & Safety Invariants

- **`WR` burst-LCP prefix reuse (`wide_cache`):** Restores a host-cached longest-common prefix into a wide slot (`WR`) so multi-slot turns sharing a system/context prefix skip re-prefilling the shared span and evaluate only the suffix. Gated by capability `wide_cache=1` (requires `B70_HOST_CACHE` enabled); when `B70_HOST_CACHE=0`, capability `wide_cache=0` is advertised and `WR` fails closed with `@@ERR no_wide_cache`.
- **SWA restore-floor rewind invariant:** Restoring a host prefix of `pos` tokens into a sliding-window ring loads only `[live_lo(pos - 1, window), pos)`; ring rows before `restore_floor = live_lo(pos - 1, window)` may still belong to an earlier request. `check_restore_floor` (`restore_floor_ok`) rejects any subsequent rewind to `target_pos > 0` with `live_lo(target_pos, window) < restore_floor` *before* mutating slot state or launching GPU work; rewinds to `pos == 0` (restart) clear the floor to `0`.
- **`WS` per-slot sampling (`wide_sampling`):** Advertises `wide_sampling=1` in `@@CAP`; sets or resets sampling parameters (`temperature`, repetition penalty, etc.) independently per wide slot via acknowledged `WS <slot> ...` / `WS <slot> reset` commands until the next `WS` or `R`. Invalid parameters and out-of-range slots fail closed with `@@ERR bad_sampling` without desyncing the pipe. Mid-slot `WS` requires a complete sampling/repetition history (fails closed with an exception if unavailable rather than sampling on truncated history).
- **Server wire & affinity correctness (`universal_server.py`):**
  - Per-slot `WS` parameters are sticky on the engine until the next `WS` or `R`, whereas exclusive `F`/`G` transactions run greedy on their own (skipping `S`) and `KP` can reuse a live VRAM prefix without sending `R`. Before exclusive `F`/`KP` paths (JSON schema/grammar, images, non-wide fallback), the server therefore sends **acknowledged `WS` resets before clearing host sampling mirrors**, so stale per-slot sampling left on the engine cannot silently contaminate later greedy wide-slot requests once the host mirror says greedy.
  - **Post-affinity revalidation:** when multi-replica prefix affinity moves a request (`pool.acquire(prompt_ids, ...)`), sampling support is revalidated via `validate_sampling(replica)` against the **final destination replica** before HTTP headers are committed.
  - Slot histories pre-reserve append capacity (`reserve_slot_histories` / `reserve_append`) before decode so `push_back` growth cannot throw mid-batch after partially advancing slot state.

## 3. Tests & Static Gates

- **Host `g++` tests:**
  - `test_muse_wide_cache_cpu`: **`577/0`** (`logic=536`).
  - `test_muse_multislot_cpu`: **`3,339,564/0`**.
  - `test_muse_2ao_fp4_wiring_cpu`: **`1,173/0`**.
- **`icpx -fsyntax-only` (`-j1`):** **0 errors** across all three flag configurations — default Xe2, `-DB70_XE_LPG`, and `-DARCANE_DYNAMIC_PACKS` — on both `arcane/src/models/muse_tu.cpp` and `arcane/tools/b70_engine.cpp`.
- **Python serve tests:**
  - `test_muse_wide_sampling_serve.py` + `test_universal_server.py`: **`222/222 OK`**.
  - Concurrency stress on `test_slot_switch_sampled_back_to_greedy_resets_ws` under `sys.setswitchinterval(1e-6)`: **`200/200`** passed (post-fix).
- **`arcane_kernel_gate.py env-check --strict-allowlist`:** `ok: true` (`scanned=89`, `total_env_headers=65`, `mutable_sites=12`, `violations=[]`, `stale_allowlist=[]`).

## 4. Independent Audits (3 Rounds) & Deferred Non-Blocking P2s

- **Round 1:**
  - Carbon Pro (`7aed1a12`): `P0=0 P1=1 P2=4` **FAIL**.
  - Codex Astra 6.3 `xhigh` (`task-22655`): `P0=0 P1=4 P2=9` **FAIL**.
  - Resolution: all C++ and Python P1/P2 findings folded.
- **Round 2:**
  - Carbon Pro (`a4de954d`): `P0=0 P1=0 P2=1` **PASS**.
  - Codex Astra 6.3 `xhigh` (`task-22690`): `P0=0 P1=1 P2=6` **FAIL**. All 4 C++ P1s from the combined reviews verified closed; the sole remaining P1 was post-affinity sampling revalidation in `universal_server.py` (fixed).
- **Round 3 (targeted delta):**
  - Carbon Pro (`4ac009b7`): `P0=0 P1=0 P2=4` **PASS**.
  - Codex Astra 6.3 `xhigh` (`task-22731`): `P0=0 P1=0 P2=2` **FAIL** — flagged a reproducible **test-only** release-wait race in `test_slot_switch_sampled_back_to_greedy_resets_ws:396-399`; fixed and verified **`200/200`** under `sys.setswitchinterval(1e-6)`. All P0/P1 findings across all three rounds are closed (`P0=0, P1=0`).
- **Intentionally deferred non-blocking P2s (documented, none affecting correctness/safety on live paths):**
  1. Post-greedy-HC-OOM mid-slot `WS` refusal edge case in `muse_glimmer_graph.hpp:3725-3734` — **fails closed safely** (throws `"Muse: slot history unavailable for mid-slot sampling"`, no state corruption or wrong sampling).
  2. Forced-OOM runtime fault-injection tests in `test_muse_wide_cache_cpu.cpp` (host allocator OOM branches not fault-injected in unit tests; code paths fail closed via `bad_alloc` handling).
  3. Stale ignored-sampling warning nuance after a reverse prefix-affinity move onto a sampling-capable replica (warning text nuance only; **sampling executes accurately** on the final replica).
  4. Direct `#include <new>` IWYU hygiene nit in `b70_engine.cpp` (`<new>` is already transitively included via `platform.hpp:14`).

## 5. Live Card-0 Verification (`/tmp/wave_p1b/live_smoke_p1b.json`)

All runs on `steve-b70s` Card 0 (`0000:43:00.0`), `B70_PROF=0` in serve harness, model `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf`. Safety: **`TOTAL_NEW_GPU_FAULTS=0`** (`journal_new_gpu_faults=0`, `journal_fault_hits=[]`), **`TOTAL_STDOUT_FAULTS=0`**.

### 5.1 Multi-Slot Burst `WR` Prefix Reuse (`slots=4`, `ctx=16384`, Balanced, `wide_cache=1`, `wide_sampling=1`)

Load time `8.56 s` (engine banner `7.51s`, `VRAM=10.82 GiB`, `slots: 4 of 16384 tokens, K/V 1.43 GiB`). Slot-0 warmup/cold/warm `WC` and cross-slot `WR` hits:

| Metric | Wire line | Wall time / detail |
|---|---|---|
| Slot 0 initial `WC` (cold seed + fill) | `@@WCOK -1 112.26 \| @@WCOK 38468 51.25` | `452.12 ms` total wall |
| Slot 0 warm `WC` (wide_cache enabled) | `@@WCOK 38468 99.20` | `319.92 ms` total wall |
| Suffix `WC` lines | `@@WCOK 38468 41.34`, `@@WCOK 38468 41.73`, `@@WCOK 6394 41.59` | — |
| `WR` slot 0 (resident seed) | `restored=0`, `target=564` | `wr_ms=0.0` (`prompt_len=573`, `tail_len=573`) |
| `WR` slot 1 hit | `restored=564`, `target=0` | **`wr_ms=11.92 ms`** (`prompt_len=573`, `tail_len=9`) |
| `WR` slot 2 hit | `restored=564`, `target=0` | **`wr_ms=12.14 ms`** (`prompt_len=573`, `tail_len=9`) |
| `WR` slot 3 hit | `restored=564`, `target=0` | **`wr_ms=11.61 ms`** (`prompt_len=574`, `tail_len=10`) |

Slots 1–3 each restored **`564` shared prefix tokens out of `573`/`574`** via `WR` in **`11.61–12.14 ms`**, leaving only **`9–10` suffix tokens** to prefill instead of re-prefilling 573–574 tokens per slot.

### 5.2 `B70_HOST_CACHE=0` Refusal & Warm `WC` Parity

With `B70_HOST_CACHE=0`: capabilities report `wide_cache=0`, `wide_sampling=1`, `host_cache=0`; `WR` fails closed with **`@@ERR no_wide_cache`** while normal `WC` continues to work.

| Arm | Cold `WC` wire / wall | Warm `WC` wire / wall |
|---|---|---|
| Wide cache enabled (`burst_wr_bal`) | `@@WCOK 38468 51.25` region / `452.12 ms` wall | **`@@WCOK 38468 99.20`** (`319.92 ms` wall) |
| `B70_HOST_CACHE=0` (`wide_cache=0`) | `@@WCOK 38468 98.96` (`385.74 ms` wall) | **`@@WCOK 38468 100.55`** (`332.05 ms` wall) |

Warm `WC` compute times match within noise (**`99.20 ms` vs `100.55 ms`**), confirming `WR`/wide-cache support adds no warm-`WC` regression.

### 5.3 Single-Slot Lossless Host-Cache Restore & A/B vs Wave-P1A Backup

Single-slot (`--slots 1 --kv f16 --mode lossless`) `159`-token prompt greedy generation (`24` tokens):

| Step | `@@FED` / `@@DONE` line | Exactness |
|---|---|---|
| Cold prefill | `@@FED 159 290 718.40 restored=0 eval=159 restore_ms=0.00` · `@@DONE 24 735.74` | Reference (`ref_greedy`) |
| Host-cache hit | **`@@FED 159 290 9.83 restored=159 eval=0 restore_ms=9.82`** · `@@DONE 24 666.63` | **`hc_hit_exact_24: true`** (`24/24` exact, 0-ULP token match) |

Host-cache restore re-prefilled **`0` tokens** (`eval=0`, `restored=159`), cutting prefill/`@@FED` time from **`718.40 ms` to `9.83 ms`** (`~73×`) with exact `24/24` token parity. A/B comparison against the Wave-P1A backup binary (`/tmp/wave_p1b/ab_s1_hc.py`: `Wave-P1A_backup` `/tmp/wave_p1b/backup/b70_engine_wave_p1a` vs `Wave-P1B_new` `/home/steve/.local/bin/b70_engine`, checking cold `t1`, HC-hit `t2`, and post-`R` cold `t3` token streams) **confirmed zero regression**.

### 5.4 Multi-Slot `S=4` Lossless Mixed-Sampling Exact Parity & `WS` Error Handling

`S=4` Lossless run (`f16` KV, `n_gen=24`) with four distinct per-slot regimes compared token-for-token against single-slot Lossless reference streams (`ref_greedy`, `ref_temp`, `ref_rep`):

| Slot | Regime | Reference | Exact flag | Tokens |
|---|---|---|---|---:|
| `s0` | Greedy | `ref_greedy` | `s0=True` (`slot0_greedy_exact=true`) | `24/24` exact (`0-ULP` token match) |
| `s1` | Temperature sampling (`WS`) | `ref_temp` | `s1=True` (`slot1_temp_exact=true`) | `24/24` exact (`0-ULP` token match) |
| `s2` | Repetition penalty (`WS`), cold | `ref_rep` | `s2=True` (`slot2_rep_cold_exact=true`) | `24/24` exact (`0-ULP` token match) |
| `s3_wr` | Repetition penalty (`WS`), after `WR` restore | `ref_rep` | `s3_wr=True` (`slot3_rep_wr_hit_exact=true`) | `24/24` exact (`0-ULP` token match) |

- Slot 3 `WR` line: **`wr3='@@WROK 143 0 10.23'`** (`restored3=143`), `10.23 ms` restore, followed by exact repetition-penalty sampling across all `24` tokens.
- `WS` negative gates:
  - Invalid temperature: `ws_bad_refusal` = `@@ERR bad_sampling temperature must be finite and >= 0`.
  - Out-of-range slot: `ws_oob_refusal` = `@@ERR bad_sampling slot 99 is out of range`.
  - Post-error pipe/engine health: `after_err_step` = **`@@WOK 2508 29.47`** (clean decode step immediately after both refusals, no desync, no restart).

## 6. Playbook Updates & Next Step

Merged two model-agnostic, transferable patterns into [`playbook/PATTERNS.md`](../playbook/PATTERNS.md) §5 (`Systems, Loading & 0-ULP Verification`):
1. **SWA Restore-Floor Rewind Invariant** — validate `live_lo(target_pos, window) >= restore_floor` before mutating state or launching GPU work on any rewind after a bounded host-prefix restore; clear the floor on `pos == 0` restarts.
2. **Multi-Slot Sampling Wire & Post-Affinity Revalidation** — send acknowledged per-slot sampling resets before exclusive `F`/`KP` paths (where `KP` may retain live VRAM without `R`), and revalidate sampling capability on the final post-affinity replica before committing HTTP headers.

**Next step:** fold the verified `WR`/`WS` wide multi-slot surface (`wide_cache=1`, `wide_sampling=1`) into the Arcane Multi-Model Studio / Swarm serving lanes, keeping Lossless full 16-bit KV contracts, acknowledged wire state machines, and fresh-process parity gates. No model server was left running.
