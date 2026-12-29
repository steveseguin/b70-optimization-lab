# Wave-P1C Receipt — Composable Multi-Model Studio Host (`ModelRegistry` + `residency.py`, Pure Python Stdlib, Zero GPU Rebuild)

- Date: `2026-12-29` (UTC) · Host: `steve-b70s` Card `0` (`0000:43:00.0`) · Base commit: `378735fcb1` (Wave-P1B) · Models in live smoke: `muse-gsq-iq3xxs` (`Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS`) + `qwen3.5-4b-q4km` (`Qwen3.5-4B`) co-resident on Card `0`.
- **Verdict: `functional_verification: PASS`**, **`ORPHANS=0`** (`orphaned_b70_engine=[]`), **`TOTAL_NEW_GPU_FAULTS=0`** (`journal_new_gpu_faults=0`, `journal_fault_hits=[]`, `stderr_gpu_faults=[]`).
- models: opus=impl+r2-fix+r3-fix kimi=tests+r2-fix+r3-fix+receipt astra=r1+r2+r3-xhigh-audit carbon=scout+r1+r2+r3-audit
- playbook: updated(playbook/PATTERNS.md)
- Machine-readable receipt: [`results/studio-1x-wave-p1c.json`](studio-1x-wave-p1c.json). Raw live smoke JSON: `/tmp/wave_p1c/live_smoke_p1c.json`.

## 1. Scope, Build & Changed Files

- **Scope:** Composable Multi-Model Studio Host — new `arcane/serve/residency.py` residency manager integrated with `arcane/serve/universal_server.py` `ModelRegistry`, opt-in `--studio-config` configuration (`arcane/serve/examples/arcane-studio.example.json`), and pure-CPU tests (`arcane/serve/test_residency_cpu.py`).
- **Pure Python stdlib, zero GPU rebuild:** No binary rebuild, **zero C++ edits**, **zero edits** under `arcane/include/**` or to protected paths, and zero edits to GPU kernels. Binary SHA and `.ze_info` are unchanged from Wave-P1B.
- **Changed files (4 total):**
  - New (3, untracked in `git diff`): `arcane/serve/residency.py` (`1,094` lines), `arcane/serve/examples/arcane-studio.example.json` (`75` lines), `arcane/serve/test_residency_cpu.py` (`2,195` lines).
  - Modified (1): `arcane/serve/universal_server.py` (`git diff --stat 378735fcb1`: **`1 file changed, 770 insertions(+), 99 deletions(-)`**, diff line `869` — `git diff --stat` on a commit lists tracked modified files only, excluding the 3 new untracked files).

## 2. Mechanisms & Safety Invariants

- **Pre-acquire input validation:** Model-independent request checks — including tool schemas and `description` string types (`tool_calls: [{"name":"f","description":5}]` rejected before admission) — run **before** acquiring or evicting any model pool, so malformed requests never cause an eviction or occupy a lane.
- **Memory admission & canonical device accounting:** Admission budgets against Linux **`MemAvailable`** (never `MemFree`, which misclassifies reclaimable page cache as unavailable). Device IDs are canonicalized via `str(int(c))` before duplicate-card detection and per-card VRAM budget accounting.
- **Serialized cold loads with post-lock cancellation recheck:** Cold model loads are serialized under `_load_lock`; cancellation and server-shutdown flags are **rechecked after acquiring `_load_lock`** so a request that queued behind another cold load does not spawn a pool after its caller cancelled or the host began shutting down.
- **Fail-closed cleanup & terminal retirement:** Unclosed pools and their VRAM charge are **retained** when cleanup fails (`SpawnCleanupError` or a failed pool `close()`), rather than forgetting live VRAM and admitting a colliding tenant. Retired idle workers transition to terminal `"error"` state and are **never restarted** behind the caller's back. Lease handles are opaque and idempotent so release/cleanup retries cannot double-free or misattribute a slot.
- **Studio auth & browser PNA boundary:** Exact-origin Private Network Access (`PNA`) preflight refuses `"*"` (foreign origins receive neither `Access-Control-Allow-Private-Network` nor `Access-Control-Allow-Origin`), and pairing tokens are created with `O_NOFOLLOW` and mode `0o600` without leaking into responses/logs.

## 3. Tests & Gates

- **`arcane/serve/test_residency_cpu.py`:** **`47` tests, `OK`** — **`0` `time.sleep` calls**, **`0` skips** (deterministic synchronization primitives only). Includes the pre-acquire `description: 5` regression (`test_h9` with 2 new assertions for the R3 fix).
- **Targeted serve suite:** `test_residency_cpu.py` + `test_muse_wide_sampling_serve.py` + `test_universal_server.py` = **`269/269 OK`** (run after the final R3 edit).
- **Full `arcane/serve` suite:** all **`40` files** passed **`749/749`**.
- **Legacy single-model parity (no `--studio-config`):** **`108/108` identical replies** vs pre-wave behavior; **`243/243`** tests pass with `residency.py` absent (pure opt-in integration).
- **Stress / combinatorial gates:** **`8,960` tool-request combinations** clean and **`8,900`-request CPU eviction stress test** clean.

## 4. Independent Audits (3 Rounds) & Deferred Non-Blocking Items

- **Round 1:**
  - Carbon Pro (`3882a622`): `P0=0 P1=3 P2=10` **FAIL**.
  - Codex Astra 6.3 `xhigh` (`task-22915`): `P0=0 P1=5 P2=10` **FAIL**.
  - Resolution: folded into R2.
- **Round 2:**
  - Carbon Pro (`c5a0ff90`): `P0=0 P1=0 P2=1` **PASS**.
  - Codex Astra 6.3 `xhigh` (`task-22965`): `P0=0 P1=3 P2=8` **FAIL**.
  - Resolution: folded into R3.
- **Round 3:**
  - Carbon Pro (`2f4c2cba`): **`P0=0 P1=0 P2=2` `VERDICT: PASS`**.
  - Codex Astra 6.3 `xhigh` (`task-22993`): `P0=0 P1=1 P2=2` — sole remaining P1 was `_precheck_tools` missing a `description` text check on `tool_calls: [{"name":"f","description":5}]` (letting a non-string description reach pool acquire instead of failing pre-acquire). **Fixed** via 2 lines in `arcane/serve/universal_server.py:2559-2563` and verified with **2 new assertions in `test_h9`** and **`269/269 OK`** on the targeted suite after the edit.
- **Deferred non-blocking items (5, documented and non-blocking for correctness/safety on live Studio paths):**
  1. `make-release.sh` 1-line `residency.py` copy (scheduled for the Phase 5 release; source-tree Studio runs are unaffected).
  2. Pre-pool hang cleanup in shared `EngineWorker.__init__` / `_build_one` (single-model path, outside the `residency.py` pool lifecycle).
  3. Forced `close()` past `_CLOSE_DRAIN_S=1.0` skipping the closed pool's in-memory counter (`residency.py:777,972-975`); the pool and VRAM charge are conservatively retained.
  4. Documented handleless oldest-lease fallback caveat (`residency.py:965-971`); the server always passes `handle=lease.handle`.
  5. Studio holding a lane slot across a slow image fetch (`universal_server.py:11703-11734`); latency/occupancy trade-off, not a correctness fault.

## 5. Live Card-0 Dual-LLM Co-Residency Smoke (`/tmp/wave_p1c/live_smoke_p1c.json`)

- **Safety & teardown:** **`ORPHANS=0`** (`orphaned_b70_engine: []`), **`TOTAL_NEW_GPU_FAULTS=0`** (`journal_new_gpu_faults: 0`, `journal_fault_hits: []`, `stderr_gpu_faults: []`). Port `18091`. Journal cursor start: `s=2fecdeb779434dd48dfb894ccb7631b6;i=21a44d1;b=b543999a60b54b8188682e057d6aa8b3;m=56b25ef3fb;t=663c561485e11;x=2827841b46e8a694`.
- **Boot & token security:** `boot_s=14.51`, `token_mode="0o600"`, `token_leaked=false`, `mem_available_mib=107509`.
- **`health_models` (both co-resident on Card `0`, `pinned: true`, `in_flight: 0`, `queued: 0`):**
  - `muse-gsq-iq3xxs`: `state="ready"`, `kind="llm"`, `roles=["main"]`, `card="0"`, `vram_mib=11500`, `vram_est_mib=11500`.
  - `qwen3.5-4b-q4km`: `state="ready"`, `kind="llm"`, `roles=["fast", "translator"]`, `card="0"`, `vram_mib=3200`, `vram_est_mib=3200`.
- **`vram_log_lines` (verbatim):**
  - `[Muse] slots: 4 of 16384 tokens, K/V 1.43 GiB. Prompt lookup is off; wide_cache=1 wide_sampling=1 wide_fast_paths=1`
  - `[b70_engine] Loaded Muse Glimmer 1.5 30B GSQ-RCO (arch=muse-glimmer, L=52, E=6656, FF=19968, H=32/2, HD=128, V=202048) on card(s) 0 [0000:43:00.0] (TP=1) | ctx=16384 slots=4 kv=q8_0 mode=balanced mtp=0 | VRAM=10.82 GiB | 7.53s`
  - `[b70_engine] Loaded Qwen3.5-4B (arch=qwen35, L=32, E=2560, FF=9216, H=16/4, HD=256, V=248320) on card(s) 0 [0000:43:00.0] (TP=1) | ctx=4096 slots=1 kv=f16 mode=balanced mtp=0 | VRAM=2.81 GiB | 4.01s`
- **`auth_checks`:** `api_version_query=200`, `traversal_401=401`, `models_noauth=401`, `models_bearer=200`, `tags_pair_header=200`; `model_ids` = `tag_names` = `["muse-gsq-iq3xxs", "main", "qwen3.5-4b-q4km", "fast", "translator"]`.
- **`pna_checks`:** `allow_origin_status=204`, `allow_pna_header="true"`, `allow_origin_header="https://socialstream.ninja"`, `foreign_has_pna=false`, `foreign_has_acao=false`.

### 5.1 Concurrent Dual-Model Generation (`concurrent`)

| Stream | Status | `x_arcane_model` | `x_arcane_lane` | Chunks | Aborted | TTFT (`first_chunk_ms`) | `elapsed_ms` | Text / verbatim excerpt |
|---|---:|---|---|---:|---|---:|---:|---|
| `fast` | `200` | `qwen3.5-4b-q4km` | `translation` | `9` | `false` | **`250.5`** | `440.1` | `Buenos días, ¿cómo estás?` |
| `main` | `200` | `muse-gsq-iq3xxs` | `interactive` | `93` | `false` | **`591.0`** | `3247.3` | Verbatim prefix: `We need to respond: Write one crisp sentence explaining GPU memory bandwidth.` (final text continues `… "GPU memory bandwidth is the rate at which data can be transferred between the GPU and its memory, measured in bytes per second." … Probably that's it`; full verbatim string in `.json`) |

### 5.2 Barge-In Cancel, Drain & Follow-Up (`barge_in`)

- **`main_aborted`:** `status=200`, `x_arcane_model="muse-gsq-iq3xxs"`, `x_arcane_lane="interactive"`, `chunks=4`, `aborted=true`, `first_chunk_ms=658.8`, `elapsed_ms=791.3`, `text="We need to write"`.
- **`fast_peer` (concurrent peer stream unaffected by `main` cancel):** `status=200`, `x_arcane_model="qwen3.5-4b-q4km"`, `x_arcane_lane="interactive"`, `chunks=32`, `aborted=false`, **`first_chunk_ms=116.5`**, `elapsed_ms=757.7`, `text="OK, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10"`.
- **Drain:** **`drained_to_zero=true`**.
- **`followup_main` (main model healthy immediately after cancel):** `status=200`, `x_arcane_model="muse-gsq-iq3xxs"`, `x_arcane_lane="interactive"`, `chunks=13`, `aborted=false`, **`first_chunk_ms=312.9`**, `elapsed_ms=663.9`, `text="We need to reply with single word: READY.\n\nProbably user"`.

## 6. Playbook Update & Next Step

Merged one model-agnostic pattern into [`playbook/PATTERNS.md`](../playbook/PATTERNS.md) §5 (`Systems, Loading & 0-ULP Verification`): **Multi-Model Residency & Pre-Acquire Validation** — `MemAvailable` admission, canonical device IDs, serialized cold loads with post-`_load_lock` cancel/shutdown rechecks, retaining unclosed pools and VRAM charges on cleanup failure, terminal `"error"` for retired workers without restart, pre-acquire/pre-eviction model-independent input validation (including tool `description` types), idempotent opaque lease handles, exact-origin PNA refusing `"*"`, and `O_NOFOLLOW` `0o600` pairing tokens.

**Next step:** fold `residency.py` into the Phase 5 release packaging (`make-release.sh` 1-line copy) and continue the Studio / Swarm serving roadmap without changing default single-model behavior. No model server was left running (`orphaned_b70_engine=[]`).
