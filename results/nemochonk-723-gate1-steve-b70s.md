# Track 3 — `#723` NemoChonk Gate 1 + Gate 2 Receipt (`steve-b70s`)

- **Date (UTC):** `2026-12-30T06:13:23Z`
- **Host / GPU:** `steve-b70s` — `1× Intel Arc Pro B70` (Card 0, `0000:43:00.0`, `32656 MiB` total VRAM, `117 GiB` RAM)
- **Overall Result:** **`GATE1_VERDICT=ADMIT`** (`FINAL_PASS=1`, `WAVE723_EXIT=0`, `measurement_integrity_ok=true`, `aborted=false`) — **still strictly gated on Gate 2 readout oracle (`gate2_readout_oracle_required=true`)**
- **Binary:** `arcane/build/b70_engine` (dual-installed identically to `~/.local/bin/b70_engine`, SHA-256 `34d5521208b314aa0e7c9a38f0145be77bc448128cf4b5fc56a4ae31cdade1a0`)
- **Models:** `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf` (+ shard 2) and `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (mounted read-only from RAID storage)
- **Scope:** `--prompts long_p1024 --carve-mib 1280,2048 --card 0 --ctx 4096 --kv f16 --mode lossless --gen-tokens 64` (8 one-shot runs). Scoped to the primary `long_p1024` stress prompt because `/mnt/raid-models` (`fuseblk` NTFS) streams `44.62 GiB` of experts at ~167–194 MiB/s cold (~2.6–4 min per one-shot invocation, ~62s when page-cached).
- **Hygiene:** `TOTAL_NEW_GPU_FAULTS=0` (`faults_clean=true`, `journal_ok=true`), `unreaped_processes=0`, `orphan_processes=0`
- **Harness:** `arcane/tests/bench_nemochonk_723_gate1.py` (`--self-test`: `61/61 PASS`; harness strictness hardened after the live run without re-running GPUs — all recorded live measurements below are unchanged)
- **Host RAM Integrity Note:** Every run reported `ram_integrity: experts=14336 bytes=44.62 GiB ok=1` and logged `offline_mem_blocks=4 (53,54,56,57) offline_mib=8192 cmdline_persist=0` (kernel command line has no `memmap=`/`badram=` persistence for those 4 offline blocks).

## Gate 2 — Pure-CPU GGUF Metadata Audit (Shard 1 Header / KV / Tensor-Info Only)

- `general.architecture`: `nemochonk`
- `shard1_block_count` (`nemochonk.block_count`, scope `shard1_only`): `40` (expected `40`: `true`)
- Distinct physical layer indices in shard 1: count `37`, range `0..36`, contiguous from zero: `true`
- `tensor_payload_bytes_read`: `0` · shard 2 exists: `true`
- **Unbuffered read-boundary tracking (P2 #9):** header/KV/tensor-info reads use unbuffered `open(..., "rb", buffering=0)` streams so physical file positions reflect true kernel reads, and `max_physical_read_offset` equals `tensor_info_end_offset` (aligned `tensor_payload_start_offset >= tensor_info_end_offset`, `payload_boundary_respected=true`). This is tracked from actual physical read ends — never hardcoded `0` — and verified by self-tests where seeking ahead alone advances physical read extent by `0` bytes while an explicit over-read past an offset advances it by exactly the bytes read (and seeks never count toward read extent). The GGUF parser also caps aggregate metadata bytes (`MAX_GGUF_METADATA_BYTES = 256 MiB`, seek-skipping unneeded KV strings/arrays without retaining them) and strictly requires `general.architecture == "nemochonk"` plus integral `nemochonk.block_count == 40` (rejecting unrelated architectures even with numeric `block_count=40`, float `40.0`, string `"40"`, or missing keys).
- **`gate2_readout_oracle_required`: `true`**
- **Explicit mismatch vs `tlwu/NemoChonk-Nano-95B-A7B-DFlash2` (`num_target_layers=72`, `tap_mode=readout`, IDs `[5, 21, 39, 57, 72]`):**
  - GGUF shard-1 `block_count=40` vs target metadata `num_target_layers=72`.
  - Target declares `tap_mode='readout'` with IDs `[5, 21, 39, 57, 72]`; readout taps are not physical transformer block indices.
  - Tap IDs `[39, 57, 72]` do not exist as physical `blk.*` indices in shard 1 (`0..36`).
  - Therefore layer IDs must **not** be mapped blindly onto GGUF `blk.<n>` blocks; an explicit Gate 2 readout oracle is required before any external drafter integration.

## Gate 1 — Fixed-Residency Economics (`long_p1024`, `--kv f16`, `--mode lossless`, `gen=64`)

- **Peak `auto` VRAM:** `30095.36 MiB` → headroom (`32656 - 30095.36`): **`2560.64 MiB`** (**`2.50 GiB`**; `2560.64 / 1024 = 2.5006 GiB`) vs `1040 MiB` legacy drafter+taps estimate (`ok=true`) and vs `~1068+ MiB` realistic BF16 drafter+taps footprint.
- **H200 breakeven constants:** greedy `R=3.481/2.585=1.3466×` (exact ceiling `R/1.05=1.2825×`), sampled `R=3.094/2.430=1.2733×` (tighter `<1.212×` ceiling).
- **Verdict rationale:** Every tested carve budget (`1280 MiB` and `2048 MiB`) preserves VRAM headroom and keeps carved MTP step-time inflation below both the greedy (`1.2825×`) and sampled (`1.212×`) ceilings, leaving `12.37%–23.46%` step-overhead budget for an external drafter. Note this is a single-prompt (`long_p1024`) Gate 1 economics pass — adding a second prompt and completing Gate 2 readout-oracle mapping remain prerequisites for implementation.

### Auto-Residency Baselines

| Arm (`auto`) | tok/s | ms/step | accept | hit % | PCIe H2D MiB | Expert Cache MiB | VRAM MiB |
|---|---:|---:|---|---:|---:|---:|---:|
| `plain` | `53.48` | `18.698` | `0/0` | `89.81` | `32942.8` | `24604` | `30095.36` |
| `MTP-1` | `55.56` | `24.652` | `17/45` (`37.8%`) | `89.29` | `35868.9` | `22746` | `30095.36` |
| `MTP-3` | `45.60` | `33.696` | `22/119` (`18.5%`) | `89.74` | `37810.1` | `22682` | `30095.36` |
| `MTP-3 NC10-sweep0` | `54.22` | `27.667` | `21/66` (`31.8%`) | `89.30` | `36471.4` | `22682` | `30095.36` |

### Fixed-Residency Carved Sweep (`auto - carve_mib`)

| Carve MiB | Arm | Budget MiB | Observed Cache MiB | tok/s | tok/s drop % | ms/step Δ | ms/step ratio | hit % | extra PCIe H2D MiB | Max Drafter Overhead (greedy / sampled) | Clears greedy / `<1.212×` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `1280` | `MTP-3` | `21402` | `21401` | `43.90` | `3.73%` | `+1.308` | `1.0388×` | `88.93` | `+2996.3` | `23.46%` / `16.67%` | `True` / `True` |
| `1280` | `MTP-3 NC10-sweep0` | `21402` | `21401` | `51.97` | `4.15%` | `+1.195` | `1.0432×` | `88.50` | `+2725.3` | `22.94%` / `16.18%` | `True` / `True` |
| `2048` | `MTP-3` | `20634` | `20633` | `42.28` | `7.28%` | `+2.648` | `1.0786×` | `88.20` | `+5683.3` | `18.90%` / `12.37%` | `True` / `True` |
| `2048` | `MTP-3 NC10-sweep0` | `20634` | `20633` | `50.64` | `6.60%` | `+1.955` | `1.0707×` | `87.77` | `+5221.1` | `19.79%` / `13.20%` | `True` / `True` |

## Caveats & Next Gate

- Single prompt (`long_p1024`) only; `golden_france` was omitted from this run to keep wall-clock bounded on `fuseblk` storage.
- `plain` (`53.48 tok/s`) vs `MTP-1` (`55.56 tok/s`, `+3.9%`) vs `MTP-3 NC10-sweep0` (`54.22 tok/s`, `+1.4%`) shows internal MTP gains are modest on this prompt while `auto` peak VRAM still leaves `2560.64 MiB` (**`2.50 GiB`** = `2560.64 / 1024 = 2.5006 GiB`) headroom.
- **Honest drafter footprint vs legacy #723 budget:** `560M` BF16 drafter parameters alone are **`~1068 MiB`** (`560e6 × 2 / 2^20 = 1068.12 MiB`) **before** taps, ring buffer and scratch allocations — above the legacy `1040 MiB` `#723` budget constant. Observed `auto` headroom of **`2560.64 MiB` (`2.50 GiB`) clears both `1040 MiB` and `~1068+ MiB`**, leaving `~1492.5 MiB` (`~1.46 GiB`) over the BF16 weights alone for taps/ring/scratch.
- **Verified `0-ULP` token parity across all 8 live runs:** every auto and carved arm produced bit-identical token IDs (`tokens_sha256` parity, `sha=90a15fd634b2`, `0-ULP` difference from unchanged-model greedy tokens). Measured steps were `steps=63/46/41/42` (`plain` / `MTP-1` / `MTP-3` / `MTP-3 NC10-sweep0`) and observed VRAM readings included `vram=30095.36` / `28815.36` / `28047.36` MiB, with conservative peak `30095.36 MiB` used for the headroom calculation above.
- **Post-run harness integrity hardening (CPU-verified only, live numbers unchanged):** Codex Astra 6.3 review findings were closed in `arcane/tests/bench_nemochonk_723_gate1.py` and verified by CPU-only `--self-test` (`61/61 PASS`): strict speculative `steps > 0` telemetry with no plain-formula fallback when `expected_spec > 0`; per-prompt `tokens_sha256` parity, finite positive `vram_used_mib` on all 4 auto arms, and `obs_cache > 0` within `budget_mib + 1.0` enforced in `data_complete`; multi-prompt admission by intersecting qualifying carve budgets across all prompts; bounded poll loop with mid-run journal fault checks (no blocking `communicate`), direct file-spooled stdout/stderr with explicit I/O error recording, and immediate campaign abort on timeout even if reaped cleanly; unverified-by-default journal preflight (`journal_ok=False`, `faults_clean=False`, `TOTAL_NEW_GPU_FAULTS=-1` on any constructor/read/early failure); and `measurement_integrity_ok` (including every prompt's `data_complete`) forcing `gate1_verdict="HOLD"` and `FINAL_PASS=0` whenever measurement integrity fails. No GPU workloads were re-run for these harness changes.
- External drafter work (`#723`) remains **gated on Gate 2**: resolving the `72`-layer `readout` tap mapping vs `40`-block GGUF architecture with a verified readout oracle.
