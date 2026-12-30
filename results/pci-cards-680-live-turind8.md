# Live Ordered `--pci-cards` Qualification on `6× B70` (`#680`)

- **Verdict:** **`QUALIFIED_PASS`**
- **Date (UTC):** `2026-12-30T12:27:09Z`
- **Host / GPUs:** `turind8` — `6× Intel Arc Pro B70 32 GiB` (`BMG-G31`), physical BDFs `0000:03:00.0`, `0000:23:00.0`, `0000:43:00.0`, `0000:83:00.0`, `0000:a3:00.0`, `0000:e3:00.0`
- **Pinned Binary SHA-256:** `b56a8655fb9af6987d6558134357b3aab396cba8ce6c895b2a5f72d5e5657143` *(Wave AH `36329421` already included; zero C++ rebuild)*
- **Runtime Stack:** `oneAPI 2026.1.1`, staged `NEO 26.44` (`1.18.40734+8`, `IGC 2.43.9`), `ZE_ENABLE_PCI_ID_DEVICE_ORDER=1`, `SYCL_UR_USE_LEVEL_ZERO_V2=1`, `B70_HOST_CACHE=0`, `--kv f16 --mode lossless --slots 1`
- **Fault Gate:** **`TOTAL_NEW_GPU_FAULTS=0`** (`journalctl -k`: `0`, `stderr`: `0`, `dmesg_fault_delta=null` — kernel buffer restricted)
- **Paired JSON:** [`pci-cards-680-live-turind8.json`](pci-cards-680-live-turind8.json)

## 1. Executive Summary

Explicit ordered `--pci-cards` selection passes **100%** of live hardware checks on `6× B70`:
- **`6/6` positive runs PASS:** rank-ordered loaded PCI BDFs (`@@READY pci_cards`/`pci_ranks`, `[arcane] card=... pci_bdf=...`, and `[b70_engine] Loaded ...`) strictly match exact CLI order across `1×`, `TP=2` (normal + reversed), and `EP=6` (canonical + rotated `[1,2,3,4,5,0]`).
- **`3/3` greedy SHA-256 parity pairs MATCH** (`32` greedy tokens, identical `64`-token deterministic prompt).
- **`10/10` fail-closed negative CLI cases PASS:** `9/9` parser/exclusivity/unknown/count checks exit `rc=2` before VRAM allocation in `<= 0.31s`, and `TP=3` on `qwen35moe` exits `rc=1` with `FATAL: Qwen35Graph supports TP of 1, 2, or 4 (got 3)` and no `Loaded` line.

## 2. Positive Live Ordered Selection & Parity Matrix (`6/6 PASS`)

| Case | Requested `--pci-cards` | Loaded Rank-Ordered BDFs | Exact Order | Load | VRAM (GiB) | 32-tok SHA-256 prefix |
|---|---|---|---|---:|---:|---|
| `1x_card0` | `0000:03:00.0` | `0000:03:00.0` | **`True`** | 9.86s | 19.92 | `58764c9738c6` |
| `1x_card4` | `0000:a3:00.0` | `0000:a3:00.0` | **`True`** | 9.74s | 19.92 | `58764c9738c6` |
| `tp2_normal` | `0000:23:00.0,0000:a3:00.0` | `0000:23:00.0,0000:a3:00.0` | **`True`** | 8.61s | 19.68 | `f6cdde75f8a0` |
| `tp2_reversed` | `0000:a3:00.0,0000:23:00.0` | `0000:a3:00.0,0000:23:00.0` | **`True`** | 8.52s | 19.68 | `f6cdde75f8a0` |
| `ep6_canonical` | `0000:03:00.0,0000:23:00.0,0000:43:00.0,0000:83:00.0,0000:a3:00.0,0000:e3:00.0` | `0000:03:00.0,0000:23:00.0,0000:43:00.0,0000:83:00.0,0000:a3:00.0,0000:e3:00.0` | **`True`** | 45.09s | 158.46 | `195876427b93` |
| `ep6_rotated` | `0000:23:00.0,0000:43:00.0,0000:83:00.0,0000:a3:00.0,0000:e3:00.0,0000:03:00.0` | `0000:23:00.0,0000:43:00.0,0000:83:00.0,0000:a3:00.0,0000:e3:00.0,0000:03:00.0` | **`True`** | 43.74s | 158.46 | `195876427b93` |

- `1×` (`MiniCPM-o-5_5-Q4_K_M`, `--ctx 2048`): `card0` vs `card4` → **`MATCH`** (`58764c9738c6`).
- `TP=2` (`Muse-Glimmer-1.5-30B-INT4-Q4_K`, `--ctx 2048`): `[23, a3]` vs reversed `[a3, 23]` → **`MATCH`** (`f6cdde75f8a0`).
- `EP=6` (`DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS` + MXFP8 Engram, `--ctx 4096`): canonical vs rotated `[1,2,3,4,5,0]` → **`MATCH`** (`195876427b93`).

## 3. Negative Fail-Closed CLI Matrix (`10/10 PASS`)

| Case | Exit `rc` | Loaded/VRAM | Wall | Error | Verdict |
|---|---:|:---:|---:|---|---|
| `unknown_bdf` | `2` | `False` | 0.28s | `ERROR: --pci-cards: PCI address 0000:ff:00.0 is not among runtime-visible GPUs [0=0000:03:00.0, ` | **`PASS`** |
| `duplicate_bdf` | `2` | `False` | 0.01s | `ERROR: --pci-cards: PCI address 0000:03:00.0 is listed twice` | **`PASS`** |
| `malformed_short_bdf` | `2` | `False` | 0.01s | `ERROR: --pci-cards: '03:00.0' is not a full PCI domain:bus:device.function address (expected DDD` | **`PASS`** |
| `malformed_garbage_bdf` | `2` | `False` | 0.01s | `ERROR: --pci-cards: 'not-a-bdf' is not a full PCI domain:bus:device.function address (expected D` | **`PASS`** |
| `empty_pci_cards` | `2` | `False` | 0.01s | `ERROR: --pci-cards: empty list` | **`PASS`** |
| `conflict_with_card` | `2` | `False` | 0.01s | `ERROR: --pci-cards cannot be combined with --card` | **`PASS`** |
| `conflict_with_cards` | `2` | `False` | 0.01s | `ERROR: --pci-cards cannot be combined with --cards` | **`PASS`** |
| `conflict_with_replica_cards` | `2` | `False` | 0.01s | `ERROR: --pci-cards cannot be combined with --replica-cards` | **`PASS`** |
| `wrong_card_count_tp3_muse` | `2` | `False` | 0.31s | `ERROR: muse-glimmer needs 1, 2 or 4 cards with --slots 1, or one card with --slots 2..16 and no ` | **`PASS`** |
| `wrong_card_count_tp3_qwen35moe` | `1` | `False` | n/a | `[b70_engine] FATAL: Qwen35Graph supports TP of 1, 2, or 4 (got 3)` | **`PASS`** |

> **Honest observation:** Our initial probe passing 2 cards (`03,23`) to text-only `MiniCPM-o-5_5` (`qwen35moe`) loaded cleanly at `TP=2` (`rc=0`, `10.78s`) because `qwen35moe` supports `TP=1/2/4` (only multimodal `--vision`/`--audio`/`--tts` is restricted to 1 card). It was replaced with the true invalid count `TP=3` on `qwen35moe` above.

## 4. Fault Gate & Hygiene
- **`journal_ok`:** `True` · **`journal_fault_count`:** `0` · **`stderr_fault_count`:** `0` · **`total_new_gpu_faults`:** **`0`**
- **`dmesg_fault_delta`:** `null` *(`dmesg: read kernel buffer failed: Operation not permitted`)*
- **JSON strictness:** `allow_nan=False` verified · zero local user or mount path prefixes.

