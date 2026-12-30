# Live Ordered `--pci-cards` Qualification on Windows 11 Intel Xe-LPG (`#680`)

- **Verdict:** **`QUALIFIED_PASS`**
- **Date (UTC):** `2026-12-30T12:53:03Z`
- **Host / OS / GPU:** `ai5090-win11` (Windows-11-10.0.26200-SP0) — `Intel(R) Graphics (Xe-LPG, PCI 8086:7D67, BDF 0000:00:02.0)`, Driver `32.0.101.9261`
- **Pinned Binary SHA-256:** `642e07c3621993a1112c4955d206eb39f555441988e9ad5e9c764eb00d0eb3be` *(Windows `B70_XE_LPG=1` incremental rebuild including Wave AH `36329421` `--pci-cards` + `#ifdef B70_XE_LPG` compile fix in `muse_glimmer_graph.hpp:2337`)*
- **Runtime Stack:** `Windows 11 x64, Intel oneAPI icx (spir64), Level Zero v2, ZE_ENABLE_PCI_ID_DEVICE_ORDER=1, B70_HOST_CACHE=0, --kv f16 --mode lossless --slots 1`
- **Fault Gate:** **`TOTAL_NEW_GPU_FAULTS=0`** (`win_whea_display_fault_delta=0`, `stderr_fault_count=0`)
- **Paired JSON:** [`pci-cards-680-windows-xelpg-ai5090.json`](pci-cards-680-windows-xelpg-ai5090.json)

## 1. Executive Summary

Explicit `--pci-cards` selection passes **100%** of live hardware checks on Windows 11 Intel Xe-LPG (`0000:00:02.0`):
- **`4/4` positive runs PASS:** explicit `--pci-cards 0000:00:02.0` matches default ordinal `--card 0` on both `LFM2-VL-1.6B-Q8_0.gguf` and `gemma-4-E4B-it-Q8_0.gguf`, with exact runtime-confirmed PCI BDF `0000:00:02.0` in `@@CAP pci_bdfs=...` and stderr `[arcane] ... pci_bdf=...`.
- **`2/2` greedy SHA-256 parity pairs MATCH** (`33` greedy token IDs = `1` prefill next-token + `32` decode steps on identical 16-token deterministic prompt).
- **`9/9` fail-closed negative CLI cases PASS:** every unknown, duplicate, malformed, empty, conflicting-flag, and over-count BDF exits `rc=2` before VRAM allocation (`allocated_or_loaded=False`) with `0` WHEA/Display GPU events.

## 2. Positive Live Selection & Parity Matrix (`4/4 PASS`)

| Case | Model | Selection Flag | Loaded PCI BDF | Exact Match | Load | VRAM (GiB) | Tokens | Greedy SHA-256 prefix |
|---|---|---|---|:---:|---:|---:|---:|---|
| `lfm2_vl_1p6b_q8_card0` | `LFM2-VL-1.6B-Q8_0.gguf` | `--card 0` | `0000:00:02.0` | **`True`** | 0.73s | 1.23 | 33 | `3146c5a11b3c` |
| `lfm2_vl_1p6b_q8_pci_explicit` | `LFM2-VL-1.6B-Q8_0.gguf` | `--pci-cards 0000:00:02.0` | `0000:00:02.0` | **`True`** | 0.59s | 1.23 | 33 | `3146c5a11b3c` |
| `gemma4_e4b_q8_card0` | `gemma-4-E4B-it-Q8_0.gguf` | `--card 0` | `0000:00:02.0` | **`True`** | 2.85s | 4.96 | 33 | `665adf60319a` |
| `gemma4_e4b_q8_pci_explicit` | `gemma-4-E4B-it-Q8_0.gguf` | `--pci-cards 0000:00:02.0` | `0000:00:02.0` | **`True`** | 2.46s | 4.96 | 33 | `665adf60319a` |

- `LFM2-VL-1.6B-Q8_0.gguf` (`--ctx 2048`): `--card 0` vs `--pci-cards 0000:00:02.0` -> **`MATCH`** (`3146c5a11b3c`).
- `gemma-4-E4B-it-Q8_0.gguf` (`--ctx 2048`): `--card 0` vs `--pci-cards 0000:00:02.0` -> **`MATCH`** (`665adf60319a`).

## 3. Negative Fail-Closed CLI Matrix (`9/9 PASS`)

| Case | Exit `rc` | Loaded/VRAM | Wall | Error | Verdict |
|---|---:|:---:|---:|---|---|
| `unknown_bdf` | `2` | `False` | 0.20s | `ERROR: --pci-cards: PCI address 0000:ff:00.0 is not among runtime-visible GPUs [0=0000:00:02.0]` | **`PASS`** |
| `duplicate_bdf` | `2` | `False` | 0.03s | `ERROR: --pci-cards: PCI address 0000:00:02.0 is listed twice` | **`PASS`** |
| `malformed_short_bdf` | `2` | `False` | 0.01s | `ERROR: --pci-cards: '00:02.0' is not a full PCI domain:bus:device.function address (expected DDDD:BB` | **`PASS`** |
| `malformed_garbage_bdf` | `2` | `False` | 0.02s | `ERROR: --pci-cards: 'not-a-bdf' is not a full PCI domain:bus:device.function address (expected DDDD:` | **`PASS`** |
| `empty_pci_cards` | `2` | `False` | 0.03s | `ERROR: --pci-cards: empty list` | **`PASS`** |
| `conflict_with_card` | `2` | `False` | 0.02s | `ERROR: --pci-cards cannot be combined with --card` | **`PASS`** |
| `conflict_with_cards` | `2` | `False` | 0.02s | `ERROR: --pci-cards cannot be combined with --cards` | **`PASS`** |
| `conflict_with_replica_cards` | `2` | `False` | 0.03s | `ERROR: --pci-cards cannot be combined with --replica-cards` | **`PASS`** |
| `wrong_card_count_2_on_1gpu` | `2` | `False` | 0.01s | `ERROR: Xe-LPG requires one GPU and a dense Llama, Qwen2/3, Phi3, MiniCPM5, dense Gemma4, Muse Glimme` | **`PASS`** |

## 4. Fault Gate & Hygiene
- **`win_system_eventlog_ok`:** `True` · **`win_whea_display_fault_delta`:** `0` · **`stderr_fault_count`:** `0` · **`total_new_gpu_faults`:** **`0`**
- **JSON strictness:** `allow_nan=False` verified · zero local user or host path prefixes.
