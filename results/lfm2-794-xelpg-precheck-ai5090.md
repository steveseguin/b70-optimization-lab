# Issue `#794` Pre-B70 Intel Xe-LPG (`8086:7D67`) `LFM2-VL-1.6B-Q8_0` Parity & Toggle Check

- **Timestamp (UTC):** `2026-12-30T21:57:13Z`
- **Host / GPU:** `AI-5090` — `Intel(R) Graphics (Xe-LPG, PCI 8086:7D67, Arrow Lake-S Core Ultra 7 265K)` (`Windows 11`, `SYCL Level Zero (B70_XE_LPG)`)
- **Engine binary:** `arcane/build/windows-xe-lpg/arcane.exe` (SHA-256 `9104066f464f397f1164ff391285cc584a868bc2a475cd8144c33432631c684a`)
- **Model:** `LFM2-VL-1.6B-Q8_0.gguf` (SHA-256 prefix `4c3b66c0a6bf25d5...`, text-only dense/hybrid shortconv+attention layers)

> **Scope Disclosure:** This receipt is strictly an **Intel Xe-LPG (`B70_XE_LPG`) Q8_0 pre-B70 baseline & toggle invariance check**. On `B70_XE_LPG` Windows builds, Xe2 XMX DPAS is compiled out (`#ifdef B70_XE_LPG`), so this receipt does **NOT** certify Arc Pro B70 Xe2 XMX silicon or LFM3 MoE models. See [docs/lfm-xmx-lossless-794-plan.md](../docs/lfm-xmx-lossless-794-plan.md) for the B70 qualification steps.

## 5-Arm Deterministic Greedy Parity Matrix (`Lossless` vs `Balanced` × `B70_XMX_PREFILL` unset/`0`/`1`)

All **20/20** prompt executions across 5 arms (3 prompt lengths `M = 26, 60, 149` + 2nd-turn continuation `M = 27` without KV reset) produced **bit-identical raw token IDs**.

| Arm | Mode | `B70_XMX_PREFILL` | `p_short` (`M=26`) PF / Dec tok/s | `p_mid` (`M=60`) PF / Dec tok/s | `p_long` (`M=149`) PF / Dec tok/s | `p_long_turn2` (`M=27`, no reset) PF / Dec tok/s | Exact vs `lossless_default` |
|---|---|---|---:|---:|---:|---:|---|
| `lossless_default` | `lossless` | `unset` | 112.35 / 32.15 | 122.64 / 33.18 | 129.0 / 32.86 | 105.3 / 33.47 | `4/4 EXACT` |
| `lossless_xmx0` | `lossless` | `0` | 110.88 / 32.27 | 121.61 / 33.15 | 128.9 / 32.98 | 104.78 / 32.96 | `4/4 EXACT` |
| `lossless_xmx1` | `lossless` | `1` | 110.69 / 31.95 | 120.0 / 32.99 | 128.45 / 32.67 | 102.99 / 33.18 | `4/4 EXACT` |
| `balanced_xmx0` | `balanced` | `0` | 111.55 / 32.12 | 121.16 / 32.97 | 128.76 / 32.77 | 103.6 / 32.71 | `4/4 EXACT` |
| `balanced_xmx1` | `balanced` | `1` | 111.78 / 31.92 | 120.49 / 32.72 | 126.87 / 32.44 | 104.08 / 32.98 | `4/4 EXACT` |

### Raw Token-ID SHA-256 Anchors (Shared Bit-Identically Across All 5 Arms)

- `p_short_m20` (`26` prompt / `31` gen): `6508161dd5daec71...`
- `p_mid_m64` (`60` prompt / `32` gen): `71bf72be46d49789...`
- `p_long_m140` (`149` prompt / `32` gen): `9e30e4e93a04043f...`
- `p_long_m140_turn2` (`27` continuation / `24` gen): `5ef04e01efe3afaf...`

## System Hygiene

- **Windows `WHEA-Logger` delta:** `0`
- **Windows `Display` event delta:** `0`
- **Orphan `arcane.exe` / `b70_engine.exe` processes after exit:** `0`
- **Receipt audit (`tools/v211_receipt_audit.py --strict`):** strict JSON PASS, `0` local path leaks.
