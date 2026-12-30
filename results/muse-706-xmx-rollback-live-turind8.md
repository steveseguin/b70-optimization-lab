# Muse Glimmer `B70_MUSE_XMX=0` Rollback Live Verification (`#706`)

- **Wave:** `b70-672-706-turind8`
- **Verdict:** **`QUALIFIED_PASS`** (all `4/4` cells exact greedy SHA-256 parity, `total_new_gpu_faults=0`; scope qualified below for absent IQ/K23 weights on disk)
- **Timestamp (UTC):** `2026-12-30T12:42:15Z`
- **Host / Card:** `steve-TURIND8-2L2T`, Card `4` (`0000:a3:00.0`)
- **Pinned Binary:** `b70_engine` SHA-256 `b56a8655fb9af6987d6558134357b3aab396cba8ce6c895b2a5f72d5e5657143` (zero C++ rebuild)
- **Model:** `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`GGUF v3`, `731` tensors: `418 Q4_K`, `313 F32`, `0` IQ/K23 tensors on disk)
- **Workload:** `256`-token prompt, `64` greedy tokens, `ctx=2048`, `kv=f16`, `B70_PROF=1`

## Scope Qualification

Only `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`418 Q4_K`, `313 F32`) is present on this host; there are no IQ, K23, or `Q4K_raw` Muse weight tensors on disk. This run verifies live `B70_MUSE_XMX=0` vs `1` rollback for:
- Q4_K VNNI packing (`417 -> 0` matrices, VRAM `14.29 -> 15.06 GiB`, load time `5.74s/5.61s -> 3.00s/2.89s`),
- attention XMX dispatch (`XMX on (f16) -> XMX off`),
- IQ/K23 effective-off config banners (`dpas_cfg=on [effective=off: B70_MUSE_XMX=0]`),
- `B70_PROF=1` prefill kernel call-count and latency rollback, and
- `4/4` exact greedy token-ID SHA-256 parity.

Live IQ/K23/`Q4K_raw` weight kernel execution remains to be exercised on a host with those GGUFs.

## Matrix Summary

| Cell | `B70_MUSE_XMX` | VNNI Packed | Attention XMX | VRAM (GiB) | Load (s) | Prefill (tok/s / ms) | Decode (tok/s / s) | Greedy SHA-256 |
|---|---:|---:|---|---:|---:|---|---|---|
| `balanced_xmx1` | `1` | `417` | `on (f16)` | `14.29` | `5.74` | `1230.65` / `208.02` | `33.29` / `1.9222` | `fe7d3d1f8801` |
| `balanced_xmx0` | `0` | `0` | `off` | `15.06` | `3.00` | `456.74` / `560.5` | `32.12` / `1.9924` | `fe7d3d1f8801` |
| `lossless_xmx1` | `1` | `417` | `on (f16)` | `14.29` | `5.61` | `738.07` / `346.85` | `33.05` / `1.9362` | `fe7d3d1f8801` |
| `lossless_xmx0` | `0` | `0` | `off` | `15.06` | `2.89` | `458.1` / `558.83` | `31.5` / `2.0319` | `fe7d3d1f8801` |

- Full greedy SHA-256 (all 4 cells identical): `fe7d3d1f880140b948adbfa9749adf97839bc5489cea3c3ee6bc39d8f85d1116`
- Ratios (`xmx0 / xmx1`):
  - `balanced` prefill: **`0.3711x`**, decode: `0.9649x`
  - `lossless` prefill: **`0.6207x`**, decode: `0.9531x`
- With `B70_MUSE_XMX=0`, `balanced_xmx0` collapses onto the exact same non-XMX path as `lossless_xmx0` (`456.74` vs `458.1` tok/s prefill).

## `B70_PROF=1` Prefill Kernel Shift (`calls / ms_per_step`)

| Op | `balanced_xmx1` | `balanced_xmx0` | `lossless_xmx1` | `lossless_xmx0` |
|---|---|---|---|---|
| `gate_up` | `52 / 55.268` | `208 / 237.222` | `208 / 139.204` | `208 / 237.628` |
| `down` | `104 / 39.076` | `104 / 163.474` | `104 / 86.977` | `104 / 163.634` |
| `qkv_gate` | `53 / 14.861` | `416 / 68.883` | `104 / 41.572` | `416 / 68.937` |
| `wo` | `52 / 6.74` | `104 / 27.24` | `104 / 17.502` | `104 / 27.275` |
| `attention` | `52 / 20.008` | `52 / 13.003` | `52 / 12.058` | `52 / 13.138` |

## Key Banner Evidence (`B70_MUSE_XMX=0`)

```text
[Muse] Q4_K decode: uniform (verified), VNNI packed matrices: 0, const s/m: 0
[Muse] IQ permuted: iq_permuted=0, luts_bytes=0, dpas_cfg=on [effective=off: B70_MUSE_XMX=0]
[Muse] K23 permuted: k23_permuted=0, dpas_cfg=on [effective=off: B70_MUSE_XMX=0]
[Muse] Q4K_raw permuted: q4k_raw_permuted=0, dpas_cfg=off
[Muse] attention: K/V f16, FA2-128 prompt on (f16) (lossless off), GQA16 decode on, XMX off (lossless off), Q8 K/V s8 DPAS off
```

## Fault Gate

- `stderr_fault_count`: `0` (all 4 cells `rc=0`)
- `journal_fault_count`: `0` (kernel journal clean since `2026-12-30 07:40:00` local)
- `total_new_gpu_faults`: `0`
- `dmesg_fault_delta`: `null` (`dmesg: read kernel buffer failed: Operation not permitted`)
