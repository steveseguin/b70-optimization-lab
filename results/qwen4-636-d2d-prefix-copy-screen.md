# Qwen4 Wide Serving Live-Slot FP16 KV D2D Prefix Copy Screen (#636 Stage 1)

Read-only bandwidth, recurrent-checkpoint alignment, and fallback screen comparing live-slot GPU device-to-device (`D2D`) prefix copying against the existing `HostPrefixCache` (`WR`/`WC`) path for Qwen4 wide serving (`qwen4_graph.hpp`).

> [!NOTE]
> This is an **analytical screen + Stage 1 CPU-only state-machine oracle** (`arcane/include/runtime/wide_d2d_prefix_copy.hpp`). No changes were made to `arcane/src/models/qwen4_graph.hpp` or GPU TUs.

## 1. Audited Existing `HostPrefixCache` Path & Distinction from `xe-serve` `#432`

Audited read-only sources in `arcane/src/models/qwen4_graph.hpp`:
- `L1432-1436`, `L1781-1790`, `L2196`: Qwen4-35B-A3B hybrid architecture has **40 layers** = **10 Full-Attention layers** (`n_kv_heads = 2`, `head_dim = 256`, `kv_dim = 512`) + **30 GDN Recurrent layers** (`hv = 32`, `S = 128`, `conv_dim = 8192`, `conv_k - 1 = 3`, `d_ssm_state_slab` + `d_conv_state_slab`).
- `L5666-5698` (`apply_quality_mode` / `set_quality_mode`): switching quality mode (`Lossless` FP32 GDN vs `Balanced`/`Speed` FP16 GDN) changes recurrent layout width and requires an empty sequence; any cross-slot prefix clone MUST match exact `mode_epoch` and `kv_epoch`.
- `L6223-6385` (`save_slot_host_snapshot` / `restore_slot_host_snapshot`): existing `WR`/`WC` path copies every slice D2H into host RAM (`WC`) and H2D back into the target slot's VRAM (`WR`) over PCIe.
- **Distinction from `xe-serve` `#432` no-sharing baseline:** `xe-serve` `#432` measures independent concurrent slots with **zero cross-slot prefix sharing** (each request independently prefills or restores from host cache). `#636` applies **exclusively** to shared-system-prompt wide serving where an active donor slot already holds the immutable prefix `[0, prefix_len)` **AND** an exact GDN recurrent/SSM checkpoint aligned at `prefix_len`.

## 2. Exact Prefix State Size & D2D vs PCIe H2D Bandwidth Math (`8K` / `32K`)

Per-token FP16 attention KV across Qwen4's 10 full-attention layers:
- `10 layers × 2 (K+V) × 512 elems × 2 B` = **`20,480 B / token` (`20.00 KiB / token`)**.

Recurrent/SSM checkpoint at the exact `prefix_len` boundary (30 GDN layers, independent of prefix length):
- **SSM state (`[30, 32, 128, 128]`):** `15,728,640` elements = **`60.00 MiB`** (FP32 Lossless) or **`30.00 MiB`** (FP16 Balanced/Speed).
- **Conv1D state (`[30, 8192, 3]` FP32):** **`2.81 MiB`**.
- **Total boundary recurrent checkpoint:** **`62.81 MiB`** (Lossless) / **`32.81 MiB`** (Balanced).

Using calibrated Arc Pro B70 (`BMG-G31`) bandwidths from [`playbook/hardware/intel-bmg-g31.md`](../playbook/hardware/intel-bmg-g31.md):
- **Device-to-Device (`sycl_memcpy_d2d`):** **`528.46 GB/s`** sustained (`596.90 GB/s` GDDR6 read ceiling).
- **Pinned PCIe Gen4 x16 H2D / D2H:** **`28.66 / 27.81 GB/s`** (`~25–50 GB/s` spanning Gen4 x16 to Gen5 x16).

| Shared System Prompt | FP16 Attn KV | Recurrent Ckpt (FP32 / FP16) | Total Cloned State | Live-Slot D2D @ 528.46 GB/s | HostPrefixCache `WR` H2D @ 28.66 GB/s (Gen4) | HostPrefixCache `WR` H2D @ 50 GB/s (Gen5) | `WC`+`WR` Round Trip @ Gen4 | D2D vs Gen4 `WR` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **8K (`8,192` tok)** — Lossless | 160.00 MiB | 62.81 MiB | **222.81 MiB** | **`0.44 ms`** | 8.15 ms | 4.67 ms | 16.55 ms | **`18.5×`** |
| **8K (`8,192` tok)** — Balanced | 160.00 MiB | 32.81 MiB | **192.81 MiB** | **`0.38 ms`** | 7.05 ms | 4.04 ms | 14.32 ms | **`18.5×`** |
| **32K (`32,768` tok)** — Lossless | 640.00 MiB | 62.81 MiB | **702.81 MiB** | **`1.39 ms`** | 25.72 ms | 14.74 ms | 52.22 ms | **`18.5×`** |
| **32K (`32,768` tok)** — Balanced | 640.00 MiB | 32.81 MiB | **672.81 MiB** | **`1.33 ms`** | 24.62 ms | 14.11 ms | 49.99 ms | **`18.5×`** |

## 3. Mandatory Safety Boundaries & Honest GO / NO-GO

Unlike pure-attention models, a hybrid GDN/SSM donor slot that has already advanced past `prefix_len` (`kv_tokens > prefix_len`) **cannot** slice its live recurrent state backward — cloning requires a saved recurrent/SSM checkpoint aligned at the **exact** `prefix_len` boundary!

| Criterion | Verdict | Rationale |
| --- | --- | --- |
| Live-slot D2D when donor has immutable `[0, prefix_len)` + exact recurrent checkpoint + matching epochs | **CONDITIONAL GO** (opt-in default-OFF) | `~18.5×` lower transfer latency than Gen4 `HostPrefixCache` H2D (`0.44 ms` vs `8.15 ms` @ 8K; `1.39 ms` vs `25.72 ms` @ 32K) with `0` host RAM & `0` PCIe bus contention. |
| Donor mutating / canceled / evicted / epoch mismatch / missing exact recurrent boundary | **FAIL-CLOSED FALLBACK** | State machine immediately returns `FallbackToHostCache` (`0` D2D copies submitted), falling back cleanly to `HostPrefixCache`. |
| Unshared requests (`xe-serve` `#432` baseline) | **OUT OF SCOPE** | No donor exists -> `0` overhead, unchanged `#432` path. |
