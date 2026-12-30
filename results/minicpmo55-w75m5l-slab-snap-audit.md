# Wave 6 (`W75M5L`) — Read-Only Device-Resident `picture_slab_` + VRAM Duplex `SNAP` Audit & CPU Lifetime Blueprint

> **SCOPE DISCLOSURE (READ-ONLY SOURCE / ANALYTIC + CPU-ORACLE BLUEPRINT — NOT A MEASURED GPU KERNEL IMPROVEMENT):**
> This report is a read-only code audit of `arcane/src/models/qwen35_graph.hpp`, `arcane/src/models/minicpmo_vision.hpp`, and `arcane/tools/b70_engine.cpp`, combined with historical published 1× B70 receipts (`5b5adce71d` / `results/minicpmo55-w75m5g-ocr-duplex-gate-turind8.md`, `results/minicpmo55-stage4b-full-omni-parity.md`) and a standalone pure C++20 CPU lifetime/state-restore oracle (`arcane/tests/test_minicpmo_w75m5l_slab_snap_cpu.cpp`). No GPU kernel or model header was edited, built, or benchmarked in this wave.

---

## 1. Read-Only Code Audit — Current Bottlenecks & Exact Line Citations

| Area | File & Lines | Current Behavior | Wave 6 (`W75M5L`) Target |
|---|---|---|---|
| MiniCPM-o `picture_slab_` bypass | `arcane/src/models/qwen35_graph.hpp:3227-3231, 3866-3937` | `attach_vision()` returns early for `minicpmo5` projectors **before** allocating `picture_slab_` (L3267–3286). Every MiniCPM-o image pays D2H (`minicpmo_vision.hpp:973-1000`) → host vector copy (`add_minicpmo_picture` L3923–3934) → pageable H2D (`write_registered_picture_rows` L4125–4150) on every prefill! | Enable `128 MiB` device-resident `picture_slab_` for MiniCPM-o 5.5 (`16,384` rows = `28` full 1080p frames or `256` 448×448 overview frames) with `image_d2d` copy and LRU host eviction. |
| Duplex `SNAP` / `REWIND` pageable PCIe | `arcane/src/models/qwen35_graph.hpp:3638-3675, 3772-3792` | `copy_recurrent_state` copies `30` GDN layers (`65,863,680 B` = **`62.8125 MiB`**) to/from pageable host `std::vector<uint8_t>` via **60 separate synchronous `q.wait_and_throw()` calls**. Live Card-4 anchor (`5b5adce71d`): **`22.376 ms` Lossless / `21.990 ms` Balanced `SNAP`**, **`9.198 / 3.117 ms` Lossless & `9.055 / 3.082 ms` Balanced `REWIND`**. | Allocate a 4-slot device-resident VRAM SNAP ring (`4 × 62.8125 MiB = 251.25 MiB`) using batched in-order D2D copies + 1 final wait. |
| Token-0 embedding overwrite on visual spans | `arcane/src/models/qwen35_graph.hpp:2530-2548` | `launch_embed_lookup` dequantizes `Q4_K` token-0 embeddings for **all `M` rows** (including `578` visual rows = `4.52 MiB`), then `write_registered_picture_rows` immediately overwrites all `578` rows 10 lines later (`96.8%` wasted lookup work on a 597-token 1080p prompt!). | Skip `launch_embed_lookup` writes on visual/audio rows (`tok >= picture_id0`); write `d_x` directly from `picture_slab_` (`image_d2d`). |
| TTS visual hidden-state D2H waste | `arcane/src/models/qwen35_graph.hpp:2268-2287, 2320` + `arcane/tools/b70_engine.cpp:642-656, 1425` | When `--tts` is attached, `fill_hidden_sink(M)` runs `launch_rmsnorm` + synchronous pageable D2H `tap_read` for **all `M` rows** (`578 × 8 KiB = 4.52 MiB` on 1080p), and `HiddenCapture::collect` (`b70_engine.cpp:651`) immediately discards every row with `fed[i] >= tts_text_vocab` (`picture_id0 = 1 << 30`). | Filter visual/audio rows (`tok >= tts_text_vocab`) **before** `launch_rmsnorm` + `tap_read`, skipping D2H completely on visual prefill rows while copying 100% of text/decode rows bit-exact. |

---

## 2. Exact VRAM Byte Accounting vs 1× B70 `8K` & `131K` Admission Headroom (Analytic — NOT Measured Post-Wave-6 GPU VRAM)

### 2.1 Component VRAM Breakdown

| Buffer / Component | Exact Formula | Exact Bytes | MiB / GiB | Capacity / Notes |
|---|---|---:|---:|---|
| `picture_slab_` (`128 MiB` target) | `16,384 rows × 2048 × 4 B` (`8 KiB/row`) | `134,217,728 B` | **`128.00 MiB`** | `28` full 9-chunk 1080p frames (`578` rows/frame, `16,184` rows) OR `256` 448×448 overview frames (`64` rows/frame) |
| GDN recurrent state per slot (`30` layers) | `30 × (3×8192 + 32×128×128) × 4 B` | `65,863,680 B` | **`62.8125 MiB`** | `conv_state` (`96 KiB/L`) + `ssm_state` (`2.00 MiB/L`); full-attention KV rows `< pos` need **0 B** copy (`qwen35_graph.hpp:3632`) |
| 4-slot VRAM Duplex SNAP ring | `4 × 65,863,680 B` | `263,454,720 B` | **`251.25 MiB`** | + `< 4 KiB/slot` host metadata (`pos`, `generation`, `MropePlanner`, `MiniCpmOCanvasRows`, `sampling_history`) |
| **Total Wave 6 (`W75M5L`) VRAM Delta** | `128.00 + 251.25 MiB` | **`397,672,448 B`** | **`379.25 MiB` (`0.370 GiB`)** | **Well inside the `~700 MiB` Vision Sprint VRAM ceiling** (even combined with Wave 3 GPU preproc scratch `~32–48 MiB` and Wave 4 `+0 B` VNNI prepack → `~411–427 MiB < 700 MiB`) |

### 2.2 1× Arc Pro B70 (`32,656 MiB` = `31.89 GiB`) Admission Headroom (Historical Baselines + Analytic Wave 6 Delta)

| Configuration (`--kv f16`) | Measured Baseline VRAM (Historical Receipt) | + Wave 6 (`379.25 MiB`) Analytic Total | Remaining Free on 31.89 GiB B70 | Verdict vs Admission Ceiling |
|---|---:|---:|---:|---|
| Vision-only (`Thinker + Vision`, `ctx = 8192`, `w75m5g-baseline`) | `21.17 GiB` | **`21.54 GiB`** | `~10.35 GiB` | **FITS** (`4` SNAP slots + `128 MiB` slab) |
| Full-Omni all-10-GGUFs (`ctx = 8192`, `stage4b-full-omni-parity`) | `23.86 GiB` | **`24.23 GiB`** | `~7.66 GiB` | **FITS** (`4` SNAP slots + `128 MiB` slab) |
| Full-Omni all-10-GGUFs (`ctx = 131072`, `stage4b-full-omni-parity`, cap `<= 27.5 GiB`) | `26.20 GiB` | **`26.57 GiB`** | `~5.32 GiB` | **FITS** (`0.93 GiB` below `27.5 GiB` cap; adaptive fallback `4 → 2 → 0` slots / `128 → 64 → 0 MiB` slab protects tighter co-resident cards!) |

### 2.3 Analytic Duplex `SNAP` / `REWIND` Bandwidth Estimate (NOT a Measured GPU Kernel Speedup)

| Path | Payload | Historical Live Card-4 Anchor (`5b5adce71d`) | BMG-G31 Analytic D2D Floor (`528.46 GB/s`, `playbook/hardware/intel-bmg-g31.md:27`) | Notes |
|---|---:|---:|---:|---|
| `SNAP` (30L GDN save) | `62.8125 MiB` | **`22.376 ms`** (LL) / **`21.990 ms`** (BL) | `0.125 ms` data floor (`~0.3–0.5 ms` incl. 60 batched in-order submits + 1 wait) | Eliminates pageable D2H (`~3.0 GB/s`) + 59 redundant mid-loop `q.wait_and_throw()` stalls |
| `REWIND` (30L GDN restore) | `62.8125 MiB` | **`9.198 / 3.117 ms`** (LL) / **`9.055 / 3.082 ms`** (BL) | `0.125 ms` data floor (`~0.3–0.5 ms` batched D2D) | Eliminates cold/warm H2D PCIe roundtrip (`7.2–21.4 GB/s`) |

---

## 3. Pointer-Ownership, Lifetime & Exception-Safety Invariants

Verified exhaustively in `arcane/tests/test_minicpmo_w75m5l_slab_snap_cpu.cpp`:

1. **Zero `encoder_scratch` aliasing:** `picture_rows` MUST NEVER point into reusable `encoder->device_output_scratch()` (`d_out` in `minicpmo_vision.hpp:1022`). Always stage into `d_out` only during encode/eviction, copy into the owned `picture_slab_` slice (or host shadow), and poison/reuse `d_out` safely on subsequent encodes (`scratch_alias == 0` verified across all registrations/evictions).
2. **Atomic LRU eviction & victim rebind (mirrors `qwen35_graph.hpp:3470-3481`):** Before overwriting any evicted slab slice, materialize every LRU victim to host (`materialize_picture`), rebind every `picture_rows[old.first_id + i].data` to `old.host_rows.data() + i * E`, and clear `old.d_rows = nullptr`. Only AFTER all victims are safely rebound may the new image D2D-copy into the slab slice. Oversized images (`count > slab_rows`) fall back cleanly to host shadow without evicting resident slab pictures.
3. **Exception-safe queue drain (`DrainOnThrow`):** Declare host staging buffers *before* `DrainOnThrow` (or drain `q.wait()` in every `catch` block before releasing host vectors, matching `minicpmo_vision.hpp:850-865` and `qwen35_graph.hpp:2283, 2561, 3789`). Verified exact lifecycle trace `"copy_queued" → "throw_injected" → "queue_wait_drain" → "host_stage_dtor"`.
4. **Fail-closed generation-tagged VRAM SNAP ring:** Each `SNAP` increments a monotonic 64-bit `generation` tag; wraparound eviction overwrites the oldest slot and bumps its generation so any stale handle fails closed (`STALE_GENERATION`) without corrupting live state. A successful `REWIND` restores `conv_state`, `ssm_state`, `cur_pos`, `mrope_`, `canvas_planner_`, and `sampling_history` bit-exact (`memcmp == 0`) and invalidates all slots with `other.pos > cur_pos` (`qwen35_graph.hpp:3671`).
5. **Visual-span token-0 & TTS hidden D2H skip:** Skipping `launch_embed_lookup` on `tok >= picture_id0` saves `578/597` (`96.8%`) of embedding lookups on 1080p at `0-diff`; skipping `fill_hidden_sink` D2H on `tok >= tts_text_vocab` saves `578 × 8 KiB = 4.52 MiB` of pageable D2H per 1080p prefill while preserving `100%` bit-exact capture of all text/decode tokens (`51/51` rows `0-diff`).

---

## 4. Multi-Frame & Frame+Audio Single-Forward Packing Geometry (CPU-Oracle Verified — NOT GPU Timings)

`run_trunk` (`qwen35_graph.hpp:2505-2555`) and `write_registered_picture_rows` (`L4120-4150`) already consume an arbitrary `std::vector<PictureSpan>` of non-overlapping visual and audio (`is_audio = true`) spans in one `forward_chunk` (`M <= 256` Lossless, `M <= 512` Balanced):

| Packed Single-Forward Workload | Total `M` | Chunk Budget | Visual Tokens | Audio Tokens | Framing Text | Spans | Monotonic IDs & Positions |
|---|---:|---:|---:|---:|---:|---:|---|
| `2× overview (64 + 64)` | `144` | `<= 256` (1 LL / 1 BL) | `128` | `0` | `16` | `2` | `OK` |
| `3× overview (64 + 64 + 64)` | `214` | `<= 256` (1 LL / 1 BL) | `192` | `0` | `22` | `3` | `OK` |
| `4× overview (4 × 64)` | `284` | `<= 512` (2 LL / 1 BL) | `256` | `0` | `28` | `4` | `OK` |
| `1× overview (64) + 2× audio (20)` | `126` | `<= 256` (1 LL / 1 BL) | `64` | `40` | `22` | `3` | `OK` |
| `2× SD (85) + 2× audio (20)` | `238` | `<= 256` (1 LL / 1 BL) | `170` | `40` | `28` | `4` | `OK` |

- **Prefix-cache & M-RoPE / Canvas note:** `b70_engine.cpp:1450-1451` currently declines `KP` `prefill_append` if any newly appended token satisfies `eng.is_picture(t)`, forcing a full reset unless updated to allow live-prefix append of new visual/audio frames onto an existing text/visual KV+GDN state! In Canvas M-RoPE mode (`CANVAS 1`), `MiniCpmOCanvasRows` advances 2D positions monotonically per picture while audio spans (`is_audio = true`) advance 1D sequential stream positions (`qwen35_graph.hpp:2516`), preserving strict non-overlap.

---

## 5. Verification Receipts (CPU Lifetime & State-Restore Oracle)

- **Oracle source:** `arcane/tests/test_minicpmo_w75m5l_slab_snap_cpu.cpp` (registered in `.github/workflows/repository-hygiene.yml`).
- **Measured oracle results:**
  - `DevicePictureSlab`: `6` LRU slab evictions + host rebinds, `1` repeat-key cache hit, `8` D2D copies, `0` `encoder_scratch` aliases, `0-diff` bit-exact data across all resident & evicted frames, exact `DrainOnThrow` trace order, `0-diff` token-0 skip & TTS visual D2H skip.
  - `VramDuplexSnapRing`: `16`-snapshot `4`-slot wraparound (`12` stale handles fail closed `STALE_GENERATION`, `4` live handles restore `0-diff`, later-position invalidation verified) + concurrent `1`-writer / `3`-reader TSan stress (`500` snap/rewind cycles, `0` data races).
  - Multi-frame & frame+audio packing: `5/5` configurations verified (`M ∈ [126..284]`).
- **WSL `g++ 13.3.0` ASan+UBSan** (`-std=c++20 -O2 -Wall -Wextra -Werror -pthread -fsanitize=address,undefined -fno-sanitize-recover=all`): `0` warnings, **`PASS checks=85609 failures=0`** (`0.01s`).
- **WSL `clang++ 18.1.3` ASan+UBSan** (`-std=c++20 -O2 -Wall -Wextra -Werror -pthread -fsanitize=address,undefined -fno-sanitize-recover=all`): `0` warnings, **`PASS checks=79585 failures=0`** (`0.00s`).
- **WSL `g++ 13.3.0` TSan** (`-std=c++20 -O2 -Wall -Wextra -Werror -pthread -fsanitize=thread`, `setarch x86_64 -R`): `0` warnings, `0` data races, **`PASS checks=80331 failures=0`** (`0.02s`).
- **Windows MSVC 2022 `cl`** (`/nologo /std:c++20 /O2 /W4 /WX /EHsc`): `0` warnings, **`PASS checks=79491 failures=0`**.
- **Env hygiene gate:** `python3 -B arcane/tests/arcane_kernel_gate.py env-check --strict-allowlist` → `ok: true`, `0/69` violations.
