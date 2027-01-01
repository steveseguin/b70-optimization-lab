# Windows 11 Arc Pro B70 Live Proof: P0-1 Native Circular SWA KV Ring (`a9aea74cae`) on Gemma-4 26B `12x4K` (AI-5090)

- **Host / OS:** AI-5090, Windows 11 Pro (Build 26200)
- **GPU / Driver:** Intel(R) Arc(TM) Pro B70 Graphics (`BMG-G31`, PCI `0000:04:00.0`, `31,906 MiB` = `31.16 GiB`), WHQL `32.0.101.9261`
- **Runtime:** Zero-oneAPI portable bundle (`bare PATH`, `oneapi-2026.3+` staged DLLs, `python -I -B`)
- **Release ZIP:** `arcane-v2.11-universal-bmg_g31-win64-x86_64.zip` (`sha256=f5e2633db29ddf6433d452811a8cfa3c26e9b04ad98cca0ccbe71ff211cebdbf`)
- **Model / Config:** `gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf`, `--slots 12 --ctx 4096 --kv q8_0` (`mtp=0` — BEFORE P0-2 multi-slot MTP!)

## 1. Circular SWA KV Ring + Win11 VMM Paged KV Memory Proof

- **25 SWA layers (`W=1024`):** `rows=1280` per slot (down from `4096`), `swa_ring_static_bytes=1.56 GiB` vs `swa_linear_equiv_bytes=4.98 GiB` -> **`3.42 GiB` (`3,670,999,040 B`) saved!**
- **5 Global layers:** Win11 Level Zero VMM Paged KV active (`reserved=480.00 MiB VA`, `physical=0.00 MiB` at load, `page=2 MiB`).
- **Measured Windows GPU Dedicated VRAM:** `27.591 GiB` after load -> **`28.146 GiB` peak during simultaneous 43,958-token `12x4K` stress** (**`3.01 GiB` free headroom** — `0.75 GiB` lower than `llama.cpp` Vulkan's `~28.9 GiB`!).

## 2. Full-4K-Filled `12x4K` Simultaneous Stress Test (Zero Shared Prefix, Zero OOM)

| Metric | Result |
|---|---|
| Concurrent slots & context | `12` simultaneous unique prompts (`3663-3664` tokens/slot, **`43,958` total prompt tokens**) |
| Completion status | **`12/12`** (ZERO OOM, ZERO errors) |
| Global-window recall (pos ~0, 3,660+ tokens back) | **`12/12`** |
| Circular SWA-window recall (after >3.5x ring wrap) | **`12/12`** |
| Combined exact recall (both markers) | **`12/12`** |
| Total wall time / aggregate prompt ingestion | `28.341 s` (**`1,551.0 prompt tok/s`** + `206` decode tokens) |
| Peak Windows B70 Dedicated VRAM | **`28.146 GiB`** / `31.16 GiB` |

## 3. Head-to-Head `12x4K` Production Envelope (Before P0-1 vs After P0-1 vs `llama.cpp` Vulkan+MTP)

| Engine / Configuration | Peak / Load VRAM | 1-Slot tok/s | 12-Slot Burst Agg tok/s | TTFT p50 / max (s) | Quality | MTP |
|---|---:|---:|---:|---|---:|---|
| Arcane pre-HP-2 (static linear KV) | **OOM (>32 GiB)** | - | - | - | - | No |
| Arcane Wave HP-4 (`b33baa26a4`, Win11 VMM only) | `26.10 GiB` load (linear SWA) | `71.13` | `204.28` (`12/12`) | `1.021 / 1.321` | `52/52` | No |
| **Arcane Wave HP-6 (`a9aea74cae`, P0-1 Circular SWA + Win11 VMM)** | **`28.15 GiB` peak (44K live tok)** | **`76.20`** | **`223.44`** (`12/12`) | **`0.851 / 1.138`** | **`52/52`** | No |
| `llama.cpp` Vulkan + MTP reference | `~28.90 GiB` | `~85.0` (w/ MTP) | `189.30` (`12/12`) | `0.880 / 0.890` | `52/52` | Yes |

## 4. Next Gains Still Ahead

- **P0-1 alone** lifted `12x4K` aggregate throughput to **`223.44 tok/s`** (**`+18.0%` faster than `llama.cpp` Vulkan+MTP's `189.3 tok/s`**) while cutting full-4K peak VRAM to **`28.15 GiB`** and median TTFT to **`0.851 s`** (`-16.7%` vs HP-4) — **before P0-2 multi-slot Gemma-4 MTP and P0-3 batched prefill even land!**
- Axis-3 burst TTFT spread remains `3.10x` (`0.367s -> 1.138s`), cleanly isolating P0-3 batched prefill as the remaining latency win.
