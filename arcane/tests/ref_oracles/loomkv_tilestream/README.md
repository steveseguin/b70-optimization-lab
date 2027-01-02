# LoomKV TileStream & FragPack (`K11`) — Pure ISO C99 Zero-Heap Reference Oracle & Simulator

Pure **ISO C99** (`MIT-0`, zero external deps, **zero heap allocations** inside `loomkv_tilestream.c`, verified via `nm -u`) reference oracle and state-machine simulator for Backlog **`K11`**:

- **`LoomKV TileStream`:** Lossless BF16 byte-split (`hi = sign + exp[7:1]`, `lo = exp[0] + mant[6:0]`) + 2-level 3-bit **SG16 register-swizzle codebook** (**NO SLM LUT** — fits all 14 active byte symbols + 2 sentinel lanes inside one 16-lane SG16 register).
- **Fail-closed framing & atomic rollback:** 80-byte explicit little-endian header (`magic`, `version`, `flags`, `codec_mode`, `rows`, `cols`, `tile_id`, `generation` ABA token, `raw_bytes`, `packed_bytes`, `sec_sym_count`, `raw_hi_count`, `cb_sg16[16]`, `payload_digest64` FNV-1a64, `header_crc32c` Castagnoli CRC-32C), automatic raw uncompressed fallback (`packed_bytes <= raw_bytes + 80`), zero-pad checks, and read-only escape-count validation pre-pass guaranteeing `bf16_out` is 100% untouched on any error.
- **Deferred batched store length table + 4-buffer load-ring state machine:** Explicit `ord=1 COPY` / `ord=0 CCS` FIFO ring preventing `Store -> Load` blocking stalls by refusing loads on unflushed `PENDING` length entries and committing lengths in 1 batched fence per wave.
- **`FragPack` `128x128` tile coordinate/stride mapper:** Pure index math + bounds checking for Intel Xe2 `dpas.8x8` (`ROW_8X8`, `VNNI_8X8` 32-bit K-pair packing, and `ROW_8X8_SWZ` XOR column-block swizzle).

Files in this directory:
- [`loomkv_tilestream.h`](../../../include/runtime/loomkv_tilestream.h) — Public ABI (`lkv_` / `LKV_` namespace, disjoint from `arc_loom_*`, `br_*`, `coda_*`).
- [`loomkv_tilestream.c`](./loomkv_tilestream.c) — Pure C99 zero-heap implementation (`memset` and `__stack_chk_fail` only in `nm -u`).
- [`test_loomkv_tilestream.c`](./test_loomkv_tilestream.c) — 6-suite verification harness (primitives, 0-ULP roundtrips, honest ratios, fail-closed rollback, deferred store table, 10,000-tile 4-buffer ring wraparound stress, and FragPack bijection/interplay).

---

## 1. Non-Duplication & Ecosystem Interplay

| Companion Kit | Shared Scope / Difference | How K11 Composes |
| :--- | :--- | :--- |
| **`pro_kv_keepl0_ref`** (`arc_loom_*`) | Already models `PRO-KV` pre-RoPE mean removal, `KeepL0` Layer-0 FP16 policy, and a minimal `128x4x128` `TileStream` + `FragPack` record layout (codebook digest only, no payload digest, no ABA/tile_id framing, no raw fallback in TS, no load ring, no `dpas.8x8` coordinate mapper). | Distinct `lkv_` symbols link cleanly alongside `arc_loom_*`. **`LoomKV`** is **lossless** (`0`-ULP BF16); **`KeepL0`** preserves Layer-0 keys in FP16; **`PRO-KV`** is opt-in `Balanced` quant (never mix `Lossless` and `Balanced` metrics). |
| **`bigrabbit_coda_vmm_ref`** (`br_*` / `coda_*`) | `BigRabbit` (`K2b`) dynamically resizes VRAM slabs between KV and MoE experts (`offset = 0`, zero copy); `Coda` (`K12b`) amortizes PCIe H2D traffic via sparse-draft / full-verify with hybrid 3:1 `GDN` segment boundaries and `FNV-1a64` + ABA checks. | **Multiplicative layering:** `Coda` cuts *PCIe H2D reads per verify*; `LoomKV TileStream` cuts *bytes per transferred KV tile* (`~0.695–0.702x` on synthetic skewed BF16); `BigRabbit` adjusts *total VRAM KV slab capacity* without copying. |

---

## 2. Measured Offline Compression Ratios (`[MODEL_ASSUMPTION]` — NOT Real Silicon Receipts)

> All LLM-like distributions below are **synthetic offline generators** tagged **`[MODEL_ASSUMPTION]`**. Native Intel Xe2 (`B70`, `B580`, `B50`, `B60`) KV-cache compression ratios, DRAM/SSD Cliff goodput, and prefill delta remain **`N/A`** until real silicon receipts land.
>
> **Mathematical floor:** Keeping `lo` verbatim (8 bits) + primary 3-bit code (3 bits) sets an exact minimum payload ratio of **`11 / 16 = 0.6875x`** (plus `80 B` wire header -> `0.6899x` on `32 KiB` tiles, `0.6881x` on `128 KiB` tiles).

| Workload (`[MODEL_ASSUMPTION]` where noted) | Shape | Raw (B) | Packed (B) | Wire Ratio | Payload Ratio | Pri / Sec / Esc | Raw Fallback | vs `0.72x` Target |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| `LLM-tight` (Gauss `sigma=0.55`, 0.39% `10x` outliers) `[MA]` | `512x128` | `131,072` | `91,052` | **`0.6947x`** | `0.6941x` | `96.87% / 3.00% / 0.13%` | `0` | Under `0.72x` |
| `LLM-tight` `[MA]` | `128x128` | `32,768` | `22,816` | **`0.6963x`** | `0.6938x` | `97.02% / 2.84% / 0.13%` | `0` | Under `0.72x` |
| `LLM-skew-exp` (6 dom `hi`, 5.7% tail, 0.8% outliers) `[MA]` | `512x128` | `131,072` | `91,916` | **`0.7013x`** | `0.7007x` | `94.58% / 4.83% / 0.59%` | `0` | Under `0.72x` |
| `LLM-skew-exp` `[MA]` | `128x128` | `32,768` | `23,012` | **`0.7023x`** | `0.6998x` | `94.70% / 4.85% / 0.45%` | `0` | Under `0.72x` |
| `LLM-wide-out` (Gauss `sigma=1.8`, 5% up to `33x` outliers) `[MA]` | `512x128` | `131,072` | `92,040` | **`0.7022x`** | `0.7016x` | `93.36% / 6.31% / 0.33%` | `0` | Under `0.72x` |
| `Spread-20exp` (20 uniform `hi` bands — exceeds 14-sym CB) `[MA]` | `512x128` | `131,072` | `125,344` | **`0.9563x`** | `0.9557x` | `35.52% / 35.03% / 29.45%` | `0` | **Above `0.72x`** (honest limit) |
| `Uniform-random BF16` | `128x128` | `32,768` | `32,848` | **`1.0024x`** | `1.0000x` | `0.00% / 0.00% / 0.00%` | **`1`** | Clean raw fallback (`raw + 80 B`) |
| `ALL-65536-BF16-patterns` (every `sNaN`, `qNaN`, subnormal, `±Inf`, `±0`) | `256x256` | `131,072` | `131,152` | **`1.0006x`** | `1.0000x` | `0.00% / 0.00% / 0.00%` | **`1`** | Clean raw fallback (`raw + 80 B`) |
| `All-zero (0x0000)` / `All-0xFFFF (qNaN)` / `Specials` | `128x128` | `32,768` | `22,608` | **`0.6899x`** | `0.6875x` | `100.00% / 0.00% / 0.00%` | `0` | Exact `11/16` floor + `80 B` |
| `Force-raw (all-zero)` | `128x128` | `32,768` | `32,848` | **`1.0024x`** | `1.0000x` | `0.00% / 0.00% / 0.00%` | **`1`** | Exact `raw + 80 B` |

Every single row passed exact **`0`-ULP bit-identical roundtrip (`memcmp == 0`)**, including exact preservation of signaling/quiet NaN payload bits and subnormals.

---

## 3. Hard Mathematical & Security Invariants

1. **Zero heap, zero `libm` in library:** `loomkv_tilestream.c` uses only `<stddef.h>`, `<stdint.h>`, `<string.h>` and stack-only `uint32_t hist[256]`. Verified via `nm -u loomkv_tilestream.o` -> only `memset` and `__stack_chk_fail`.
2. **SG16 register-swizzle codebook (NO SLM LUT):** `sg16_lut[0..6]` = primary symbols (`0..6`), `[7] = 0` sentinel, `[8..14]` = secondary symbols (`0..6`), `[15] = 0` sentinel. All 14 active bytes are strictly distinct (even on degenerate all-zero tiles). Lookup/decode use a branchless 16-lane scan modeling Intel Xe2 `sub_group_shuffle` with zero data-dependent table indexing.
3. **Worst-case bounded wire size:** Compressor chooses `LKV_MODE_RAW_BF16` whenever `compressed_payload >= raw_bytes`, guaranteeing **`packed_bytes <= raw_bytes + 80`** on every input.
4. **Fail-closed header + guaranteed atomic rollback:** Little-endian manual serialization (zero unaligned casts/padding leaks). Checks `magic`, `version`, `CRC-32C` over `[0..75]`, reserved zero fields, known flags, overflow-safe shape, `raw_bytes == rows*cols*2`, codebook uniqueness, optional `shape`/`tile_id`/`generation` (ABA)/`codebook` expectations, exact `in_len == packed_bytes` (rejects truncation and trailing bytes), `FNV-1a64` payload digest, zero-filled 4-byte alignment pads and unused 3-bit tail bits, and a **read-only escape-count pre-pass** (`pri_esc == sec_sym_count`, `sec_esc == raw_hi_count`) **before modifying a single byte of `bf16_out`**.
5. **No `Store -> Load` blocking stall:** `lkv_load_ring_enqueue_copy` fails closed with `LKV_ERR_STALL_HAZARD` if the tile's length entry in `lkv_store_len_table_t` is still `PENDING`. Flushing commits an entire wave in **1 batched readback fence** (`313` fences for `10,000` tiles in batches of `32` — `31.95x` reduction).
6. **4-buffer FIFO ring invariant:** `lkv_load_ring_audit` verifies strict phase ordering `CCS_READY -> CCS_IN_FLIGHT -> COPY_READY -> COPY_IN_FLIGHT -> FREE`, exact pointer modulo-4 consistency, and monotonic fence completion (`ord=1 COPY` strictly precedes `ord=0 CCS`). Simulated `10,000`-tile stress achieved **`9,687` concurrent `COPY+CCS` overlap ticks**, **`0` blocking stalls**, and full leak-free drain (`active_count == 0`).
7. **`FragPack` `128x128` bijection:** Exhaustively verified across all `16,384` coordinates for all 3 modes (`ROW_8X8`, `VNNI_8X8` adjacent even/odd rows per 32-bit dword, `ROW_8X8_SWZ` XOR column-block swizzle). Byte-split encoding yields **identical `packed_bytes`** across row-major and FragPack permutations.

---

## 4. `steve-b70s` K11 Integration Checklist

- [ ] **Map `lkv_sg16_shuffle_u8` to native Xe2 `sub_group_shuffle` (SG16, zero SLM):** Keep the 16-byte codebook in one SG16 register (`lanes 0..6` primary, `8..14` secondary), and benchmark `0 B` spill across both `bmg_g31` (`B70`) and `bmg_g21` (`B580`/`B50`/`B60`).
- [ ] **Use a real-KV entropy calibration gate:** On live model BF16 KV dumps (Llama/Qwen/Gemma/Mistral), measure per-layer `hi`-byte concentration. Notice `Spread-20exp` hit `0.9563x` — bypass compression cleanly (`raw_fb = 1` or per-layer disable flag) when compressed ratio exceeds a configured benefit cutoff (e.g., `> 0.85x`) to protect prefill (`<= 3%` delta gate).
- [ ] **Separate L0 command queues for `ord=1 COPY` and `ord=0 CCS`:** Wire `lkv_store_len_table_t` flush into a single batched D2H copy/fence per layer or chunk (never per-tile blocking readback), and size the 4-slot bounce ring from VRAM headroom outside `K2` `Never-OOM` + `BigRabbit` (`K2b`) slabs (never attach bounce slots to IPC `AllReduce`, Trap #6).
- [ ] **Compose safely with `BigRabbit` (`K2b`), `Coda` (`K12b`), and `KeepL0` (`K12`):** Store `LoomKV` frames inside `Coda` host-RAM DMA segments (preserving hybrid 3:1 `GDN` macro-block boundaries and keeping `GDN` recurrent state uncompressed FP32/FP16 on-device, Trap #19). Keep `KeepL0` Layer-0 keys lossless FP16/BF16.
- [ ] **Up-level digest for untrusted storage:** `FNV-1a64` + `CRC-32C` protect against accidental DMA flips/truncation; wrap cross-host or untrusted NVMe cache artifacts in cryptographic `SHA-256` / `BLAKE3` before accepting them.
- [ ] **Verify on Win11 WDDM (`<50 ms` spin cap) and Linux L0:** Confirm `ndiff = 0` / `KL <= 1e-4` vs raw BF16, zero `Store -> Load` blocking stall in L0 profiler trace, and keep native `Lossless` receipts separate from `Balanced` (`PRO-KV`/`k8v4`) and `--vram-cap` sims (`bmg_g21` stays `N/A` until real silicon receipts land).

---

## 5. Build, Zero-Heap Audit & Verified Offline Results

```bash
# 1. Verify zero heap & strict ISO C99 object symbols
gcc -std=c99 -O2 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off \
    -c loomkv_tilestream.c -o loomkv_tilestream.o
nm -u loomkv_tilestream.o
# Expected: ONLY memset and __stack_chk_fail (no malloc/calloc/realloc/free/libm)

# 2. Build & run full test suite under ASan + UBSan
gcc -std=c99 -O2 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off \
    -fsanitize=address,undefined loomkv_tilestream.c test_loomkv_tilestream.c \
    -lm -o test_loomkv_tilestream
./test_loomkv_tilestream

# 3. Clean up build outputs
rm -f loomkv_tilestream.o test_loomkv_tilestream
```

- **Compiler:** `gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0`
- **Result:** **`PASS` | `6/6` suites | `633,164` assertions | `0` failures | `0` warnings | `0` ASan/UBSan errors | `0` heap allocations in `loomkv_tilestream.c`**
- **Ring stress:** `10,000` tiles (`2,500` wraps of 4-slot ring, batch size `32`), **`9,687` overlap ticks**, **`313` batched readback fences**, **`0` blocking stalls**, **`0` leaks** (`lkv_load_ring_is_drained == 1`).
