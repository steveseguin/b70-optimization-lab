# Wave `[b70-w75m5l-picture-slab-and-vram-snap]` (v4) — `MiniCPM-o 5.5` Direct-to-VRAM `picture_slab_`, Adaptive VRAM Duplex `SNAP`/`REWIND` Pool, `KP` Visual Append & Text-Only Embed Skip (`steve-b70s`)

- **Date (UTC):** 2026-12-31
- **Host:** `steve-b70s` (1× Intel Arc Pro B70 / BMG-G31, `0000:43:00.0`, 32,656 MiB VRAM, 117 GiB RAM)
- **models:** `opus=claude-opus-5-6(high,impl) kimi=k3.2-flash(high,contracts+bench-harness) astra=gpt-6.3-astra(high,ro-audit-v1+v2+v3+v4) carbon=gemini-4-pro(scout+ro-audit-v1+v2+v3+v4)`
- **playbook:** `no-change(uses established direct-to-slab VRAM reuse, lazy adaptive SNAP pool, and single-wait D2D patterns)`
- **Base Binary SHA-256:** `fb3fad06b2d95098065569823f1dad56d6bc9c6cb14880d80cc6db8107be4391` (Wave 5 v2)
- **Wave 6 v4 Binary SHA-256:** `2f31dcdaa5a98e5ab4acdd2610c4e5006a64c1fc5dcab07c49c7a990e32729db` (supersedes v1 `a6d934df669488a0f03fac7aec23505ea4e3175931333f37cb746d09d86ba6d5`, v2 `a3501496c6e2cd88b39e7eedc2d12f986ce18944b58707e8e02489a94018f50c`, and v3 `03c13983ae9f6023b24a3159f579146ee9ebf1b98f150b6792bf63b067117375`; dual-install verified equal across build output, `arcane/build/b70_engine`, and local install)
- **`.ze_info` Tuple Diff:** `[75, 6583, 19, 17, 42] → [75, 6583, 19, 17, 42]` (`spill_added=[]`, `spill_removed=[]`, `resource_added=[]`, `resource_removed=[]`, `new_or_changed=[]`, `ocloc_nonzero_spills=[]`)
- **Env / Fence Discipline:** `arcane/tests/arcane_kernel_gate.py env-check --no-allowlist` **`0/69`** (`0` new `getenv()`), `FORBIDDEN_FILES_CLEAN=1` (zero edits to `arcane/include/kernels/*`, `arcane/src/models/model_graph.hpp`, `arcane/src/models/qwen35_tap.hpp`, `arcane/tools/serve_stdin_reader.hpp`, `arcane/benchmarks/*`, or `arcane/serve/*`).
- **`dmesg` Delta:** `pre_lines=4225`, `post_lines=4225`, `diff_lines=0`, `TOTAL_NEW_GPU_FAULTS=0`
- **Tap Contract Note (v3 Astra v2 P1 Fix):** `Qwen35TapInterface::set_hidden_state_sink()` all-`M`-rows contract is preserved (`qwen35_tap.hpp:106-109` is fenced in Wave 6); `forward_chunk()` calls `fill_hidden_sink(M)`. Compact TTS filtering helper `fill_hidden_sink(M, tokens)` remains ready for explicit opt-in once `qwen35_tap.hpp` is unfenced.
- **Companion JSON Receipt:** [`results/minicpmo55-w75m5l-picture-slab-vram-snap-steve-b70s.json`](minicpmo55-w75m5l-picture-slab-vram-snap-steve-b70s.json)

## Summary of Changes (3 Production Files, 1 New Contract Test)

- [`arcane/src/models/minicpmo_vision.hpp`](../arcane/src/models/minicpmo_vision.hpp) (`+95/-0`): Added `PlannedLayout`, `plan_rgb_layout()`, and `encode_rgb_to_device()` writing encoded batches D2D out of `d_out` before reuse (`encode_rgb()` preserved byte-for-byte).
- [`arcane/src/models/qwen35_graph.hpp`](../arcane/src/models/qwen35_graph.hpp) (`+292/-36`): Direct `#include <new>`; MiniCPM-o `picture_slab_` default `128 MiB` (`16,384` rows) reusing `B70_VISION_DEV_MB` (`minicpmo ? 128 : 256`, `0` net new env vars); fixed `vision_vram_bytes()`; direct-to-slab `add_minicpmo_picture()` with LRU victim host materialize+rebind first, deferred `trim_picture_host_cache()` after publication succeeds (v2 Astra P2-3), `materialize_picture()` queue-drain guard using `devs[0].q.wait_and_throw()` inside `catch (...)` (v2 Carbon P2-5 + v4 Astra v3 P1-1 CI compatibility fix for `test_vision_mode_collision_and_wide_ctx.py`), `reserve_minicpmo_slab()` full query+alloc `bad_alloc`/`sycl::exception` host fallback (v3 Astra v2 P2-3), and mode-switch refresh; text-only `launch_embed_lookup` span skip in `run_trunk()`; TTS `kTtsTextVocab = 248144` compact helper `fill_hidden_sink(M, tokens)` (default `tokens = nullptr`, `forward_chunk()` calls `fill_hidden_sink(M)` to preserve `Qwen35TapInterface` all-`M` contract, v3 Astra v2 P1); lazy adaptive `4 → 2 → 0` VRAM Duplex `SNAP`/`REWIND` pool with single wait, overflow-safe `optional_vram_bytes()` subtracting `kv_physical_bytes(0)` from `limit` (v2 Astra P1-1), multiplication-overflow guard on `n * slot_bytes` (v4 Carbon v3 P2-2), and full query+alloc fallback guard in `ensure_vram_snap_pool()` (v3 Carbon v2 P2-1).
- [`arcane/tools/b70_engine.cpp`](../arcane/tools/b70_engine.cpp) (`+24/-8`): `HiddenCapture::collect` accepts packed or full chunks; `"IS"` preserves `prompt_tap_ready`; `KP` allows picture/audio append scoped to `qwen35`/`qwen35moe`.
- [`arcane/tests/test_minicpmo_w75m5l_contracts_cpu.py`](../arcane/tests/test_minicpmo_w75m5l_contracts_cpu.py): Extracted C++20 contract probes + Mutations 1–6 incl. v3 `fill_hidden_sink(M)` generic all-`M` contract (`[248144, 5]` generic vs opt-in), deferred-copy `VisionQueue` + missing-wait mutation (Astra v2 P2-4), nonzero-`kv_physical_bytes(0)` `4→2→0` + overflow clamp + Mutation 4, and v4 real extracted `queue_recurrent_copies`/`copy_recurrent_state`/`copy_recurrent_state_dev`/`reserve_minicpmo_slab` with data-bearing conv+ssm save/restore (skipping non-recurrent layer), 1-wait VRAM vs 3-wait host restore, mid-copy/wait throw-drain `q.wait()` checks, outer `std::bad_alloc` & non-`memory_allocation` `sycl::exception` fallbacks, `n * slot_bytes` overflow guard, and Mutations 5 & 6 (`Ran 4 tests — OK`).

## Gate Results (8/8 Live Card-0 Steps Passed on Single Final v4 Binary)

### 1. Duplex VRAM `SNAP`/`REWIND` Pool ABBA (`BASE → NEW → NEW → BASE`, 4-Slot Adaptive Pool)

- Pool startup log: `[Qwen35] Wave-75M5L: VRAM duplex SNAP pool = 4 slots (251.25 MiB)` (`65,863,680 B` per slot)
- **All-4-Slot Warm Median `SNAP` (Lossless):** `38.0012 ms → 0.3361 ms` (**`113.1×` faster**)
- **All-4-Slot Warm Median `REWIND` (Lossless):** `5.7619 ms → 0.3356 ms` (**`17.2×` faster**)
- **Cold Slot-0 First `SNAP` / `REWIND` (Lossless):** `35.3565 → 2.2968 ms` / `6.7317 → 0.3810 ms` (`new_lossless_new0`)
- **Balanced (`new_balanced_new0`):** cold `2.1631 / 0.3642 ms`, warm median `0.3305 / 0.3313 ms`
- **Parity & Safety:** `within_leg_exact_all_legs=True`, `base_vs_new_lossless_exact=True` (**`64/64`**, SHA-256 `48dfe061a2add5039af0024f0870533187a692151b360071e94e7975a6e0fc1e`), `base_vs_new_balanced_exact_info=True`, `all_legs_wraparound_ok=True`, `all_legs_later_pos_invalidation_ok=True`.

### 2. Direct-to-VRAM `picture_slab_` & 32-Frame 1080p LRU Eviction (`B70_PROF=1 B70_VISION_DEV_MB=128`)

- Startup log: `[Qwen35] MiniCPM-o picture_slab_: 128.00 MiB (16384 rows)` (`16384 // 578 = 28` frame capacity → `>= 4` forced LRU evictions across 32 distinct 1080p frames).
- **Fresh Single-1080p Prefill (`prefill_steps=1`):**
  - `NEW`: **`image_d2d=9` (`2.25 µs/lnch`, `234.3 GB/s`), `image_h2d=0`** (`replaces_h2d=True`)
  - `BASE`: `image_d2d=0`, `image_h2d=9` (`30.19 µs/lnch`, `17.4 GB/s`)
- **32-Frame 1080p LRU Eviction (`prefill_steps=4`, distinct `ocr_ui` `frame0` evicted ×2 + `minicpmo_1080p` `frame31` resident ×2):**
  - `NEW`: **`image_d2d=18` (`2.20 µs/lnch`, `238.6 GB/s`) + `image_h2d=18` (`30.80 µs/lnch`, `17.1 GB/s`)**, both deterministic & exact.
  - `BASE`: `image_d2d=0`, `image_h2d=36` (`30.68 µs/lnch`, `17.1 GB/s`; no slab expectations on `BASE`).
  - **Cross-frame non-swap proof:** `cross_frame_distinct=True` (`frame0 != frame31`), `frame0_matches_base=True`, `frame31_matches_base=True`.

### 3. `KP` Visual Append Reuse (`prefix_len=77`, `prompt2_len=158`)

- **`BASE` Lossless diagnostic:** `restored=0, eval=158` (`61.67 / 61.43 ms`)
- **`NEW` Balanced:** **`restored=77, eval=81`** (`42.02 / 41.74 ms`), deterministic **`16/16`** exact tokens
- **`NEW` Lossless:** **`restored=77, eval=81`** (`49.03 / 48.90 ms`), deterministic **`16/16`** exact tokens

### 4. Unprofiled Single-Frame 5-Resolution ABBA (`BASE → NEW → NEW → BASE`, `#790` Separated Metrics)

> All speedup ratios below are rounded directly from the raw `ms` values (`base_encode_cold_ms / new_encode_cold_ms`, fixing Astra v3 P2-3).

**Balanced (`5/5` bit-exact across all 4 legs):**

| Case | `encode_cold_ms` (B→N) | `image_encode_fps` (B→N) | `arrival_to_fed_ms` (B→N) | `raw_frame_e2e_fps` (B→N) | `ttft_fps` (B→N) | `committed_turn_fps` (B→N) | Exact 4/4 |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `minicpmo_1080p` | `154.0 → 151.5` (`1.017×`) | `6.490 → 6.600` | `395.63 → 390.11` | `2.525 → 2.565` | `2.525 → 2.565` | `1.310 → 1.315` | `True` (`d247aa7031e0`) |
| `minicpmo_720p` | `82.0 → 81.5` (`1.006×`) | `12.200 → 12.275` | `192.98 → 192.90` | `5.180 → 5.185` | `5.180 → 5.185` | `2.150 → 2.150` | `True` (`6df5668acb2a`) |
| `minicpmo_896x896` | `53.5 → 52.5` (`1.019×`) | `18.695 → 19.050` | `149.78 → 148.92` | `6.680 → 6.715` | `6.670 → 6.715` | `2.175 → 2.175` | `True` (`177d6e8195bc`) |
| `minicpmo_448x448` | `11.0 → 11.0` (`1.000×`) | `90.910 → 90.910` | `60.33 → 59.95` | `16.580 → 16.680` | `16.565 → 16.670` | `3.535 → 3.555` | `True` (`be18396b7f4b`) |
| `vis_896` | `54.0 → 53.0` (`1.019×`) | `18.520 → 18.870` | `150.19 → 146.63` | `6.655 → 6.820` | `6.655 → 6.820` | `2.170 → 2.190` | `True` (`633283e99ae3`) |

**Lossless (`5/5` bit-exact across all 4 legs):**

| Case | `encode_cold_ms` (B→N) | `image_encode_fps` (B→N) | `arrival_to_fed_ms` (B→N) | `raw_frame_e2e_fps` (B→N) | `ttft_fps` (B→N) | `committed_turn_fps` (B→N) | Exact 4/4 |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `minicpmo_1080p` | `276.5 → 274.0` (`1.009×`) | `3.620 → 3.650` | `584.95 → 588.28` | `1.710 → 1.700` | `1.710 → 1.700` | `1.035 → 1.030` | `True` (`d247aa7031e0`) |
| `minicpmo_720p` | `139.0 → 139.0` (`1.000×`) | `7.195 → 7.190` | `305.11 → 304.71` | `3.275 → 3.280` | `3.275 → 3.280` | `1.700 → 1.705` | `True` (`6df5668acb2a`) |
| `minicpmo_896x896` | `93.5 → 93.5` (`1.000×`) | `10.695 → 10.695` | `240.87 → 237.86` | `4.150 → 4.205` | `4.150 → 4.205` | `1.775 → 1.785` | `True` (`b918dc4a28a4`) |
| `minicpmo_448x448` | `23.0 → 23.5` (`0.979×`) | `43.480 → 42.575` | `79.18 → 78.68` | `12.625 → 12.710` | `12.625 → 12.705` | `3.340 → 3.340` | `True` (`be18396b7f4b`) |
| `vis_896` | `93.5 → 92.0` (`1.016×`) | `10.695 → 10.870` | `237.84 → 234.89` | `4.200 → 4.260` | `4.200 → 4.260` | `1.785 → 1.790` | `True` (`633283e99ae3`) |

### 5. Separate Cohort (`#790`): SHM 4-Slot Ring CPU-Producer Overlap & Multi-Frame Packed Overview

> Reported strictly separately from single-frame full-detail ABBA (`abba_single_frame_contaminated=False`). Ratios are rounded directly from raw `overlap / serial` ms values.

- **SHM 4-Slot Ring CPU-Producer Overlap (8 fresh frames, SHA-NI-free producer, clean teardown):**
  - `448x448_ms1` (`ms=1`): serial `152.865 ms` → overlap `94.913 ms` (**`0.621×`**), `wraparound=12`, `in_flight=0`, `aborted=0`, `exact=True`.
  - `720p_ms9` (`ms=9`): serial `660.206 ms` → overlap `658.875 ms` (**`0.998×`**), `wraparound=28`, `in_flight=0`, `aborted=0`, `exact=True`.
- **Multi-Frame Packed Overview (`1..4` frames in single thinker `F` forward, `ms=1`):**
  - `overview_448_ms1`: `n=1` `18.557 eff FPS` (`enc=11.0, pf=41.65 ms`), `n=2` `27.466 eff FPS` (`enc=22.0, pf=49.49 ms`), `n=3` `32.501 eff FPS` (`enc=33.0, pf=57.35 ms`), `n=4` `32.581 eff FPS` (`enc=44.0, pf=75.84 ms`).
  - `sd_720p_ms1`: `n=1` `17.064 eff FPS` (`enc=16.0, pf=39.78 ms`), `n=2` `23.431 eff FPS` (`enc=32.0, pf=48.52 ms`), `n=3` `27.027 eff FPS` (`enc=48.0, pf=56.30 ms`), `n=4` `26.953 eff FPS` (`enc=64.0, pf=75.24 ms`).

### 6. `8K` & `131K` VRAM Admission & Headroom

- **Total new Wave 6 VRAM additions:** `128.00 MiB` (`picture_slab_`) + `251.25 MiB` (`4`-slot `SNAP` pool) = **`379.25 MiB`** (`320.75 MiB` below `700.0 MiB` sprint ceiling). Note: the `+289.95 MiB` `xpu-smi` delta across the first-`SNAP` probe includes `+38.70 MiB` of probe-prefill KV/scratch/driver overhead beyond the `251.25 MiB` pool allocation itself.
- **`ctx=8192`:**
  - Balanced: startup `21.36 GiB` → `xpu-smi` `22,031.05 → 22,321.00 MiB` (`+289.95 MiB`).
  - Lossless: startup `21.36 GiB` → `xpu-smi` `22,031.05 → 22,321.00 MiB` (`+289.95 MiB`).
- **`ctx=131072`:**
  - Balanced: startup `23.70 GiB` → `xpu-smi` `24,431.06 → 24,721.01 MiB` (`24.14 GiB` device total, `3.36 GiB` below `27.5 GiB` cap).
  - Lossless: startup `23.70 GiB` → `xpu-smi` `24,431.05 → 24,721.00 MiB` (`24.14 GiB` device total, `3.36 GiB` below `27.5 GiB` cap).

### 7. Golden Anchors, `ocr_ui_1920x1080`, `Qwen3.5-9B` Text Smoke & CPU/CI Tests

- **Lossless Golden Anchors:** `vis_896` **`64/64`** (`eebe6a1d823a7fa705d556f5a7722e6c56ab03cf4a2a725de76bf62798cf8442`), `minicpmo_448x448` **`32/32`** (`be18396b7f4b8b6fe4e0bf64e8ec486146098de566afd9f5680eda414a8cb754`) — exact on both `BASE` and `NEW`.
- **`ocr_ui_1920x1080` (canonical Wave 5 prompt w/ thinking-disabled suffix, `637` prompt tokens):**
  - `new_balanced`: **`6/6` ws+CI**, `enc=154.0 ms`, `pf=206.25 ms`, `dec=144.395 tok/s`, SHA `f9f4ae9ec652002a`.
  - `new_lossless`: **`6/6` ws+CI**, `enc=278.0 ms`, `pf=266.96 ms`, `dec=138.968 tok/s`, SHA `c83544a75d6ffbcb`.
  - `base_lossless`: **`6/6` ws+CI**, `enc=288.0 ms`, `pf=281.82 ms`, `dec=138.935 tok/s`, SHA `c83544a75d6ffbcb` (`new_vs_base_lossless_exact=True`).
- **`Qwen3.5-9B-Q8_0.gguf` Warm Text Smoke (`restored=[0,0,0]`):**
  - Balanced P512 median: `333.21 → 333.45 ms` (`1536.57 → 1535.46 tok/s`)
  - Lossless P512 median: `339.44 → 340.05 ms` (`1508.37 → 1505.66 tok/s`)
  - Lossless 3-prompt `64`-token decode: **`3/3` `64/64` bit-exact** (`bit_exact_all_prompts=True`, `all_64_of_64=True`).
- **CPU / Sanitizer / Contract / Standalone CI Harnesses:**
  - `test_minicpmo_w75m5l_slab_snap_cpu.cpp`: ASan `PASS checks=104829 failures=0`, TSan `PASS checks=77715 failures=0`
  - **2 standalone CI harnesses:** `test_vision_mode_collision_and_wide_ctx.py` **PASS**, `test_qwen35_vision_copy_profile.py` **PASS**
  - **6 `unittest` files** (`contracts`, `797`, `hc_key`, `stage3a/b/c`): **`Ran 24 tests in 18.114s — OK`**

## Audits

- **v1 Audits (binary `a6d934df…`):** Carbon Pro `PASS_WITH_NITS (P0=0 P1=0 P2=7)`; Codex Astra 6.3 (`high`) `FAIL (P0=0 P1=2 P2=5)` → fixed in v2.
- **v2 Audits (binary `a3501496…`):** Carbon Pro `PASS_WITH_NITS (P0=0 P1=0 P2=5)`; Codex Astra 6.3 (`high`) `FAIL (P0=0 P1=1 P2=3)` → fixed in v3.
- **v3 Audits (binary `03c13983…`):** Carbon Pro `PASS_WITH_NITS (P0=0 P1=0 P2=2)`; Codex Astra 6.3 (`high`) `FAIL (P0=0 P1=1 P2=3)` → fixed in v4 (`2f31dcda…`: `materialize_picture()` `wait_and_throw()` restoring `test_vision_mode_collision_and_wide_ctx.py` CI compatibility, `n * slot_bytes` overflow guard, `#include <new>`, real extracted recurrent copy helpers + outer-catch/drain/overflow tests + Mutations 5 & 6, direct ratio rounding from raw `ms`, accurate 6-unittest + 2-standalone test breakdown; retained non-blocking `P2-1`: deferred `trim_picture_host_cache()` can leave host usage above `picture_host_cap_` after an encode/publication exception following victim demotion).
- **v4 Audits (binary `2f31dcda…`):**
  - **Codex Astra 6.3 (`high`, read-only):** **`PASS_WITH_NITS (P0=0 P1=0 P2=2)`** — non-blocking: `P2-1` deferred-trim host-cap exception explicitly disclosed above & in `CURRENT.md`; `P2-2` test follow-up (`SIZE_MAX/4+2` wraparound input + guard-removal mutation) deferred (production guard verified correct).
  - **Gemini 4 Carbon Pro (`research/pro`, read-only):** **`PASS_WITH_NITS (P0=0 P1=0 P2=2)`** — non-blocking: `models:` stamp typo cleaned to `ro-audit-v1+v2+v3+v4`; minor `reserve_minicpmo_slab` double-OOM `-> 0` branch test follow-up deferred.
