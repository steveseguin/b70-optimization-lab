# Wave CR — Live Windows 11 Intel Xe-LPG Rebuild, Win32 SHA-NI Fix & End-to-End Qualification of the Vision / SHM / SHA-NI Stack

- **Date (UTC):** `2026-12-30`
- **Base commit:** `c338ccb042` (`origin/main`, Waves CK/CL/CN/CO/W75M5M-Host/CQ)
- **Host:** `AI-5090` — Intel Core Ultra 7 265K, Windows 11 Pro 25H2 x64
- **GPU & Driver:** Intel(R) Graphics (Xe-LPG, PCI `8086:7D67`, `0000:00:02.0`, 64 CUs), driver `32.0.101.9261`
- **Compiler:** Intel oneAPI `icx` 2026.2.1 (`-DB70_XE_LPG=1 -fsycl -fsycl-targets=spir64`) + MSVC `cl` 19.44 (`/std:c++20 /O2 /W4 /WX`)
- **Rebuilt worker artifact:** `arcane/build/windows-xe-lpg/arcane.exe` (`23,348,736` bytes, SHA-256 `76053b759877de20a364b95f577865edfc6dd4a2fa7a03c136f77236b48e0620`)
- **Raw JSON receipt:** [xelpg-vision-shm-shani-live-ai5090.json](xelpg-vision-shm-shani-live-ai5090.json)

---

## 1. Real Windows 11 Hardware Finding & Surgical Fix (`dense_prefix_ckpt.hpp`)

Live Win32 cross-process SHM ingress profiling uncovered a real Windows-only performance regression:

- `arcane/include/runtime/dense_prefix_ckpt.hpp` gated `B70_PCKPT_SHA_NI` on `!defined(_MSC_VER)`.
- On Windows 11 x64, **both** MSVC `cl` and Intel oneAPI `icx` (Windows MSVC ABI) define `_MSC_VER` and `_M_X64`, silently forcing scalar SHA-256 on Windows even on SHA-NI-capable CPUs (Intel Core Ultra 7 265K).
- Before the fix, 1080p RGB (`6,220,800` B) Win32 SHM ingress took **`17.916 ms`** p50 (slower than the legacy disk tempfile baseline at `10.023 ms`, which hashed via CPython OpenSSL SHA-NI).
- **Fix:** Enabled `B70_PCKPT_SHA_NI` on x64 Windows (`defined(_M_X64)` with `<intrin.h>` `__cpuid`/`__cpuidex`, preserving `!defined(__SYCL_DEVICE_ONLY__)`, runtime CPUID detection, and GCC/Clang `__m128i_u` UBSan alignment safety).
- **Verification:**
  - Windows 11 MSVC `/W4 /WX`: `test_minicpmo_slice_cache_cpu` **184/184 PASS (`sha_ni=1`)**, `test_vision_shm_ring_crosslang.py` **4/4 OK**.
  - Windows 11 Intel `icx` (`-DB70_XE_LPG=1 -fsycl`): clean incremental rebuild & link of `arcane.exe`.
  - WSL GCC + Clang ASan+UBSan & TSan: `test_vision_shm_ring_consumer_cpu` **27/27 PASS**, `test_minicpmo_slice_cache_cpu` **184/184 PASS (`sha_ni=1`)**, `test_dense_prefix_ckpt.py` **4/4 OK** (O2 + ASan/UBSan SHA-NI-vs-scalar differential + TSan).

---

## 2. Local Vision Checkpoint Inventory (Honest Scope)

No Qwen3.5 / Qwen3.5-MoE / Qwen4 / MiniCPM-o 5.5 vision `mmproj` checkpoints are stored locally on `AI-5090`. Live Xe-LPG GPU end-to-end qualification exercised both local vision checkpoints through the rebuilt `arcane.exe` and unmodified `arcane/serve/universal_server.py`, and native Win32 SHM ring ingress was verified cross-process with the compiled C++ `VisionShmRingConsumer`:

| Checkpoint | Weights (`B`) | Projector (`mmproj`) | Projector (`B`) |
| --- | ---: | --- | ---: |
| `LFM2-VL-1.6B-Q8_0.gguf` | `1,246,252,448` | `mmproj-LFM2-VL-1.6B-F16.gguf` | `830,339,008` |
| `gemma-4-12B-it-Q8_0.gguf` | `12,669,645,728` | `mmproj-gemma-4-12B-it-Q8_0.gguf` | `158,987,584` |

---

## 3. Live Xe-LPG Direct-Pipe Qualification (`arcane.exe --serve`)

### 3.1 Capability Honesty & Fail-Closed Protocol Guards

| Worker | `@@CAP` `vision` | `@@CAP` `shm_ring` | `max_slice_nums` / `vision_chunks` | `SR` reply | `IS` reply | `I ... max_slices=4` reply |
| --- | :---: | :---: | :---: | --- | --- | --- |
| `LFM2-VL-1.6B` (`lossless`) | `1` | `0` | absent | `@@ERR no_vision` | `@@ERR no_vision` | `@@ERR bad_request I: max_slices < 9 requires minicpmo5 vision (max_slice_nums=1)` |
| `gemma-4-12B-it` (`lossless`) | `1` | `0` | absent | `@@ERR no_vision` | `@@ERR no_vision` | `@@ERR bad_request I: max_slices < 9 requires minicpmo5 vision (max_slice_nums=1)` |

### 3.2 Legacy `I` Raw Token-ID Parity & Warm Cache Verification

All cases below store complete raw `generated_token_ids` arrays in `xelpg-vision-shm-shani-live-ai5090.json` and achieved **100% repeat greedy token-ID parity** (`run1 == run2`) plus warm `cached` hits (`0.000 cached` on worker):

| Model | Fixture | Dims | Rows | `I` Cold (ms) | `I` Warm (ms) | Greedy Output (`run1 == run2`) | Raw Token IDs |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| `LFM2-VL-1.6B` | `red_256x192` | `256×192` | 70 | `843.20` | `6.38` | `red` | `[1597]` |
| `LFM2-VL-1.6B` | `blue_256x192` | `256×192` | 70 | `839.26` | `7.34` | `blue` | `[24976]` |
| `LFM2-VL-1.6B` | `odd15_160x96` | `160×96` | 77 | `926.90` | `6.82` | `blue and yellow` | `[24976, 810, 9897]` |
| `LFM2-VL-1.6B` | `wide_512x128` | `512×128` | 64 | `714.95` | `7.05` | `The three colors listed from left to right are red, green, and blue.` | `[1098, 2204, 11277, ..., 7043, 523]` (16 toks) |
| `LFM2-VL-1.6B` | `ocr_ui_448x448` | `448×448` | 196 | `5,328.91` | `8.59` | `This image shows a computer screen with a code editor open, displaying a Python script with various lines of` | `[2443, 4646, ..., 5691, 803]` (20 toks) |
| `gemma-4-12B-it` | `red_256x192` | `256×192` | 80 | `136.89` | `6.55` | `<\|channel>thought\n<channel\|>Red` | `[100, 45518, 107, 101, 9264]` |

---

## 4. Live Unmodified `universal_server.py` HTTP Qualification

| Server Run | Ready (ms) | `/health` Honesty | Red / Blue / Green HTTP `200` | `max_slice_nums=4` / `extra_body=1` / `0` | Post-`400` Survival (Same PID, `0` Resets) |
| --- | ---: | --- | --- | --- | --- |
| `LFM2-VL-1.6B` (`lossless`) | `2,240.31` | `vision_shm_ring=false`, `omni_video_streaming=false`, `vision_max_slice_nums_default=9`, `client_capabilities.vision=true` | `red` (repeat exact), `blue`, `green` | `400` / `400` / `400` | PASS (`200` `"blue"`, `same_worker_pids=true`, `worker_resets=0`) |
| `LFM2-VL-1.6B` (`balanced`) | `2,175.77` | same (all honest) | `red` (repeat exact), `blue`, `green` | `400` / `400` / `400` | PASS (`200` `"blue"`, `same_worker_pids=true`, `worker_resets=0`) |
| `gemma-4-12B-it` (`lossless`) | `10,858.02` | same (all honest) | `Red` (repeat exact), `Blue`, `Green` | `400` / `400` / `400` | PASS (`200` `"Blue"`, `same_worker_pids=true`, `worker_resets=0`) |

- **Wave CQ `#795` live HTTP verification (`LFM2-VL-1.6B` lossless):**
  - `bench_vision._build_http_vision_payload(..., max_slice_nums=4, explicit_max_slice_nums=True)` emitted `"max_slice_nums": 4` and received HTTP **`400`** (`unsupported_input`: `"Per-request max_slice_nums < 9 requires a worker with max_slice_nums=1 capability (never silently drop slices)"`).
  - `_extract_http_cached_tristate` returned `null` (honest unknown, never fabricated `false`), `_derive_run_scope` classified as `unqualified`, and `compute_scope_fps` reported `committed_turn_fps` with `vit_gpu_fps=null` / `image_encode_fps=null` (zero fallback conflation).

---

## 5. Live Native Win32 SHM Ring vs Legacy Tempfile Ingress

Cross-process Windows 11 IPC: Python `VisionShmRing` (`CreateFileMappingW`) -> C++ `VisionShmRingConsumer` (`OpenFileMappingA` + `MapViewOfFile`, compiled with MSVC `cl /std:c++20 /O2 /W4 /WX`). Ring geometry: `3` slots (`18` frames published, `18` acked, `15` wraparounds, `in_flight_final=0`, `SR_CLOSE` exit `0`, bit-exact SHA-256 parity across all frames).

| Resolution | RGB Payload | Tempfile p50 (ms) | Win32 SHM Before Fix (Scalar SHA-256, ms) | Win32 SHM After Fix (Win32 SHA-NI, ms) | SHM Speedup vs Before Fix | SHM Speedup vs Tempfile | Tempfiles Created (SHM / Legacy) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `448×448` | `602,112 B` | `3.871` | `2.090` | **`0.284`** | **7.36×** | **13.63×** | `0` / `5` |
| `896×672` | `1,806,336 B` | `5.215` | `5.488` | **`1.231`** | **4.46×** | **4.24×** | `0` / `5` |
| `1920×1080` | `6,220,800 B` | `10.141` | `17.916` | **`3.803`** | **4.71×** | **2.67×** | `0` / `5` |

---

## 6. Post-Run Safety & Hygiene Receipt

- **Orphan `arcane.exe` / `b70_engine.exe` processes:** `0` (`pre=0`, `post=0`)
- **Windows System Event Log WHEA / Display / GPU driver fault delta:** `0` (`pre=0`, `post=0`)
- **Local username / home-path leaks in receipts:** `0`
