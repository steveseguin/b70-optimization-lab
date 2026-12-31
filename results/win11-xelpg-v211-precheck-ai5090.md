# Windows 11 Intel Xe-LPG Pre-v2.11 Qualification & Packaging / CI Audit (`AI-5090`)

**Wave:** Wave DI (`ai5090-win11-xe-lpg-v211-precheck`)  
**Host:** Windows 11 x64 + Intel Core Ultra 7 265K (`Xe-LPG 8086:7D67`) + WSL2 Ubuntu  
**Base Commit Built:** `f7aa023c908fcc334eab0bb911892df2a6867e88` (incorporating `#580` DPAS `737aae0f`, `#792` `03853f83`, Wave 2A/`#797` `81b773b2`, and Wave DE `7fef75fe`)  
**Rebuilt Binary:** `arcane.exe` (`23,349,760` bytes, SHA-256 `9104066f464f397f1164ff391285cc584a868bc2a475cd8144c33432631c684a`, Intel `icx 2026.2.1`, `0` compile errors)  
**Machine-Readable Receipt:** [`win11-xelpg-v211-precheck-ai5090.json`](win11-xelpg-v211-precheck-ai5090.json)

---

## 1. Live Win11 Xe-LPG (`8086:7D67`) Inference & Parity Results

| Model / Path | Mode | Throughput / Latency | Parity / Check | Outcome |
|---|---|---:|---|---|
| `Qwen3-0.6B-Q4_K_M` (direct pipe) | `lossless` | `36.29 tok/s` (`pf=5.7 ms`) | `repeat_exact=True` (`48/48` tokens identical) | **PASS** |
| `Qwen3-0.6B-Q4_K_M` (direct pipe) | `balanced` | `52.48 tok/s` (`pf=8.2 ms`) | `repeat_exact=True` (`48/48` tokens identical) | **PASS** |
| `LFM2-VL-1.6B-Q8_0` + `mmproj-F16` | `lossless` | `red` enc `838.0 ms`, `ocr448` `33.18 tok/s` | `red="red"`, warm cache hit `True`, `SR`/`IS`/`max_slices=4` fail-closed (`shm_ring=0` honest) | **PASS** |
| `LFM2-VL-1.6B-Q8_0` + `mmproj-F16` | `balanced` | `red` enc `494.0 ms`, `ocr448` `33.05 tok/s` | `red="red"`, warm cache hit `True`, `1.70x` faster ViT encode vs lossless | **PASS** |
| `gemma-4-12B-it-Q8_0` + `mmproj-Q8_0` (`universal_server.py` HTTP) | `balanced` | `wall=20354.1 ms` | `HTTP 200`, coherent multimodal UI response | **PASS** |
| Win32 `VisionShmRing` -> MSVC `/W4 /WX` `VisionShmRingConsumer` | cross-lang | `5/5 PASS` (`2.16s`) | Zero tempfiles, `448p` & `1080p` wraparound + corrupt-header rejection | **PASS** |

- **System Hygiene:** `new_whea_display_events = 0`; `0` orphan `arcane.exe` / `b70_engine.exe` processes post-cleanup.
- **Win32 Tooling Note (non-blocking):** `arcane/benchmarks/bench_vision.py` (`EnginePipeClient._readline_bytes`) calls `selectors.DefaultSelector` on a subprocess stdout pipe fd, which raises `WinError 10038` on native Windows (Win32 `select()` only supports sockets).

---

## 2. Hosted CI Audit (`repository-hygiene.yml`)

| Run ID | Commit | `windows-engine-pipe` | `changed-files` | `hygiene` | Notes |
|---|---|---|---|---|---|
| `52838550832` | `efaa083aab` | **PASS** (`4/4`) | **PASS** (`5/5`) | **FAIL** (step 72) | Failed strictly on `Test Qwen4 Wave-22R wide slot context limit gates on CPU (#499)` (`test_vision_mode_collision_and_wide_ctx.py`) |
| `52840599362` | `f7aa023c90` | **PASS** (`4/4`) | **PASS** (`5/5`) | `cancelled` | Superseded by newer `main` push `f9a3c1f760` |
| `52841037500` | `f9a3c1f760` | **PASS** (`4/4`) | **PASS** (`5/5`) | `in_progress` | Passed first 15 steps including newly registered Wave DE/DF CLI tests |

### Root Cause of Hosted CI `#499` Failure (Reported, Disjoint Files Untouched)
- Commit `81b773b28f` added `int max_slice_nums = minicpmo_vision::MAX_SLICES;` inside `Qwen35Graph::Pic` (`arcane/src/models/qwen35_graph.hpp:3813`).
- `arcane/tests/test_vision_mode_collision_and_wide_ctx.py` extracts `struct Pic` from `qwen35_graph.hpp` into a standalone C++ `<stdin>` harness that does not declare `namespace minicpmo_vision`, causing `g++` failure: `<stdin>:609:30: error: 'minicpmo_vision' has not been declared`.
- Kept untouched per Wave DI disjointness guardrails (`qwen35_graph.hpp` is active for `steve-b70s`; `test_vision_mode_collision_and_wide_ctx.py` is touched by open PR `#758`). Either using literal `9` (matching `MAX_SLICES`) in `qwen35_graph.hpp` or adding a 1-line `namespace minicpmo_vision { inline constexpr int MAX_SLICES = 9; }` stub in `test_vision_mode_collision_and_wide_ctx.py` resolves it cleanly.

---

## 3. Wave 8 (`arcane-v2.11-universal`) Packaging & Test Audit

- **Linux Tarball Packaging:** `bash -n` clean on both `arcane/scripts/make-release.sh` and `scripts/make-b70-runtime-release.sh`; `test_make_release_packs_613.py` + `test_make_release_voice_residency_cpu.py` **12/12 PASS** on WSL (confirms every sibling `arcane/serve/*.py` imported by `universal_server.py` / `realtime_bridge.py` is bundled and `nemochonk` + `minicpm5` manifests are complete).
- **Windows Packaging (`arcane/scripts/build_windows.ps1`, `arcane/windows/installer/build.ps1`, `arcane/windows/installer/Arcane.nsi`):** Cleanly stages and packages `arcane.exe`, `arcane_tokenizer.exe`, `arcane-build-provenance.json`, `b70_engine.exe` hardlink, Intel SYCL/Level Zero runtime DLLs, and licenses; zero missing files identified for Wave 8.
- **CLI Verification:** WSL CI L75 CLI suite (`test_b70.py` including `TestDaemonControlPlane`) **82/82 OK** (`1` skip); zero edits made to site HTML, `data/arcane-live-benchmarks.json`, or release tags.
