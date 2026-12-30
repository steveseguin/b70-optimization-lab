# Phase 4 External Baseline — Pinned `llama.cpp b13808` (SYCL + Vulkan) on `steve-b70s`

- **External Clone (outside repo):** `/home/steve/src/llama.cpp-ikc-3e9bf4a132b4` (tag `b13808`, commit `3e9bf4a132b462e7400ad94fc9e012d27633d1df`; existing `llama.cpp-muse-*` untouched; zero code copied into Arcane).
- **Host / GPU / Toolchain:** `steve-b70s`, Intel Arc Pro B70 (`0000:43:00.0`, `32656 MiB`), `icpx 2026.3.0`, Level Zero `1.18.40734+11`, Mesa `25.2.8` ANV (`KHR_coopmat`).
- **Build Footprint:** `build-vulkan` (`399M`), `build-sycl` (`412M`), `/` free `51G`.
- **Read-Only GGUF SHA-256s:**
  - `Qwen3-4B-Q4_K_M.gguf`: `f6f851777709861056efcdad3af01da38b31223a3ba26e61a4f8bf3a2195813a`
  - `Qwen3.5-9B-Q8_0.gguf`: `809626574d0cb43d4becfa56169980da2bb448f2299270f7be443cb89d0a6ae4` (`250/250` native `Q8_0` matrices, `K=4096/12288`)
- **models:** `opus=none kimi=none astra=none carbon=none` *(pure external baseline measurement turn; 4-model rotation intact across IKC1C/1D/2A)*
- **playbook:** `no-change(external pinned llama.cpp b13808 baseline capture for Phase 3 Vulkan rival P and Phase 4 SYCL adapter; zero Arcane kernel edits)`
- **Receipt JSON:** [`results/ikc-phase4-llamacpp-baseline-steve-b70s.json`](ikc-phase4-llamacpp-baseline-steve-b70s.json)

## `llama-bench` Baselines (`-ngl 99 -fa 0 -ctk f16 -ctv f16 -r 3`, `B70_PROF=0`)

| Backend | Model | `pp512` (tok/s) | `tg128` (tok/s) | Raw `tg128` samples |
| --- | --- | ---: | ---: | --- |
| Vulkan (`Mesa 25.2.8`) | `Qwen3-4B-Q4_K_M` | `803.72 ± 0.32` | `69.99 ± 0.11` | `70.07, 70.05, 69.86` |
| SYCL (`icpx 2026.3.0`) | `Qwen3-4B-Q4_K_M` | `5,050.19 ± 119.07` | `105.09 ± 77.62` | `15.47 (JIT cold), 150.00, 149.80` |
| SYCL (`icpx 2026.3.0`) | `Qwen3.5-9B-Q8_0` | `3,419.28 ± 15.97` | `63.05 ± 0.04` | `63.09, 63.04, 63.02` |

## `test-backend-ops` Baselines (`RMS_NORM` & `MUL_MAT type_a=q8_0`)

- **`RMS_NORM`:**
  - Vulkan: `121/121 PASS` (`f32 ne=[4096,1]`: `3.87 µs`; `ne=[4096,512]`: `14.37 µs` / `1087.78 GB/s`).
  - SYCL: `61/61 PASS` (`f32 ne=[4096,1]`: `3.69 µs`; `ne=[4096,512]`: `15.47 µs` / `1010.51 GB/s`).
- **`MUL_MAT type_a=q8_0` (`m=4096, k=14336`):**
  - Vulkan: `n=1: 386.06 µs (0.30 TFLOPS)`, `n=4: 396.92 µs (1.18 TFLOPS)`, `n=8: 513.32 µs (1.83 TFLOPS)`, `n=512: 5363.73 µs (11.21 TFLOPS)`.
  - SYCL: `n=1: 106.15 µs (1.11 TFLOPS)`, `n=4: 112.59 µs (4.17 TFLOPS)`, `n=8: 116.78 µs (8.05 TFLOPS)`, `n=512: 984.55 µs (61.07 TFLOPS)`.
- **GPU Faults:** `TOTAL_NEW_GPU_FAULTS=0`.
