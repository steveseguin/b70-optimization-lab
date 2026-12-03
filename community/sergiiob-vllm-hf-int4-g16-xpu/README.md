# Community Hardware Report: `6x Intel Arc Pro B70` (`@steveseguin`)

> Bare-metal (no Docker) verification of [`SergiioB/vllm-hf-int4-g16-xpu`](https://github.com/SergiioB/vllm-hf-int4-g16-xpu) (`v0.4.1`, commit `6dbc77419658`) across all 3 published Hugging Face checkpoints, with **source-built `bmg_g31` Level Zero kernels**, **source-compiled `_l0_native`**, **2×/4×/6× bare-metal `oneCCL/xccl` scaling**, and **coherent `TP=1`, `TP=2`, and `TP=4` (`4× B70`) live vLLM serving**.
>
> - Upstream PR-ready copy (matches `community-reports/TEMPLATE.md`): [`2026-12-03-6xb70-steveseguin.md`](2026-12-03-6xb70-steveseguin.md)
> - Reference-lab status & provenance: [`STATUS.md`](STATUS.md)
> - Generalized `TP>=2 / TP=4 / PP` worker-affinity patch: [`validation/patch_vllm_worker_affinity_general.py`](validation/patch_vllm_worker_affinity_general.py)

## 1. Environment & Hardware Shape

| Field | Value |
|---|---|
| Date | `2026-12-03` |
| Contributor | `@steveseguin` |
| GPU model & count | `6× Intel Arc Pro B70 32 GB` (`8086:e223`, `bmg_g31`, `31.89 GiB` usable VRAM per card) |
| Power cap (if set) | `4× cards at 230 W`, `2× cards at 275 W` (`TP=1` ran on a `230 W` card; `TP=4` used cards 0–3) |
| Host OS & Linux kernel | `Ubuntu 24.04.4 LTS`, Linux `7.0.0-38-generic`, AMD EPYC 9015 (8-core / 16-thread), `15.5 GiB` RAM + `36 GiB` NVMe swap |
| PCIe link (per card) | Idle endpoints show ASPM `2.5 GT/s ×1`; all 6 upstream bridge links report `PCIe Gen4 ×16` (`16.0 GT/s ×16`) |
| Container image | **Bare metal (no Docker)** — isolated Python 3.12 venv with official `torch==2.14.0+xpu`, `triton-xpu==3.8.0`, `vllm==0.31.0+xpu`, `vllm-xpu-kernels==0.1.15.4`, `transformers==5.17.0`, `oneccl==2022.1.1` |
| Driver / runtime | `intel-ocloc`, `intel-opencl-icd`, `libze-intel-gpu1` `26.22.38646.7-1~24.04~ppa1` |
| Plugin commit / tag | `v0.4.1` / `6dbc774` (`6dbc774196582d4dae76540675351be4d8d65940`) |
| Native kernel build | **Rebuilt all 52/52 `bmg_g31` kernels from source (`hf_int4_kernels.cl`)** via host `ocloc 26.22.38646.7` + **compiled `_l0_native.cpp` from source** (`PROBE_STREAM: immediate_command_list`) |

## 2. Native Kernel Build, GPU Pytest & Bare-Metal `oneCCL/xccl` Scaling

- **`build_kernels.sh` result:** `PASS` — rebuilt all `52/52` `bmg_g31` native Level Zero binaries (`256`-GRF `56fd3f90...` + `decode128` `75ab1ae0...`), **0 register spills**.
- **Source build of `_l0_native.cpp`:** `PASS` (bare-metal workaround required: see Section 4.5 for hardcoded `/opt/venv` paths in `native_l0.py`).
- **`pytest tests/ -q` summary:**
  ```text
  962 passed, 1 skipped, 0 functional failures (run per-module / sliced on 15.5 GiB host RAM)
  ```
- **Omitted tests (host RAM limit only, not a kernel failure):**
  ```text
  8/970 tests in tests/test_hf_int4_g16_wave9d.py::test_grouped_gemm_is_bit_identical_to_pair[*-128-1408-2816]
  spiked ~11 GiB host RSS and triggered host earlyoom (rc=143) on 15.5 GiB physical RAM.
  All smaller shapes in wave9d.py and every other test module passed with zero failures.
  ```
- **Bare-metal `oneCCL/xccl` scaling microbenchmark (`10 KB` BF16 allreduce, `CCL_ZE_IPC_EXCHANGE=pidfd`, `+2 GiB` VRAM allocated per rank with per-worker `ZE_AFFINITY_MASK=<card>` isolation):**

| World size (B70s) | `oneCCL` init | AllReduce latency (`10 KB` BF16) | Host `GPUActive` (MiB) | `allreduce_ok` |
|---:|---:|---:|---:|---|
| `2×` | `0.78 s` | `13.2 µs/call` | `1,089 MiB` | `True` |
| `4×` | `0.12 s` | `23.5 µs/call` | `2,240 MiB` | `True` |
| `6×` | `0.41 s` | `54.7 µs/call` | `3,452 MiB` | `True` |

*(Without per-worker `ZE_AFFINITY_MASK` isolation, Linux 7.0 `xe` / Level Zero mirrored VRAM allocations ~1:1 into unreclaimable host `GPUActive` RAM — `8 GiB` VRAM caused `8,262 MiB` `GPUActive`. Per-worker isolation cut host `GPUActive` **115×** per card, down to `~72 MiB` overhead for a `2 GiB` allocation.)*

---

## 3. Live vLLM Serving

All benchmarks used `vllm bench serve --backend vllm --dataset-name random --random-output-len 128 --random-range-ratio 0 --seed 42 --temperature 0 --ignore-eos --request-rate inf --no-enable-prefix-caching`. Decode rate is `1000 / median TPOT (ms)` per request. Every configuration was additionally checked with 3 greedy coherence prompts (`/v1/completions` for base/hybrid models; `/v1/chat/completions` with `chat_template.jinja` for `gemma-4-26B-A4B-it`).

> **Note on 6× B70 `TP` divisibility:** None of the 3 checkpoints have head counts divisible by 6 (`Qwen3.8`: `nkv=4, lkh=16`; `Nanbeige4.3`: `nh=56, nkv=8`; `Gemma-4`: MoE `TP=1` only in `v0.4.1`). Therefore multi-GPU scaling tested `TP=1 / TP=2 / TP=4` plus `6× B70` hybrid `TP=2 × PP=3`.

### 3A. `SergiioB/Qwen3.8-27B-HF-INT4-G16-GPTQ` (`rev 6f9d85979264f248c360957e17994a20ca4ce5dd`, Dense Hybrid GDN)

| Field | Value |
|---|---|
| Model & HF revision | `SergiioB/Qwen3.8-27B-HF-INT4-G16-GPTQ` (`6f9d85979264f248c360957e17994a20ca4ce5dd`) |
| Backend & mode | `TP=1`: `HF_INT4_G16_BACKEND=native HF_INT4_G16_MODE=auto`; `TP=2 / TP=4`: `HF_INT4_G16_BACKEND=auto HF_INT4_G16_MODE=auto` |
| Tensor parallel sizes tested | `1`, `2`, `4`, plus `TP=2 × PP=3` (`6× B70`) |
| KV cache dtype / `--max-model-len` | `fp8` / `16384`, `--max-num-seqs 4`, `--gpu-memory-utilization 0.90`, `--no-enable-prefix-caching` |

```bash
# TP=1 (native, XPU graphs enabled)
ZE_AFFINITY_MASK=0 HF_INT4_G16_BACKEND=native HF_INT4_G16_MODE=auto \
vllm serve /path/to/Qwen3.8-27B-HF-INT4-G16-GPTQ \
  --host 127.0.0.1 --port 18765 --tensor-parallel-size 1 \
  --max-model-len 16384 --max-num-seqs 4 --gpu-memory-utilization 0.90 \
  --kv-cache-dtype fp8 --no-enable-prefix-caching --trust-remote-code

# TP=2 / TP=4 (coherent bare-metal config with generalized per-worker ZE_AFFINITY_MASK patch)
B70_WORKER_AFFINITY=1 ZE_AFFINITY_MASK=0,1,2,3 CCL_ZE_IPC_EXCHANGE=pidfd \
HF_INT4_G16_BACKEND=auto HF_INT4_G16_MODE=auto \
vllm serve /path/to/Qwen3.8-27B-HF-INT4-G16-GPTQ \
  --host 127.0.0.1 --port 18765 --tensor-parallel-size 4 \
  --max-model-len 16384 --max-num-seqs 4 --gpu-memory-utilization 0.90 \
  --kv-cache-dtype fp8 --no-enable-prefix-caching --trust-remote-code \
  --max-num-batched-tokens 256 --enforce-eager   # (or -cc.cudagraph_mode=none on TP=2)
```

| Config | Input×Out | Conc | Completed | Median TTFT (s) | Per-req Decode (tok/s) | Aggregate Out (tok/s) | Greedy Sanity | Notes |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **`TP=1` (native, graphs)** | `128×128` | 1 | `8/8` | `0.136` | **`32.11`** | `31.30` | `3/3 PASS` | `0` Triton fallbacks, `boot=103s` |
| **`TP=1` (native, graphs)** | `8192×128` | 1 | `8/8` | `3.330` | **`30.66`** | `17.13` | `3/3 PASS` | `0` Triton fallbacks |
| **`TP=1` (native, graphs)** | `128×128` | 4 | `16/16` | `0.398` | `25.77` | **`96.10`** | `3/3 PASS` | `0` Triton fallbacks |
| **`TP=1` (native, graphs)** | `8192×128` | 4 | `16/16` | `5.283` | `9.55` | `27.49` | `3/3 PASS` | `0` Triton fallbacks |
| `TP=2` (default graphs, `mbt=1024`) | `128×128` | 1 | `8/8` | `12.803` | `56.52` | `8.50` | **FAIL (empty EOS `""`)** | `[onecclAllReduce] ext_oneapi_get_graph()` error corrupts decode; `8K` hit 60s `shm_broadcast` timeout |
| `TP=2` (`--enforce-eager`, `mbt=256`) | `128×128` | 1 | `8/8` | `12.813` | `27.05` | `7.31` | **`3/3 PASS`** | `0` graph errs; `2048×128` also completed (~207s, no `shm_broadcast` crash) |
| `TP=2` (`--enforce-eager`, `mbt=256`) | `128×128` | 4 | `16/16` | `36.354` | `5.13` | `8.32` | **`3/3 PASS`** | `0` graph errs |
| **`TP=2` (`-cc.cudagraph_mode=none`, `mbt=256`)** | `128×128` | 1 | `8/8` | `12.800` | **`31.54`** | `7.60` | **`3/3 PASS`** | `+16.6%` over eager; `0` graph errs |
| **`TP=2` (`-cc.cudagraph_mode=none`, `mbt=256`)** | `128×128` | 4 | `16/16` | `36.325` | `5.26` | `8.41` | **`3/3 PASS`** | `0` graph errs |
| **`TP=4` (`4× B70`, `--enforce-eager`, `mbt=256`)** | `128×128` | 1 | `8/8` | **`5.557`** | `9.53` | `6.78` | **`3/3 PASS`** | **`2.31×` faster TTFT than `TP=2`**; decode hits Triton fallback on 48 GDN layers (`N=24 < 32`) |
| **`TP=4` (`4× B70`, `--enforce-eager`, `mbt=256`)** | `128×128` | 4 | `16/16` | **`15.735`** | `6.51` | **`14.46`** | **`3/3 PASS`** | **`1.74×` higher agg than `TP=2`**, `peak_ga=3.63 GiB`, `boot=95s` |
| `TP=4` (`-cc.cudagraph_mode=none`) | — | — | — | — | — | — | — | Compiled all 4 ranks (`1,954,377` KV tokens), then hit 15.5 GiB host RAM floor during `qwen_vl_triton_warmup` |
| `6× B70` (`TP=2 × PP=3`, eager) | — | — | — | — | — | — | — | All 6 ranks passed affinity + `oneCCL` init (`comm_dev_uuids size 6`), then hit 15.5 GiB host RAM floor during weight load (8 Python procs) |

- **Triton fallback warnings (`TP=1`):** `0`
- **Triton fallback warnings (`TP=2`):** `forced W4A16 with M=256 > 8 has no native kernel; Triton runs it` (`RowParallelLinear` prefill only; decode stays 100% native).
- **Triton fallback warnings (`TP=4`):** Same prefill fallback **PLUS** `N=24 is not a multiple of 16 that is at least 32` on Qwen3.8's 48 GDN `in_proj_a`/`in_proj_b` layers (forces Triton fallback on every decode token at `TP=4`).

---

### 3B. `SergiioB/Nanbeige4.3-33B-HF-INT4-G16-GPTQ` (`rev 51a0a8570b82715f057f47e700ceb03e1fbb781a`, Dense `LlamaForCausalLM`)

Every projection in `Nanbeige4.3-33B` retains `N >= 256` even at `TP=4`, keeping **`TP=4` decode 100% on the native Level Zero kernels** (zero decode Triton fallbacks!).

| Config | Input×Out | Conc | Completed | Median TTFT (s) | Per-req Decode (tok/s) | Aggregate Out (tok/s) | Greedy Sanity | Notes |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **`TP=1` (native, graphs)** | `128×128` | 1 | `8/8` | `0.102` | **`28.63`** | `28.22` | `3/3 PASS` | `0` Triton fallbacks, `boot=65s` |
| **`TP=1` (native, graphs)** | `8192×128` | 1 | `8/8` | `4.075` | **`26.91`** | `14.56` | `3/3 PASS` | `0` Triton fallbacks |
| **`TP=1` (native, graphs)** | `128×128` | 4 | `16/16` | `0.357` | `23.57` | **`89.17`** | `3/3 PASS` | `0` Triton fallbacks |
| **`TP=1` (native, graphs)** | `8192×128` | 4 | `16/16` | `6.559` | `7.95` | `22.64` | `3/3 PASS` | `0` Triton fallbacks |
| **`TP=2` (`-cc.cudagraph_mode=none`, `mbt=256`)** | `128×128` | 1 | `8/8` | `18.000` | **`40.04`** | `6.04` | **`3/3 PASS`** | **`+39.9%` faster decode than `TP=1`**, `boot=135s`, `0` graph errs |
| **`TP=2` (`-cc.cudagraph_mode=none`, `mbt=256`)** | `128×128` | 4 | `16/16` | `40.276` | `2.93` | `6.32` | **`3/3 PASS`** | `0` graph errs |
| **`TP=4` (`4× B70`, `--enforce-eager`, `mbt=256`)** | `128×128` | 1 | `8/8` | **`9.093`** | **`40.96`** | **`10.50`** | **`3/3 PASS`** | **`1.98×` faster TTFT than `TP=2`**, **`+43.1%` decode over `TP=1` even in eager mode**, `boot=77s`, `peak_ga=2.69 GiB` |
| **`TP=4` (`4× B70`, `--enforce-eager`, `mbt=256`)** | `128×128` | 4 | `16/16` | **`20.346`** | `5.69` | **`12.14`** | **`3/3 PASS`** | **`1.92×` higher agg than `TP=2`** |
| `TP=4` (`-cc.cudagraph_mode=none`, `mbt=256`) | `~192×32` | 1 | `2 warmups` | `13.642` | `~40.16` | — | **`3/3 PASS`** | Booted (`93–97s`, `836,672` KV tokens), matched eager decode (~40–41 tok/s), then hit 15.5 GiB host RAM floor |
| `6× B70` (`TP=2 × PP=3`, eager) | — | — | — | — | — | — | — | All 6 ranks passed affinity + `oneCCL` init + `[17,18,17]` PP partition, then hit 15.5 GiB host RAM floor (`MemAvailable=1.35 GiB`) at safetensors load |

- **Triton fallback warnings (`TP=1`):** `0`
- **Triton fallback warnings (`TP=2` and `TP=4`):** `forced W4A16 with M=256 > 8 has no native kernel; Triton runs it` (`RowParallelLinear` prefill only — **zero decode fallbacks even at `TP=4`**).

---

### 3C. `SergiioB/gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ` (`rev f216daa33b3b58263e8f168c53cbbcaf9755dc31`, 128-Expert MoE, `TP=1` only in `v0.4.1`)

| Field | Value |
|---|---|
| Model & HF revision | `SergiioB/gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ` (`f216daa33b3b58263e8f168c53cbbcaf9755dc31`) |
| Backend & mode | `HF_INT4_G16_BACKEND=native HF_INT4_G16_MODE=auto` |
| KV cache dtype / `--max-model-len` | `auto` (per README — never `fp8` on Gemma-4) / `32768`, `--enable-auto-tool-choice --tool-call-parser gemma4` |

```bash
ZE_AFFINITY_MASK=0 HF_INT4_G16_BACKEND=native HF_INT4_G16_MODE=auto \
vllm serve /path/to/gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ \
  --host 127.0.0.1 --port 18765 --tensor-parallel-size 1 \
  --max-model-len 32768 --max-num-seqs 4 --gpu-memory-utilization 0.90 \
  --kv-cache-dtype auto --no-enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser gemma4
```

| Config | Input×Out | Conc | Completed | Median TTFT (s) | Per-req Decode (tok/s) | Aggregate Out (tok/s) | Chat Sanity (`/v1/chat/completions`) | Notes |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **`TP=1` (native, XPU graphs)** | `128×128` | 1 | `8/8` | `0.076` | **`90.32`** | `86.34` | **`3/3 PASS`** | **`2.80×` faster than eager**; `0` Triton fallbacks, `boot=83s` (`59s` warm) |
| **`TP=1` (native, XPU graphs)** | `8192×128` | 1 | `8/8` | `14.558` | **`56.57`** | `7.61` | **`3/3 PASS`** | `0` Triton fallbacks |
| **`TP=1` (native, XPU graphs)** | `24576×128` | 1 | `2/2` | `112.157` | **`41.35`** | `1.11` | **`3/3 PASS`** | `0` Triton fallbacks |
| **`TP=1` (native, XPU graphs)** | `128×128` | 4 | `16/16` | `0.260` | **`57.66`** | **`209.33`** | **`3/3 PASS`** | `0` Triton fallbacks |
| `TP=1` (`--enforce-eager`) | `128×128` | 1 | `8/8` | `0.077` | `32.21` | `31.83` | *(see above)* | `boot=63s`, `0` Triton fallbacks |
| `TP=1` (`--enforce-eager`) | `8192×128` | 1 | `8/8` | `14.608` | `32.21` | `6.90` | *(see above)* | `0` Triton fallbacks |
| `TP=1` (`--enforce-eager`) | `128×128` | 4 | `16/16` | `0.264` | `31.80` | `120.42` | *(see above)* | `0` Triton fallbacks |

- **MoE `TP>1` check:** Confirmed in `hf_int4_g16_xpu/vllm_moe.py:56-61` that `v0.4.1` explicitly fails closed with `ValueError("hf_int4_g16: MoE layer ...: only single-GPU MoE is supported (tp=..., ...)")`.
- **Triton fallback warnings:** `0` (`205 linear and 30 expert modules processed`).
- **Served PPL parity (`tools/served_ppl_check.py`):** `not tested`.

---

## 4. What Worked, What Broke, & Actionable Upstream Findings

- **Overall verdict:** **`PASS` on `TP=1` across all 3 models (100% native, 0 Triton fallbacks, beats reference numbers on Qwen3.8 and Gemma-4); `PASS (coherent)` on `TP=2` and `TP=4` (`4× B70`) for both dense models with the workarounds below; `6× B70` (`TP=2 × PP=3`) initialized all 6 cards + `oneCCL` cleanly before hitting our host's 15.5 GiB physical RAM limit.**

### Key Actionable Bugs & Workarounds Found

1. **CRITICAL — `v0.31.0` XPU graph capture + `oneCCL` silently corrupts `TP>=2` decode output:**
   - Under default graph capture on `TP=2`, `Qwen3.8-27B` reported an impressive `56.52 tok/s` (`128×128 C=1`, matching `@mgaruccio`'s `53.02 tok/s`), **but** `server.log` logged `[onecclAllReduce] ext_oneapi_get_graph() can only be called on recording queues` and **every greedy sanity prompt silently returned immediate EOS (`""`)**!
   - **Fix / Workaround:** Pass `-cc.cudagraph_mode=none` (keeps `torch.compile`, restores 100% coherent outputs and `+16.6%` speed over eager on `Qwen3.8 TP=2`) or `--enforce-eager` (`Nanbeige4.3 TP=4` already reaches `40.96 tok/s` coherent in eager mode!).
2. **CRITICAL — `TP>=2` `RowParallelLinear` Triton prefill fallback causes `shm_broadcast` 60s timeout:**
   - On `TP>=2`, `RowParallelLinear` forces W4A16, which lacks a native `M > 8` kernel (`forced W4A16 with M=256 > 8 has no native kernel; Triton runs it`). That Triton prefill runs at `~7–10 tok/s` on `TP=2` (`~14–23 tok/s` on `TP=4`), so vLLM's default `--max-num-batched-tokens 2048` (and even `1024`) exceeds vLLM's 60-second `shm_broadcast` timeout on long prompts (explaining `@mgaruccio`'s 8K stall).
   - **Fix / Workaround:** `--max-num-batched-tokens 256` eliminates the 60s `shm_broadcast` crash (`2048×128` completed cleanly on `TP=2`). Adding a native `M > 8` W4A16 (or W4A8) `RowParallelLinear` prefill kernel is the single biggest remaining unlock for multi-GPU `TP>=2` throughput!
3. **CRITICAL — Per-worker `ZE_AFFINITY_MASK` isolation needed for `TP>=2` & `TP>=4` on Linux 7.0 `xe`:**
   - Without spawn-time per-worker `ZE_AFFINITY_MASK=<card>`, any process seeing `>1` B70 mirrors VRAM ~1:1 into unreclaimable host `GPUActive` RAM (causing OOM/lockup on low-RAM hosts).
   - The cookbook's `patches/patch_vllm_worker_affinity.py` currently hardcodes `== 2` (blocking `TP=4/6/8` and `TP×PP`), hardcodes `/opt/venv/...`, and has stale anchors for `vllm 0.31.0`'s refactored `xpu_worker.py` (`assigned_physical_gpu_ids`) and `mamba_utils.py`. Generalizing the patch to arbitrary `world_size` (see [`validation/patch_vllm_worker_affinity_general.py`](validation/patch_vllm_worker_affinity_general.py)) cut host `GPUActive` `115×` per card and unlocked coherent `4× B70 TP=4` on a 15.5 GiB RAM host!
4. **`Qwen3.8-27B TP=4` decode fallback (`N=24 < 32`):**
   - At `TP=4`, Qwen3.8's 48 GDN `in_proj_a`/`in_proj_b` projections shard to `N=24, K=5120`, failing `native_l0.py`'s `N % 16 == 0 and N >= 32` guard and dropping every decode step onto Triton (`9.53 tok/s`). By contrast, `Nanbeige4.3-33B` keeps every sharded `N >= 256` at `TP=4`, stays 100% on native decode, and hits `40.96 tok/s` (`+43.1%` over `TP=1`). Supporting `N % 8 == 0` (or padding `N=24 -> 32` on load) would restore full native decode speed for `Qwen3.8` at `TP=4`.
5. **Bare-metal `_l0_native.cpp` include/lib paths & `tensor_manifest` friction:**
   - `hf_int4_g16_xpu/native_l0.py:128-130` hardcodes Docker's `-I/opt/venv/include` and `-L/opt/venv/lib` instead of `sys.prefix` / oneAPI (`ONEAPI_ROOT`). Passing `CPATH` + `LIBRARY_PATH` pointing to host oneAPI (`compiler/latest/{include,include/sycl,lib}`) compiled `_l0_native.cpp` cleanly on bare metal with zero edits to plugin source.
   - `tensor_manifest` rejects Hugging Face Hub cache symlinks (resolved by hardlink-materializing snapshots) and flags HF Hub's added `README.md`.
6. **Intermittent `FileStore` `0//xpu//0` timeout on `TP=4` startup & cold Gemma-4 `vllm serve` hang:**
   - Occasionally on `TP=4` startup, ranks 2–3 timed out after 300s waiting for `0//xpu//0` in `FileStore`; simply retrying succeeded in 1s.
   - `Gemma-4-26B-A4B-it` timed out once on its very first cold `vllm serve` start before warming up, then consistently booted in `59–83s` afterward (`gemma4_tp1_graph` hit `90.32 tok/s` C=1 and `209.33 tok/s` C=4).
