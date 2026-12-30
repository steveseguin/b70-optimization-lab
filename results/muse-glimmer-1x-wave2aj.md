# Muse Glimmer 1.5 30B (`1× Arc Pro B70`) — Wave-2AJ Receipt

- models: opus=claude-opus-5-6(track-b-iquant) kimi=k3.2-flash(track-a-q8s8,receipts) astra=gpt-6.3-astra(high-audit) carbon=pro(scout,audit)
- playbook: updated(playbook/PATTERNS.md)

- **Date (UTC):** 2026-12-27
- **Host / GPU:** `steve-b70s`, `1× Intel Arc Pro B70` (BMG-G31, card 0 at `0000:43:00.0`, `32 GiB` GDDR6)
- **Scope:** strictly **4 code/test files in `muse_tu.o`** — modified `arcane/src/models/muse_glimmer_graph.hpp` (`git diff --stat`: `1 file changed, 9 insertions(+), 2 deletions(-)`) plus 3 new files `arcane/src/models/muse_glimmer_iquant_fast.hpp`, `arcane/tests/test_muse_2aj_q8s8_q4k_cpu.cpp`, `arcane/tests/test_muse_2aj_iquant_gpu.cpp`. Plus **4 doc files** (`results/muse-glimmer-1x-wave2aj.{json,md}`, `CURRENT.md`, `playbook/PATTERNS.md`) = **8 wave files total**. Base HEAD `60cff02f48138ed9ee3bb24ca37ce48f99b026a3` on `main`; all code/test and doc changes left uncommitted in the working tree (no `git commit`, no `git push`, no `build.sh` run during closeout). `git status -s` shows exactly those 4 `muse_tu.o` code/test paths.
- **Binary sha256 (dual-installed `arcane/build/b70_engine` + `/home/steve/.local/bin/b70_engine`, `sha256sum` re-verified identical on disk during closeout):** `cc88542f35d4c093857122e9f008146129643973ec3e07e632798d3fc3d5ddd4` (pre-flip `016801cbc3c1bf9f036452ff7d6ea150a06d1b59a4e7b5e78c5e84cdcd35073b`; baseline [Wave-2AI](muse-glimmer-1x-wave2ai.md) `366522aaad2852e216d1c4d3507c19ba15672b6f6e3a7ca1f76f627f1068ffd8`). Both builds succeeded (`Built unified Arcane (/tmp/b70-engine-build/b70_engine) successfully`, logs `/tmp/w2aj_build1.log` and `/tmp/w2aj_build2.log`).
- **`.ze_info` (`arcane_zeinfo.py --baseline`):** both pre-flip vs Wave-2AI (`/tmp/w2aj_zeinfo1.json`) and post-flip vs pre-flip (`/tmp/w2aj_zeinfo2.json`) report `images=64`, `kernels=6040` (`+0`), `spills=19` (`+0`), `private=17` (`+0`), `thread_buffer=42` (`+0`), **`new_or_changed=[]`**. Track A enables existing `q8_0` s8 DPAS kernels on Q4_K and Track B's standalone header is **not yet compiled into `muse_tu.o`** (not `#include`d by `muse_glimmer_graph.hpp` yet), so the main binary adds `0` kernels.
- **Structured results:** [muse-glimmer-1x-wave2aj.json](muse-glimmer-1x-wave2aj.json). Playbook merge: [PATTERNS.md](../playbook/PATTERNS.md). Raw host-local evidence (not Git-tracked): `/tmp/w2aj_q8s8_abba.{json,log}`, `/tmp/w2aj_q8s8_abba_logs/`, `/tmp/w2aj_postflip_smoke.json`, `/tmp/w2aj_probe_q4_131k.err`, `/tmp/w2aj_zeinfo{1,2}.json`, and Track B logs at `/home/steve/.gemini/antigravity/brain/6d3a5d8c-e332-499b-a77c-03f4813560c0/.system_generated/steps/{12730,12791}/output.txt` (referenced below as `steps/12730/output.txt` and `steps/12791/output.txt`).

## 1. Decision Summary (Headline Outcomes)

| Lever | Gate result | Disposition |
|---|---|---|
| Track A `B70_MUSE_Q8_KV_S8_Q4K=1` default — Q8 K/V `s8` DPAS on uniform `Q4_K` (`--kv q8_0` Balanced only) | Live `UD-Q4_K_XL` `q8_0` ABBA `0→1→1→0`: `131K` prefill `694.013 → 1213.275 tok/s` (**`+74.82%`**), decode `19.507 → 27.361 tok/s` (**`+40.26%`**); `DF2` `8K` mean decode `143.369 → 153.424 tok/s` (**`+7.01%`**), `tok/step` `5.1878 → 5.4084` (**`+4.25%`**). `12/12` `banner_ok=True`, `12/12` `niah=True`, `new_gpu_faults=0` | **Shipped default `true`** (`B70_MUSE_Q8_KV_S8_Q4K=0` rollback; `B70_MUSE_Q8_KV_S8_DPAS=0` master off). `0 B` extra VRAM, `0` new kernels, `--kv f16` and `--mode lossless` untouched. Compressed-KV path — not a full-16-bit KV headline |
| Track B standalone I-quant kernels (`IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ4_XS`) in `muse_glimmer_iquant_fast.hpp` | ELF `93` kernels `bad=0` (`grf=128`, `0` spill/priv/`ptmb`, SLM `≤32,768 B`); post-audit-fix `perm` `241/241`, `exact` `3322/3322` (`0` value diffs, `±Inf` scale `inf=64 bad=0` on all 4 types), `dpas` `1450/1450` (`relL2 ≤ 0.000345`); cold-DRAM `M≥16` DPAS **`23.2–52.9x`** vs legacy `Gemm` | **Verified standalone; NOT yet wired into `muse_glimmer_graph.hpp`** — graph wiring + `FastLoader::upload_iq_permuted()` + `set_kq_head` fix queued for Wave-2AK Track A |

## 2. Track A — `B70_MUSE_Q8_KV_S8_Q4K` Default Flip (`false → true`)

### Mechanism and scope

Wave-2P introduced `Q8 K/V s8 DPAS` (`B70_MUSE_Q8_KV_S8_DPAS`, default `1`), which multiplies the `q8_0` K/V `int8` values directly with `int8` DPAS instead of the Wave-2K FP16 `QK`/`PV` products. Wave-2Q isolated that path from pure `Q4_K` targets with a blanket `!target_all_q4k_` guard (`q8_kv_s8_on() { return q8_kv_s8_dpas_ && !target_all_q4k_; }`), on the assumption that a uniform `Q4_K` model should stay on Wave-2K FP16 products.

Wave-2AJ audited that assumption: the `s8` attention arithmetic depends on the **`q8_0` KV layout and head geometry**, not on how target weights are quantized (`Q4_K` vs `Q5_K`). The guard was lifted via a pure, unit-tested predicate in `muse_glimmer_graph.hpp`:

```cpp
inline bool q8_kv_s8_eligible(bool dpas_env, bool target_all_q4k, bool allow_q4k) noexcept {
    return dpas_env && (!target_all_q4k || allow_q4k);
}
// member:
const bool q8_kv_s8_q4k_ = env_flag("B70_MUSE_Q8_KV_S8_Q4K", true);
bool q8_kv_s8_on() const noexcept { return muse::q8_kv_s8_eligible(q8_kv_s8_dpas_, target_all_q4k_, q8_kv_s8_q4k_); }
```

- **Rollback switches:** `B70_MUSE_Q8_KV_S8_Q4K=0` restores Wave-2K FP16 products on pure `Q4_K` targets; `B70_MUSE_Q8_KV_S8_DPAS=0` still disables `s8` DPAS everywhere.
- **Strictly scoped to `q8_0` KV:** callers only invoke `q8_kv_s8_on()` on `q8_0` K/V paths. `--kv f16` and `--mode lossless` are completely untouched (`0` lines changed on those paths). Extra VRAM: **`0 B`**. New kernels in `b70_engine`: **`0`**.
- **Quality / KV label (no cheating):** `q8_0` KV is a **compressed-KV** path in Balanced mode, **not** `0-ULP` against FP16 KV. In the long-context NIAH runs all `12/12` outputs were byte-identical across `flag=0` and `flag=1` (`sha256=cf3d8ef417d6`, reply `BLUE-FALCON-7429`). In the DF2 `8K` comparison, `prose` SHA matched (`8696824e2324`) while `code` (`6c48b26035f1 → 197d5f2f3995`) and `math` (`e472d55a72e9 → 3ec0bfa69c4a`) shifted because changing KV product arithmetic perturbs target logits at greedy ties/near-ties; every emitted token remained target-model verified (`no_accept_collapse=True`).
- **Binary identity of the two stages:** the live ABBA below was measured on the **pre-flip binary** `016801cbc3c1bf9f036452ff7d6ea150a06d1b59a4e7b5e78c5e84cdcd35073b` (identical `muse_tu.o` code except `B70_MUSE_Q8_KV_S8_Q4K` compile-time default, toggled at runtime via env `0/1`). Only the planned default `false → true` edit produced the **post-flip binary** `cc88542f35d4c093857122e9f008146129643973ec3e07e632798d3fc3d5ddd4`, which was then verified by the post-flip smoke suite on default settings.

### Pre-flip `B70_PROF=1` probe (`/tmp/w2aj_probe_q4_131k.err`, `Q4_K` `q8_0` Balanced, `s8` DPAS `off`)

At `130,500` prefill tokens (`255` steps, `511.76 tok/step`) and `7` decode steps:

| Phase | Wall (`ms/step`) | Attention (`ms/step`) | Attention share of wall | Next buckets |
|---|---:|---:|---:|---|
| Prefill (`ctx=131072`, `q8_0`) | `730.535` (`1.427 ms/tok`) | **`497.995`** (`0.973 ms/tok`) | **`68.17%`** | `gate_up 110.842` (`15.17%`), `down 69.433` (`9.50%`) |
| Decode (long context) | `52.284` | **`25.418`** | **`48.61%`** | `gate_up 12.666` (`24.22%`), `down 6.507` (`12.45%`) |

Attention with FP16 products (`Q8 K/V s8 DPAS off`, banner confirmed on load) consumed over two-thirds of prefill wall time and nearly half of decode wall time at long context — motivating the guard audit.

### Live `UD-Q4_K_XL` `q8_0` Balanced NIAH ABBA (`0 → 1 → 1 → 0`, fresh server per run)

Source: `/tmp/w2aj_q8s8_abba.json` (`all_pass=True`, `new_gpu_faults=0`, `fault_lines=[]`). `s8` banner matched the arm on all `12/12` long-context runs (`off` on `flag=0`, `on` on `flag=1`). All four runs at every context length produced the same SHA `cf3d8ef417d6` (`niah_hit=True`).

| Context (`prompt_tokens`) | Metric | Arm 0 (`f=0`) | Arm 1 (`f=1`) | Arm 2 (`f=1`) | Arm 3 (`f=0`) | `f0` mean → `f1` mean | Gain |
|---|---|---:|---:|---:|---:|---|---:|
| `32K` (`32,688`) | Prefill (`ms`) | `26257.04` | `20145.95` | `20188.02` | `26493.98` | `26375.510 → 20166.985` (`-23.54%`) | — |
| `32K` | Prefill (`tok/s`) | `1244.923` | `1622.559` | `1619.178` | `1233.79` | `1239.356 → 1620.869` | **`+30.78%`** (`1.3078x`) |
| `32K` | Decode (`ms/tok`) | `35.7212` | `31.6916` | `31.7069` | `35.6391` | `35.6801 → 31.6992` | `-11.16%` |
| `32K` | Decode (`tok/s`) | `27.995` | `31.554` | `31.539` | `28.059` | `28.027 → 31.547` | **`+12.56%`** (`1.1256x`) |
| `65K` (`65,456`) | Prefill (`ms`) | `66635.81` | `44879.09` | `44899.94` | `66547.3` | `66591.555 → 44889.515` (`-32.59%`) | — |
| `65K` | Prefill (`tok/s`) | `982.295` | `1458.497` | `1457.819` | `983.601` | `982.948 → 1458.158` | **`+48.35%`** (`1.4835x`) |
| `65K` | Decode (`ms/tok`) | `41.0216` | `33.3791` | `33.3778` | `40.9747` | `40.9981 → 33.3785` | `-18.59%` |
| `65K` | Decode (`tok/s`) | `24.377` | `29.959` | `29.96` | `24.405` | `24.391 → 29.959` | **`+22.83%`** (`1.2283x`) |
| `131K` (`130,992`) | Prefill (`ms`) | `188763.93` | `107957.57` | `107973.71` | `188727.63` | `188745.780 → 107965.640` (`-42.80%`) | — |
| `131K` | Prefill (`tok/s`) | `693.946` | `1213.366` | `1213.184` | `694.08` | `694.013 → 1213.275` | **`+74.82%`** (`1.7482x`) |
| `131K` | Decode (`ms/tok`) | `51.2753` | `36.5291` | `36.5684` | `51.2569` | `51.2661 → 36.5487` | `-28.71%` |
| `131K` | Decode (`tok/s`) | `19.503` | `27.375` | `27.346` | `19.51` | `19.507 → 27.361` | **`+40.26%`** (`1.4026x`) |

### DF2 Balanced `8K` `q8_0` code/math/prose (`ctx=8192`, `gen=256`, `mtp=15` DFlash2)

Source: `/tmp/w2aj_q8s8_abba.json` (`df2_accept`, `banner_ok=True` on both arms, `pass=True`, `no_accept_collapse=True`).

| Job | `f=0` tok/step | `f=1` tok/step | `f=0` decode `tok/s` | `f=1` decode `tok/s` | `f=0` accept rate | `f=1` accept rate | `tok/s` change |
|---|---:|---:|---:|---:|---:|---:|---:|
| `code` | `5.3125` | `5.4255` | `147.001` | `154.004` | `0.2957` | `0.2963` | `+4.76%` |
| `math` | `7.2857` | `7.7273` | `200.999` | `219.097` | `0.4247` | `0.4577` | `+9.00%` |
| `prose` | `2.9651` | `3.0723` | `82.107` | `87.171` | `0.1361` | `0.1431` | `+6.17%` |
| **Mean** | **`5.1878`** | **`5.4084`** | **`143.369`** | **`153.424`** | — | — | **`+7.01%`** (`1.0701x`); tok/step `1.0425x` (**`+4.25%`**) |

### Post-flip smoke on default binary `cc88542f…` (`/tmp/w2aj_postflip_smoke.json`)

Run with `B70_MUSE_Q8_KV_S8_Q4K` left at its new default (`1`), `new_gpu_faults=0`:

- **`Q5` golden (`UD-Q5_K_XL`):** `5/5` SHAs exact, `df2_parity=True` — `code dfddca5525e4`, `math 6b8fa94bc693`, `prose 2876ef1b54c0`, `P2048_prose 72bbf20b2ce6`, `P4096_prose e3e04cea2f5e`.
- **`Q4` golden (`UD-Q4_K_XL`):** `5/5` SHAs exact, `df2_parity=True` — `code 6c48b26035f1`, `math 99a6573e921d`, `prose 8696824e2324`, `P2048_prose 0f095ae84a0d`, `P4096_prose e3e04cea2f5e`.
- **`Q5` `O mode` `0/1/0/2/0`:** all five hashes `14e42e803951`.
- **`Q4` `32K` `q8_0` default smoke:** `banner_on=True` (`Q8 K/V s8 DPAS on` printed on uniform `Q4_K`), `niah=True`:
  - `22,870`-token chat-wrapped prompt: prefill `13,800.49 ms` (**`1657.188 tok/s`**), decode `1,877.5 ms` (**`32.49 tok/s`**), `sha256=fb845fc363b8`.
  - Companion `32,688`-token raw (non-chat-wrapped) prompt run recorded in the wave log: prefill **`1609.674 tok/s`**, decode **`32.802 tok/s`**.

### CPU eligibility unit test

`arcane/tests/test_muse_2aj_q8s8_q4k_cpu.cpp` covers `muse::q8_kv_s8_eligible` truth table and env-flag combinations: **`32/32` PASS** under both `-O2 -Werror` and ASan/UBSan. Re-verified during closeout by executing the already-built `/tmp/test_muse_2aj_q8s8_q4k_cpu_o2` and `/tmp/test_muse_2aj_q8s8_q4k_cpu_san` binaries: both printed `all 32 checks passed` with `rc=0`.

## 3. Track B — Standalone `muse_glimmer_iquant_fast.hpp` I-Quant Kernels (Not Yet Graph-Wired)

- **Decoupled status:** `arcane/src/models/muse_glimmer_iquant_fast.hpp` is **not** `#include`d by `muse_glimmer_graph.hpp` in Wave-2AJ; none of its kernels run in the `cc88542f…` engine binary. Live I-quant end-to-end speedups are **not** claimed for Wave-2AJ — only standalone GPU verification and cold/warm DRAM microbenchmarks.
- **Type coverage:** `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ4_XS` — together **`70.4%`** of `GSQ-RCO-IQ3_XXS` non-embedding weight bytes, including the `714 MB` `output.weight` LM head.
- **Layout and memory:**
  - **In-place bijective 16-row tile permutation:** weights are permuted in place on device (`convert_gpu` forward and inverse transforms) into a DPAS- and vector-load-friendly 16-row tile order, so **extra weight VRAM is `0 B`** (no second padded weight copy). Works for arbitrary `K % 256 == 0` and `N % 16 == 0`.
  - **Small SLM grid LUTs:** decode grids are looked up from shared-local-memory tables rather than long bit-manipulation chains. Global LUTs total `23 KiB` and are allocated **only when I-quant tensors are initialized**, so `Q4_K`/`Q5_K` models pay **`0 B`**.

### ELF audit & syntax (`steps/12730/output.txt`)

- **Xe-LPG syntax:** `XE_LPG_SYNTAX_OK` for both `muse_glimmer_iquant_fast.hpp` and `test_muse_2aj_iquant_gpu.cpp`; BMG-G31 device build succeeded.
- **Kernel properties:** `kernels 93 bad 0` — all `93` kernels have `grf=128`, `spill=0`, `priv=0`, `ptmb=False`. Maximum SLM is **`32,768 B`** (on `IQ2_S` `ExactKernel`/`DpasKernel`); `DpasKernel`/`ExactKernel` SLM spans `3,072–32,768 B` across the four types; `ConvertKernel` SLM is `0`.

### Exactness & DPAS gates (`steps/12730/output.txt` and `steps/12791/output.txt`)

| Gate | Initial full run (`steps/12730`) | Post-audit-fix run (`steps/12791`, `W2AJ_TRACK_B_ALL_FIXED_PASS`) |
|---|---|---|
| Permutation (`--only perm` / perm suite) | `done` (part of `checks=3720 failures=0 PASS`) | **`241/241` PASS (`failures=0`)** |
| Exact FP32 (`exact`) | `3322`-style checks incl. `11,980,800` values/type, `diffs=0` vs canonicalized oracle; `scalar_model=15,360`/type, `diffs=0` | **`3322/3322` PASS (`failures=0`)**: `18,036,736` values/type × `4` types (`72,146,944` total values) **`diffs=0`** against the canonicalized signed-zero oracle (`ref + 0.0f` on non-`IQ4_XS` types in `test_muse_2aj_iquant_gpu.cpp`, not raw bitwise `-0.0f`/NaN payload equality), `39,424` `scalar_model` values/type **`diffs=0`** |
| Signed zero canonicalization | `61` `-0.0f` in reference → `0` not `+0.0f` (all 4 types) | **`61` → `0` not `+0.0f` (all 4 types)** |
| Non-finite scale oracle (`d = ±Inf`, `sn = 0`) | — (added by audit) | **`inf=64, bad=0` on each of all 4 types** (reference `NaN=0`; denormals in ref: `IQ3_S 325,039`, `IQ3_XXS 323,667`, `IQ2_S 567,557`, `IQ4_XS 76,440`) |
| DPAS accuracy (`dpas`) | `relL2 ≤ 0.000345` vs FP64 (`exact` kernel `relL2 ≤ 7.07e-07`) | **`1450/1450` PASS (`failures=0`)**: `relL2 ≤ 0.000345` vs FP64, **`all_vs_exact ≤ 0.000332`**, `exact vs FP64 ≤ 7.07e-07` |
| CLI fail-closed | — | `BOGUS_ONLY_REJECTED_OK` (unknown `--only` rejected with non-zero exit) |
| GPU faults | `NEW_GPU_FAULTS=0` | `NEW_GPU_FAULTS=0` |

Overall initial full run: `checks=3720 failures=0 PASS` (`W2AJ_TRACK_B_FINAL_PASS`). Post-audit-fix stamp: **`W2AJ_TRACK_B_ALL_FIXED_PASS`**.

### Cold-DRAM ABBA GB/s tables (`M = 1, 8, 16, 188, 512`)

Methodology from `steps/12730/output.txt`: **GB/s of weights, each counted once per launch; launch gaps included. Median of ABBA ×3.** `Gemm` is the pre-existing generic kernel baseline; `exact` is `ExactKernel` (FP32 SIMT, exact against the canonicalized signed-zero oracle `ref + 0.0f` in `test_muse_2aj_iquant_gpu.cpp`); `dpas` is `DpasKernel` (**FP16 operands `sycl::half` + `xmx::dpas<8,8,float>` with FP32 scaling/accumulation** — `M=1` exact FP32, `M >= 2` rounded FP16 path, `relL2 ≤ 0.000345` vs FP64; NOT INT8 DPAS). Speedups are relative to `Gemm` in the same cell. Track B matrix-operand precision is independent of Track A's `q8_0` KV storage.

#### `N×K = 19968×6656` (`gate_up` shape), cold DRAM

| Type | `M` | `Gemm` GB/s | `exact` GB/s (`x` vs Gemm) | `dpas` GB/s (`x` vs Gemm) |
|---|---:|---:|---:|---:|
| `IQ3_S` | 1 | `133.99` | `486.8` (`3.6x`) | `488.1` (`3.6x`) |
| `IQ3_S` | 8 | `21.21` | `286.5` (`13.5x`) | `420.9` (`19.8x`) |
| `IQ3_S` | 16 | `11.56` | `162.7` (`14.1x`) | `395.6` (`34.2x`) |
| `IQ3_S` | 188 | `1.00` | `15.7` (`15.7x`) | `39.6` (`39.6x`) |
| `IQ3_S` | 512 | `0.37` | `5.8` (`15.8x`) | `15.2` (`41.2x`) |
| `IQ3_XXS` | 1 | `63.42` | `463.5` (`7.3x`) | `466.2` (`7.4x`) |
| `IQ3_XXS` | 8 | `16.45` | `262.2` (`15.9x`) | `419.8` (`25.5x`) |
| `IQ3_XXS` | 16 | `8.58` | `167.2` (`19.5x`) | `379.5` (`44.2x`) |
| `IQ3_XXS` | 188 | `0.72` | `15.6` (`21.7x`) | `35.6` (`49.6x`) |
| `IQ3_XXS` | 512 | `0.26` | `5.8` (`21.9x`) | `13.9` (`52.9x`) |
| `IQ2_S` | 1 | `102.65` | `423.1` (`4.1x`) | `423.3` (`4.1x`) |
| `IQ2_S` | 8 | `16.58` | `242.7` (`14.6x`) | `396.3` (`23.9x`) |
| `IQ2_S` | 16 | `8.72` | `134.8` (`15.5x`) | `309.6` (`35.5x`) |
| `IQ2_S` | 188 | `0.73` | `13.0` (`17.8x`) | `31.6` (`43.4x`) |
| `IQ2_S` | 512 | `0.27` | `4.7` (`17.5x`) | `11.9` (`44.3x`) |
| `IQ4_XS` | 1 | `160.26` | `517.9` (`3.2x`) | `516.6` (`3.2x`) |
| `IQ4_XS` | 8 | `28.01` | `340.9` (`12.2x`) | `433.8` (`15.5x`) |
| `IQ4_XS` | 16 | `15.86` | `203.5` (`12.8x`) | `426.9` (`26.9x`) |
| `IQ4_XS` | 188 | `1.39` | `21.1` (`15.2x`) | `43.7` (`31.4x`) |
| `IQ4_XS` | 512 | `0.51` | `8.0` (`15.5x`) | `16.6` (`32.4x`) |

#### `N×K = 6656×19968` (`down` shape), cold DRAM

| Type | `M` | `Gemm` GB/s | `exact` GB/s (`x` vs Gemm) | `dpas` GB/s (`x` vs Gemm) |
|---|---:|---:|---:|---:|
| `IQ3_S` | 1 | `115.76` | `463.7` (`4.0x`) | `458.7` (`4.0x`) |
| `IQ3_S` | 8 | `18.50` | `263.4` (`14.2x`) | `491.7` (`26.6x`) |
| `IQ3_S` | 16 | `10.67` | `143.0` (`13.4x`) | `306.5` (`28.7x`) |
| `IQ3_S` | 188 | `0.99` | `15.5` (`15.7x`) | `37.4` (`37.8x`) |
| `IQ3_S` | 512 | `0.36` | `5.0` (`13.9x`) | `12.4` (`34.5x`) |
| `IQ3_XXS` | 1 | `55.48` | `402.7` (`7.3x`) | `401.1` (`7.2x`) |
| `IQ3_XXS` | 8 | `14.37` | `237.6` (`16.5x`) | `484.6` (`33.7x`) |
| `IQ3_XXS` | 16 | `8.02` | `143.7` (`17.9x`) | `286.7` (`35.7x`) |
| `IQ3_XXS` | 188 | `0.69` | `15.7` (`22.8x`) | `35.0` (`50.7x`) |
| `IQ3_XXS` | 512 | `0.25` | `5.3` (`21.1x`) | `11.8` (`47.5x`) |
| `IQ2_S` | 1 | `91.67` | `384.6` (`4.2x`) | `383.1` (`4.2x`) |
| `IQ2_S` | 8 | `14.36` | `209.6` (`14.6x`) | `303.2` (`21.1x`) |
| `IQ2_S` | 16 | `8.12` | `136.4` (`16.8x`) | `283.6` (`34.9x`) |
| `IQ2_S` | 188 | `0.73` | `13.2` (`18.1x`) | `31.1` (`42.8x`) |
| `IQ2_S` | 512 | `0.26` | `4.5` (`17.1x`) | `9.9` (`37.5x`) |
| `IQ4_XS` | 1 | `136.12` | `487.6` (`3.6x`) | `489.8` (`3.6x`) |
| `IQ4_XS` | 8 | `24.05` | `297.1` (`12.4x`) | `505.7` (`21.0x`) |
| `IQ4_XS` | 16 | `13.55` | `188.2` (`13.9x`) | `350.6` (`25.9x`) |
| `IQ4_XS` | 188 | `1.30` | `20.9` (`16.1x`) | `42.4` (`32.7x`) |
| `IQ4_XS` | 512 | `0.48` | `7.6` (`15.8x`) | `14.9` (`31.0x`) |

- **Aggregate cold speedup ranges across all four types and shapes (`steps/12730`):** at `M ≥ 8`, `exact` is **`11.1–22.8x`** and `dpas` is **`15.0–52.9x`** vs `Gemm`; at `M ≥ 16`, `dpas` is **`23.2–52.9x`**. `M=1` decode reaches `384.6–517.9 GB/s` exact and `383.1–516.6 GB/s` DPAS on the large `19968×6656` / `6656×19968` shapes.
- **Warm-cache reference (`M=1`, `19968×6656`):** DPAS reaches `495.3 GB/s` (`IQ3_S`), `470.2 GB/s` (`IQ3_XXS`), `441.5 GB/s` (`IQ2_S`), `520.5 GB/s` (`IQ4_XS`). Full `240`-row cold/warm table (including `M=2,4,32` and `6656×6656`, `4096×6656` shapes) is preserved in `steps/12730/output.txt` and the structured JSON receipt.

## 4. Dual Read-Only Audits & Folded Fixes

- **Codex Astra 6.3 `high`:** `P0=0, P1=3, P2=7`. **Carbon Pro:** `PASS_WITH_FIXES` (`P0=0, P1=1, P2=5`).
- **Track A disposition:** cleared by both audits with **`0` audit-driven code edits**. The only change between the pre-flip binary (`016801cb…`) and post-flip binary (`cc88542f…`) was the planned `B70_MUSE_Q8_KV_S8_Q4K` default flip `false → true`.
- **Track B disposition — ALL `P1` and clean `P2` findings folded** into `muse_glimmer_iquant_fast.hpp` and `test_muse_2aj_iquant_gpu.cpp`, then re-verified on card 0 (`W2AJ_TRACK_B_ALL_FIXED_PASS`, `NEW_GPU_FAULTS=0`):
  - **Header — memory, queue & lifetime safety:**
    - `convert_gpu` checks `4B` alignment and uses an RAII `ScratchGuard` with `q.wait()` before freeing scratch USM so in-flight device copies cannot touch freed memory.
    - `MuseIquantLuts` is noncopyable, movable, and bound to its owning SYCL context/device; LUT initialization runs on a local in-order queue and frees after a safe wait on destruction/unwind.
    - `valid_launch()` rejects launches on a non-in-order queue (`!q.is_in_order()`) or when the launch queue's context/device does not match the LUT allocation's context/device.
  - **Header — numeric & gate fixes:**
    - Replaced indirect scale expressions with direct FP32 formulas `d * (1 + 2*sn)` and `d * (sn + 0.5f)`, eliminating intermediate `0`/`Inf` combinations that multiply to `Inf*0 = NaN` on non-finite scales (`d = ±Inf, sn = 0` now verified `inf=64 bad=0` per type).
    - `env_iq_dpas_enabled()` now folds `env_iq_fast_enabled()` so the DPAS path can never bypass the master I-quant fast-path enable switch.
  - **Test harness (`test_muse_2aj_iquant_gpu.cpp`) hardening:**
    - `B70_XE_LPG` guard; safe `~Dev()` / `LutGuard` teardown ordering; `.wait_and_throw()` in place of bare `.wait()` so device exceptions propagate.
    - Added `M=7/9/31/33/512` tail shapes and the non-finite scale oracle; split DPAS vs FP64 `relL2` and DPAS vs `exact` `relL2` into separate reported metrics (`all_vs_exact <= 0.000332`); unknown `--only` selectors now fail closed (`BOGUS_ONLY_REJECTED_OK`).

## 5. Next Wave — Wave-2AK (Scout `a5f021ab` Done; Projections, Not Yet Measured)

All numbers in this section are **scout projections**, not Wave-2AJ measurements:

1. **Track A — Wire Track B into the graph (`muse_tu.o`):** `#include muse_glimmer_iquant_fast.hpp` in `muse_glimmer_graph.hpp`, add `FastLoader::upload_iq_permuted()` (permuted load-time upload so weights land on device already in the 16-row permuted layout, keeping `0 B` extra weight VRAM and using SLM LUTs), and fix `set_kq_head` dispatch to use the fast I-quant head path. Projected effect on `GSQ-RCO-IQ3_XXS`: `df2_head` `25.9 ms → ~2.4–3.4 ms` and decode `7.88 tok/s → ~22.9–24.4 tok/s` (`~3x`).
2. **Track B — Extend low-bit I-quant coverage:** add `IQ2_XS`, `IQ2_XXS`, `Q2_0`, `IQ1_M`, `IQ1_S` sharing a `16 KiB` `int8_t iq1s_grid` table and keeping SLM `≤ 20 KiB` per work-group (comfortably inside B70 SLM occupancy budgets), with projected end-to-end decode reaching `~36.6–40.3 tok/s` (`~5x` vs the `7.88 tok/s` baseline).
