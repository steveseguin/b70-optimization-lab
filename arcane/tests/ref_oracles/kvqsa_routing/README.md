# `kvqsa_routing_ref` — Backlog `K15` Pure ISO C99 Reference Oracle (`KVQSA`, `arXiv:2612.38596v1`)

SPDX-License-Identifier: `MIT-0`  
Namespace: `kvq_` / `KVQ_` (zero collisions with `lkv_`, `arc_kv_`, `arc_loom_`, `br_`, `coda_`, `hwr_`, or `ikc_`).

> **Canonical Naming Guard:** The academic method and paper are **`KVQSA`** (*"KVQSA: Lightweight Query-Selective Attention Heads for Zero-Backbone-Training Local Long-Context LLM Acceleration"*, [`arXiv:2612.38596v1`](https://arxiv.org/abs/2612.38596), Dec 23–24, 2026). There is **no** `"KVQSA-V3"` paper — do not rename or cite it as `"KVQSA-V3"`.

## Files & Exact Sizes

| File | Bytes | Lines | Role |
| :--- | ---: | ---: | :--- |
| `kvqsa_routing.h` | `21586` | `412` | Public API, policy constants, `Q8_0` (34 B) & `Q4_0` (18 B) structs, status/gate enums |
| `kvqsa_routing.c` | `70626` | `2121` | Pure ISO C99, zero-heap, zero-`libm` oracle with fail-closed atomic commit |
| `test_kvqsa_routing.c` | `56317` | `1172` | Unit tests, `0xA5` sentinel preservation suite, honest FP64 `cos_sim` / recall benchmark |
| `README.md` | *(this file)* | — | Verification proofs, verbatim claims vs `[MODEL_ASSUMPTION]`, `steve-b70s` checklist |

Compiled binaries (`kvqsa_routing.o`, `kvqsa_routing_nosp.o`, `test_kvqsa_routing`) are deleted after verification.

## Build, Verification & `nm -u` Zero-Heap Proof

```sh
gcc -std=c99 -O2 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off \
    -c kvqsa_routing.c -o kvqsa_routing.o
nm -u kvqsa_routing.o

gcc -std=c99 -O2 -fno-stack-protector -Wall -Wextra -Werror -Wpedantic -ffp-contract=off \
    -c kvqsa_routing.c -o kvqsa_routing_nosp.o
nm -u kvqsa_routing_nosp.o

gcc -std=c99 -O2 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off \
    -fsanitize=address,undefined test_kvqsa_routing.c kvqsa_routing.c \
    -lm -o test_kvqsa_routing
./test_kvqsa_routing
```

- **`-lm` scope:** Test binary only (for independent FP64 oracle `sqrt()`, `cos()`, `log()`, `exp()`). The library `kvqsa_routing.c` uses zero `libm` calls (bit-level IEEE-754 finite/FP16 helpers + 6-iter Newton-Raphson `kvq_sqrt_f64` verified `<= 1e-14` rel vs `libm sqrt()`).
- **`nm -u kvqsa_routing.o` (plain `-O2`):**
  ```text
                   U __stack_chk_fail
  ```
- **`nm -u kvqsa_routing_nosp.o` (plain `-O2 -fno-stack-protector`):** *(empty — zero undefined external symbols!)*
  - Zero `malloc` / `calloc` / `realloc` / `free`. Zero stdio. Zero `libm`.
- **ASan + UBSan + LeakSanitizer test result:**
  ```text
  Summary: 8/8 tests passed, 1239383 assertions, 0 failures
  ```
  All negative/fail-closed tests verify `0xA5` sentinel bytes remain 100% untouched across every destination buffer (`NULL`, `NaN`/`sNaN`/`+Inf`/`-Inf`, corrupt FP16 `d_f16` scales, non-pow2 lengths, `head_dim < 32` / `> 1024`, `page_size == 0`, `p_recent < 2048` / `> 4096`, `num_pages` mismatch, `k_older > older_count`, truncated output/scratch buffers, stale `generation`, `aba_tag` mismatch, `layer_id` mismatch, scratch aliasing, `FLT_MAX` / FP16 scale overflow, bad RHT sign, GQA divisibility mismatch, invalid sort enum, and gated `32K` single-slot call).

## What Is Implemented

1. **Strict Activation Gate (`kvq_eval_gate`, `kvq_run_gated_topk`):**
   - Strictly **OFF** at `ctx_len < 131072` (including `32K` single-slot even if flags are forced on!).
   - Strictly **OFF** on non-global layers (`is_swa_layer` / `is_recurrent_layer`, matching hybrid SWA/GDN models).
   - **ON** when `ctx_len >= 131072` (128K) AND `host_kv_active == 1`, OR when `ctx_len >= 1048576` (1M) AND explicit `gpu_kv_1m_opt_in == 1`.
   - Emits `split_k_required = 1` when working/selected block count exceeds `1024`.
2. **Mandatory Recent-Window Pin `P_recent` (`[2048, 4096]`):**
   - Rejects `p_recent_tokens < 2048` or `> 4096` fail-closed (`KVQ_ERR_INVALID_P_RECENT`).
   - Unaligned `p_recent_tokens` rounds `first_pinned_page` down (`recent_start / page_size`) so at least `p_recent_tokens` are guaranteed covered.
   - Retains 100% of pinned tail pages unconditionally even when scored `-100.0f` against `+100.0f` older pages.
3. **FWHT / RHT & `r = 4` Mean-Pool + RMSNorm:**
   - Power-of-2 checked fail-closed (`1..4096`), double-precision internal butterfly, unnormalized (`FWHT(FWHT(x))/N == x` verified `<= 1e-12` FP64 / `<= 1e-5` FP32), orthonormal, and `INV_N` modes.
   - Deterministic Rademacher sign RHT (`kvq_generate_rht_signs`, `kvq_rht_forward_f32`, `kvq_rht_inverse_f32`).
   - Incremental `r = 4` block mean-pool + RMSNorm helper (`kvq_pool_r4_rmsnorm_f32`).
4. **ggml-Compatible `Q8_0` (34 B) & `Q4_0` (18 B) + Hadamard Quantizers & Scorers:**
   - Exact block-32 layout (`lo` nibble = `[0..15]`, `hi` nibble = `[16..31]`, `q + 8`, signed `max / -8.0` scale for `Q4_0`; symmetric `amax / 127.0` for `Q8_0`).
   - Integer block dot-product accumulation scaled in FP64 (`Q8×K8`, `F32×K8`, `Q4×K4`, `F32×K4`) + multi-head MQA/GQA page scorer (`use_relu` toggle).
5. **ABA / Generation-Tagged Deterministic Top-K Selector (`kvq_select_topk_pages`):**
   - Validates `generation`, `aba_tag`, `layer_id`, `ctx_len`, `page_size`, `num_pages`, `p_recent_tokens`, `k_older`, buffer caps, scratch aliasing, and finiteness of **all** page scores before touching any output.
   - Canonical IEEE-754 integer-key bijection (`-0.0f == +0.0f`, zero float comparisons in heap/sort, zero UB) + tie-break strictly by ascending `page_id`.
   - Caller-provided scratch slab (`O(older * log k)` bounded min-heap + iterative heapsort, zero recursion, zero heap). Supports `KVQ_ORDER_ASC_PAGE_ID` (coalesced DMA order) and `KVQ_ORDER_SCORE_DESC_THEN_PINNED`.

## Honest Synthetic `cos_sim` & Top-K Recall Benchmark (`[MODEL_ASSUMPTION]`)

Inputs are **synthetic** (NOT real trained model weights!): `N = 2048` pages, `Q = 16` queries, independent FP64 unquantized oracle.
- **Regime A:** Isotropic Gaussian `N(0, 1)`.
- **Regime B:** Outlier-channel + mean-bias synthetic (4 channels scaled `15x` on keys, 2 channels scaled `4x` on queries, DC bias `~ N(0, 0.8)` per channel, value outlier `6x` on 1 channel).

| Head Dim & Regime | `Q8_0` raw (`Q8xK8`) | `Q8_0+RHT` (`Q8xK8` / `F32xK8`) | `Q4_0` raw (`Q4xK4`) | `Q4_0+FWHT` (`Q4xK4`) | `Q4_0+RHT` (`Q4xK4` / `F32xK4`) | Softmax Attn `cos_sim` (`Q8+RHT` / `Q4+RHT`) | `R@64` (`Q8+RHT` / `Q4_raw` / `Q4+FWHT` / `Q4+RHT`) | `R@128` (`Q8+RHT` / `Q4+RHT`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`D=128` Regime A** (Isotropic) | `0.999971` | `0.999971` / `0.999986` | `0.992676` | `0.992673` | `0.992730` / `0.996349` | `0.999971` / `0.992646` | `0.9893` / `0.8789` / `0.8906` / `0.8906` | `0.9932` / `0.9062` |
| **`D=128` Regime B** (Outlier+Bias) | `0.999954` | `0.999987` / `0.999994` | `0.990027` | `0.996273` | `0.997112` / `0.998303` | `0.999847` / `0.965654` | `0.9941` / `0.8701` / `0.9199` / `0.9355` | `0.9961` / `0.9463` |
| **`D=256` Regime A** (Isotropic) | `0.999971` | `0.999972` / `0.999986` | `0.992706` | `0.992552` | `0.992516` / `0.996280` | `0.999976` / `0.993363` | `0.9912` / `0.8867` / `0.9053` / `0.8906` | `0.9932` / `0.9019` |
| **`D=256` Regime B** (Outlier+Bias) | `0.999968` | `0.999990` / `0.999995` | `0.992882` | `0.997441` | `0.997219` / **`0.998565`** | `0.999937` / `0.981170` | `0.9922` / `0.8711` / `0.9424` / `0.9346` | `0.9951` / `0.9448` |

**Honest comparison vs `0.9985` gate (`Q4_0+RHT`):**
- `D=128` Regime A: `Q4xK4` `0.992730` (`-0.005770`, BELOW), `F32xK4` `0.996349` (`-0.002151`, BELOW), Attn `0.992646` (`-0.005854`, BELOW).
- `D=128` Regime B: `Q4xK4` `0.997112` (`-0.001388`, BELOW), `F32xK4` `0.998303` (`-0.000197`, BELOW), Attn `0.965654` (`-0.032846`, BELOW).
- `D=256` Regime A: `Q4xK4` `0.992516` (`-0.005984`, BELOW), `F32xK4` `0.996280` (`-0.002220`, BELOW), Attn `0.993363` (`-0.005137`, BELOW).
- `D=256` Regime B: `Q4xK4` `0.997219` (`-0.001281`, BELOW), **`F32xK4` `0.998565` (`+0.000065`, PASS)**, Attn `0.981170` (`-0.017330`, BELOW).

**Why synthetic `Q4xK4` is honestly below `arXiv:2612.38596v1` Table 2's `0.99869`:**
1. In the paper, `0.99869` is **full-vocab logit cosine similarity** (after residual stream, RMSNorm, MLP, and `202,048`-vocab LM head over `1,028` tokens) — NOT a single-layer `Q4xK4` dot-product vector.
2. Production `KVQSA` / `llama.cpp` keeps `Q` in FP16/FP32 (like `F32xK4`, which cuts quantization variance ~2× vs `Q4xK4`) and keeps the compact **routing index cache in FP16** (`+106 MiB` FP16 for 30B).
3. On outlier-heavy Regime B, adding RHT lifts `Q4_0` `R@64` by **`+6.54 pp`** (`D=128`) and **`+6.35 pp`** (`D=256`) over raw `Q4_0`, matching the qualitative lesson in `arXiv:2612.38596v1` (without Hadamard alignment, `cos` drops sharply).

## Verbatim Paper Claims (`arXiv:2612.38596v1`) vs `[MODEL_ASSUMPTION]`

### Verbatim Claims from `arXiv:2612.38596v1` (Dec 23–24, 2026) & `BACKLOG_2027.md`
- **Model & distillation:**
  - `Muse-Glimmer-1.5-30B-UD-IQ4_XS` (52 layers: 39 SWA `window=2048` RoPE + 13 global NoPE layers, 32 Q / 2 KV, `D=128`): `+55.4M` params (`+106 MiB` FP16), distilled in `20.2 s` on `8× A100` from 6 unlabeled 8K documents (`~48K` tokens), `LeakyReLU(0.05) -> ReLU` annealing (`lr=1.5e-3`, 150 warmup + 300 anneal), mean held-out top-512 attention mass recall `89.01%`.
  - `Qwen3.8-27B-UD-IQ4_XS` (65 layers: 49 GDN linear + 16 global RoPE full-attention, `d_model=5120`, `D=256`): `+52.4M` params (`0.19%`), distilled in `128.6 s` / `1.64 GiB` VRAM, mean top-512 attention mass recall `90.76%`.
- **Speedups (single A100 80 GB, paper-reported, NOT Intel Arc receipts):**
  - `Muse-Glimmer-1.5-30B`: `49.85 -> 47.71 tok/s` (`8K–1M`, `5.18×` GPU-KV decode, `1.63×` prefill at 1M in `24.43 GB` VRAM); Host-KV PCIe offload at `512K`: dense `0.37 tok/s` vs KVQSA `18.09 tok/s` (`48.89×`).
  - `Qwen3.8-27B`: `50.23 -> 46.53 tok/s` (`8K–1M`, up to `8.97×` GPU-KV decode at 1M, `7.23×` at 128K low-VRAM host offload).
- **Table 2 Full-Block Kernel Equivalence (`1,028` tokens, `202,048`-token vocab, full-vocab cosine similarity vs dense FlashAttention):**
  - `FP16`: `0` NaNs, `0.99995`
  - `Q8_0 (w/ Hadamard)`: `0` NaNs, `0.99920`
  - `Q4_0 (w/ Hadamard)`: `0` NaNs, `0.99869` *(unaligned without Hadamard drops to `0.986` per `kvqsa/docs/troubleshooting.md`)*
- **Split-K Guard:** Automatic split-K partitioning triggers when working block count exceeds `1,024` (bounds CUDA per-CTA shared memory to `<= 2.5 KB`; without it, `P_recent = 12288` hits `72,960 B > 48 KB`).
- **Paired Quality & `P_recent = 0` Limitation:** All paired benchmarks in `v1` used `P_recent = 0` (`K_tok = 4096` for 798Q reasoning suite), where GPQA Diamond (`198Q`) showed `-3.03 pp` (`+0/-6`) exclusively on ultra-long CoT traces (`P90 = 19K` tokens). Nonzero `P_recent` is listed as future work in the paper.
- **Indexing geometry (Figure 1):** Single-head MQA index key `W_k` (`1 × 128d`) into FP16 raw index cache -> `O(1)` incremental `r = 4` mean-pool + RMSNorm + optional RoPE/NoPE -> multi-head index query `W_q` (`4 × 128d`) -> multi-head ReLU block scoring -> Top-K selection.

### `[MODEL_ASSUMPTION]` Items in This Oracle
1. **`P_recent ∈ [2048, 4096]` hard policy:** The paper *did not* prove `[2048, 4096]` eliminates `-3.03 pp` GPQA Diamond loss; this range is Arcane K15's conservative fail-closed policy pending live GPQA / tool-calling ablations.
2. **Exact multi-head ReLU aggregation formula:** The paper describes "multi-head ReLU block scoring" without reproducing the exact reduction equation in the public summary snippets; this oracle uses `sum_{h=0..H_q-1} max(0, dot(q_h, k_{p,h/g}) / sqrt(D))`.
3. **RHT sign vector PRNG (`SplitMix64`):** Placeholder deterministic Rademacher sign generator; production MUST pair the exact rotation sign vector stored/expected by the kernel and checkpoint.
4. **Synthetic Benchmark Distributions (Regime A & Regime B):** Not real Muse/Qwen activations; used strictly to measure honest quantization behavior without fudging.
5. **1M GPU-KV opt-in floor (`>= 1048576`):** Enforces explicit opt-in strictly at `1M+` when Host-KV is inactive (conservative K15 gating beyond the `128K` Host-KV floor).
6. **`r = 4` RMSNorm `eps`:** Caller-supplied (tested at `1e-6f`).
7. **Quantized routing-head scoring (`Q8_0`/`Q4_0`+Hadamard) vs FP16 index cache:** Paper keeps the tiny index cache in FP16; this oracle additionally models quantized `Q8_0`/`Q4_0`+Hadamard routing dot products so both compressed-index and `KV`-aligned XMX kernels can be cross-checked against FP64.

## `steve-b70s` K15 Integration Checklist

- [ ] **Keep OFF at `32K` single-slot** (and on all SWA/GDN/Mamba layers); gate behind `ctx_len >= 131072 && host_kv_active` (or explicit `1M` GPU-KV opt-in).
- [ ] **Keep `P_recent` configurable in `[2048, 4096]`** (default `2048`); run paired GPQA Diamond (`19K` CoT) + strict-schema tool-calling ablation against `P_recent = 0` and dense attention before loosening.
- [ ] **Pair compressed KV with `K12` `PRO-KV` (pre-RoPE mean removal) + `KeepL0` (FP16 Layer-0 keys)** and ensure explicit Hadamard rotation alignment (`self_k_rot` / `self_v_rot`) matches the dense FlashAttention path.
- [ ] **Keep `Q` in FP16/BF16/FP32 and start with FP16 routing index cache** (or benchmark `Q8_0`+RHT index cache before considering `Q4_0`+RHT or `C-RHT-2b`).
- [ ] **Wire `kvq_index_tag_t` (`generation`, `aba_tag`, `layer_id`, `ctx_len`, `page_size`, `num_pages`)** to the VMM/Host-KV pool epoch so recycled pages fail closed instead of causing silent cross-slot reads.
- [ ] **Lower `FWHT` + `Q8_0`/`Q4_0`+RHT dot scorer + deterministic top-K to static-shape Xe2 SYCL/ESIMD** (0 B GRF spill on `bmg_g31` & `bmg_g21`; enforce `split_k_required` when working blocks `> 1,024`; verify `ndiff = 0` / tie-break parity against this C99 oracle!).
- [ ] **Emit `DFlash` + `LM4` `-30%` acceptance warning** and run live `1M` NIAH `20/20` @ `131K+` + real Arc B70 `tok/s` receipts (`Lossless` vs `Balanced` and `T=0` vs `T>0` clearly separated).
