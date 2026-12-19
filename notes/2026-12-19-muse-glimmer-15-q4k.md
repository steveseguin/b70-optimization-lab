# Muse Glimmer 1.5 on Arcane with verified Q4_K weights

<!-- campaign-closeout -->

## Question and identity

Can Arcane decode the published Glimmer 1.5 30B INT4 checkpoint faster while keeping every bit of its existing logits? The [receipt](../data/2026-12-19-muse-glimmer-15-q4k.json) covers the December 19 run on one 32 GiB Intel Arc Pro B70, card 5 of the six-card host. The engine uses the original GGUF, one slot, a 12,288-token context, FP16 KV, Lossless mode, low reasoning effort and uncached requests. No model conversion is needed.

## Outcome

Keep the specialization on after validation. All 24 generations matched the same serial IDs over 256 tokens each, for 6,144 matching IDs. Four fresh workers ran generic, specialized, specialized, generic. Both specialized workers beat both controls on each of code, math and prose. Reported rates give the three prompts equal weight. Each worker ran serial first and then lookup at depth two with a reset. The worker reports the first token during prompt processing.

| Mode | Generic tokens/s | Specialized tokens/s | Change | Prompt processing, tokens/s |
| --- | ---: | ---: | ---: | --- |
| Serial | 27.851 | 28.875 | +3.68% | 362.518 → 362.474 |
| Lookup 2 | 30.633 | 32.072 | +4.70% | 358.108 → 360.147 |

A separate [holdout](../arcane/tests/verify_muse_glimmer_holdout.py) matched all 2,029 IDs, counting the two stops, against generic serial. It included SQL, French and reasoning up to 512 tokens, lookup depths 1, 2, 3, 4 and 7, sampling with seed 531, a repetition penalty and an 8,702-token prompt with stale sliding-window entries poisoned. The chat, code, long-context and sampled outputs also matched [Stage 1](../data/2026-12-19-muse-glimmer-15-stage1.json). No GPU faults appeared in these runs.

## What worked

The [new kernel](../arcane/include/kernels/dpas/xe2_q4k_uniform.hpp) checks a property of the checkpoint. All eight scale codes are one and all eight minimum codes match inside each of its 108,802,304 Q4_K blocks. A device scan covers all 418 quantized matrices on load, including embeddings, the output head and every layer. One exception disables the specialization for the graph. Small batches keep the generic kernel's lane assignments, multiply and add order, and reduction tree. Two output rows per subgroup worked well through batch size four on larger matrices. The resulting twelve variants use SIMD16 with 128 registers and zero spill, scratch or private bytes. The [corrected compiler audit](../data/2026-12-19-arcane-compiler-baseline.json) flags the same 19 other kernels as in the prior build.

[The standalone check](../arcane/tests/muse_glimmer_rows.cpp) compared 1,241,382,912 FP32 logits byte for byte against the single-row pass in the same image. It included the generic single-row path, widths two through eight, partial tails and resets on all three prompts. Another 77,788,480 comparisons covered eleven starting positions, including 2,045, 4,093, 6,140 and 8,189. All matched. Flipping a header bit in the last block of an incomplete workgroup disabled the fast path.

## What failed or remains uncertain

The [earlier llama.cpp CPU check](2026-12-19-muse-glimmer-15-stage1.md) still matched 251 of 256 code decisions with either flash attention setting. In a separate local CPU build I changed only the 417 Q4_K projections to dequantize into FP32 and use SGEMM. This matched 256 of 256 with flash attention on and off. Rounding the activation rows through Q8_K before the same SGEMM left 253 and 254 matches respectively. The projection implementation explains the gap in this test. Input rounding by itself did not reproduce all five differences.

[An independent CPU pass](../arcane/tests/muse_glimmer_fp32.cpp) used ggml to unpack the weights, MKL for FP32 matrix multiplication and its own attention and normalization. It matched the top choice on all 768 teacher-forced positions. Across nine positions per prompt at the embedding and all 52 residual outputs, the largest relative L2 difference was 0.0872%. Cross-runtime FP32 equality remains unproven. The bitwise claim is for the two Arcane paths.

## Evidence and patches

The [graph](../arcane/src/models/muse_glimmer_graph.hpp) keeps the existing prompt path. Use `B70_MUSE_UNIFORM_Q4K=0` to restore generic decoding. The [benchmark](../arcane/tests/verify_muse_glimmer_q4k.py) toggles it within one build. The [host gate](../arcane/tests/test_muse_glimmer_stage1_cpu.cpp) checks all 64 legal minimum values and every single-bit mutation of each 96-bit header.

Run each hardware check separately in a monitored user unit with the engine's normal oneAPI and Level Zero environment. Use fresh output directories. The [comparison runner](../arcane/tests/verify_muse_glimmer_rows.py) uses NumPy, the standalone probe and the CPU oracle. `GGML_LIB` is the CPU-only libggml-base directory and `MKLROOT` is the oneMKL installation. The reference build used [llama.cpp at 7d7f0287](https://github.com/ggml-org/llama.cpp/tree/7d7f0287530bc8981690f361d8c1627dbae1c99a).

```bash
inc=(-Iarcane/src/models -Iarcane/include -Iarcane/include/{runtime,loaders}
     -Iarcane/include/kernels/{dpas,moe,attention,ssm,norm_hc,quant,sampling})
icpx -std=c++20 -fsycl -O2 -fsycl-targets=intel_gpu_bmg_g31 -fsycl-device-code-split=per_source \
  -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt \
  "${inc[@]}" arcane/tests/muse_glimmer_rows.cpp -o "$PWD/muse-rows"
g++ -std=c++20 -O3 -march=native -fopenmp -DB70_SHARED_HOST_ONLY -ffp-contract=off \
  "${inc[@]}" -I"$MKLROOT/include" arcane/tests/muse_glimmer_fp32.cpp \
  -L"$GGML_LIB" -L"$MKLROOT/lib" -Wl,-rpath,"$GGML_LIB:$MKLROOT/lib" -lggml-base -lmkl_rt -o "$PWD/muse-fp32"
export MKL_THREADING_LAYER=GNU OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
python3 -B arcane/tests/verify_muse_glimmer_rows.py --model "$MODEL" --card 5 \
  --probe "$PWD/muse-rows" --oracle "$PWD/muse-fp32" --output "$OUT/rows"
python3 -B arcane/tests/verify_muse_glimmer_q4k.py --model "$MODEL" --card 5 --output "$OUT/abba"
python3 -B arcane/tests/verify_muse_glimmer_holdout.py --model "$MODEL" --card 5 --output "$OUT/holdout"
```

For the optional CPU ablation, work in a separate copy of the CPU reference. Include `ggml-quants.h` and `mkl_cblas.h` in `ggml-cpu.c`. Insert the [test branch](../arcane/tests/muse_glimmer_q4k_oracle.inc) just before `const int32_t hint` in `ggml_compute_forward_mul_mat`, then link that copy with `mkl_rt`. Feed `rows/code.input` to the [teacher-forced comparison](../arcane/tests/muse_glimmer_reference.cpp) with each attention setting. Use `MKL_NUM_THREADS=1`, `MKL_THREADING_LAYER=SEQUENTIAL`, `OMP_NUM_THREADS=8` and set `MUSE_Q4K_ORACLE` to `fp32` or `q8`. The independent oracle accepts `--round-q8-k` for the same input-rounding diagnostic. Neither test changes Arcane's math.

## When to revisit

A new tensor layout or arithmetic change needs fresh same-image operator and logit checks. For larger gains, test the published DFlash-2 companion against the unchanged target, including seeded sampling, rejection, context boundaries and stop handling.
