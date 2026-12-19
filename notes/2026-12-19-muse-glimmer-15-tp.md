# Muse Glimmer 1.5 on one, two and four B70s

<!-- campaign-closeout -->

## Question and identity

How much time can we save reading a prompt with Glimmer's Q4_K weights? How much faster can a single chat run when we split each layer across cards?

We ran Meta's Muse Glimmer 1.5 30B INT4 Q4_K text model with and without its Q4_K DFlash-2 companion. The [raw comparisons](../data/2026-12-19-muse-glimmer-15-tp.json) identify the weights, engine, compiler, prompts and generated IDs by SHA-256. We used the first one, two or four 32 GiB Arc Pro B70s on the EPYC host. Each fresh worker ran Lossless mode, FP16 KV, a 12,288-token context and low reasoning effort. We disabled host prompt caching, reset between requests and checked that every input token was evaluated. Each comparison ran A, B, B, A in a single build.

## Outcome

The new prompt kernel improved the mean reading rate by **11.6–17.8%** across the four tested layouts. It runs automatically on eligible weights. With DFlash-2 at depth three we measured **52.53 tokens/s on one B70**, **65.95 on two** and **82.98 on four** on three controlled tasks. The mean generation change from the prompt kernel alone was under 0.4% in either direction.

One card and target-only decoding remain the defaults. Specify two or four cards for tensor parallelism. A regular pull of `muse15` includes the DFlash-2 checkpoint. Pass `--no-drafter` to omit it. Providing `--draft` at launch turns the assistant on. A target-only launch that downloads missing files fetches just the target. For the tested reasoning level, pass `--reasoning-effort low` to `b70 run`.

### Reading a prompt

We used three excerpts from this repository. Each answer ran for 128 tokens. The table gives mean prompt tokens/s before and after enabling the verified prompt kernel, averaged over two workers per column. The control already has the fast decoder. Prompt time includes the first prediction.

| B70s | 512 tokens | 2,048 tokens | 4,096 tokens | Mean read gain | Mean generation change |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 target only | 428.95 → 508.97 | 414.09 → 486.34 | 403.27 → 472.17 | +17.75% | -0.01% |
| 1 + DFlash-2 | 414.21 → 485.63 | 406.08 → 478.36 | 395.66 → 464.85 | +17.51% | -0.15% |
| 2 + DFlash-2 | 626.66 → 723.39 | 657.37 → 761.40 | 642.87 → 742.61 | +15.60% | +0.11% |
| 4 + DFlash-2 | 811.89 → 906.79 | 848.02 → 950.16 | 806.60 → 896.21 | +11.62% | -0.36% |

### Generating a reply

The second set used [the same three tasks as the initial DFlash-2 experiment](2026-12-19-muse-glimmer-15-dflash.md) with 256 generated tokens each. We compared adjacent card counts at the same depth. The one-to-two and two-to-four comparisons each have their own two-card measurement. These tasks provide a controlled comparison with earlier work. The separate 12-task benchmark uses its own timing and stop policy.

| B70s | Code | Math | Prose | Mean tokens/s | Gain | Load | Total memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 → 2 target only | 41.98 | 42.40 | 42.23 | 29.52 → 42.20 | +42.97% | 8.16 s | 15.92 GiB |
| 2 → 4 target only | 53.60 | 54.42 | 54.42 | 42.18 → 54.15 | +28.37% | 9.88 s | 17.96 GiB |
| 1 → 2 with draft | 67.99 | 77.39 | 52.46 | 52.53 → 65.95 | +25.55% | 9.10 s | 17.78 GiB |
| 2 → 4 with draft | 84.74 | 97.76 | 66.42 | 66.00 → 82.98 | +25.73% | 10.73 s | 19.81 GiB |

Code, math and prose show tokens/s at the larger card count. Load and memory also refer to the larger count. Memory is the worker's estimate across all cards. For comparability with the earlier three-task test, each rate divides the full 256 output IDs by the worker's generation time. The prompt pass already predicted the first ID.

All 6,144 IDs in the prompt tests matched the one-card control. The 12,288 IDs in the generation comparisons matched the previous serial run. The extra 11 cases matched all 2,098 IDs per configuration, including 2 stops, on both direct and host-staged transfers. They covered seeded sampling, penalty changes, long context and the last two cache slots. No GPU faults were recorded.

## What worked

- The [Glimmer graph](../arcane/src/models/muse_glimmer_graph.hpp) checks every uploaded Q4_K matrix on each device. With all scale codes equal to one and each block's minimum codes identical, the [prompt kernel](../arcane/include/kernels/dpas/xe2_gemv.hpp) can decode each pair of subblocks together. It keeps the two BF16 activation parts and the original FP32 update order. Q, K, V and the attention gate can share a packed input. So can the two feed-forward inputs. This path applies above 32 prompt rows. A failed weight check falls back to general decoding and prompt projection.
- Each card computes complete dot products for a subset of the output channels. The [gather](../arcane/include/runtime/tp_row_gather.hpp) puts the FP32 columns back in their original order. The four feed-forward shards have 5,120, 5,120, 4,864 and 4,864 channels. Each card has its own embedding table. The first card runs the output head, sampling and optional drafter. The graph checks available memory per card before loading.
- The [standalone comparison](../arcane/tests/muse_glimmer_tp.cpp) captured the embedding, all 52 residual outputs and every vocabulary score at selected positions. One generic reference and five comparisons covered the new one-card prompt kernel and both transfers on two and four cards. Each comparison matched 312,552,448 residual values and 18,386,368 logits byte for byte, or **1,654,694,080** matches in total. We checked verification widths 1–8, tails on both sides of 32, positions 127, 2,047, 4,095, 6,143 and 8,191, and rewriting rejected tokens. Each multi-card test also checked 320 consecutive uses of the buffers.
- The operator screen matched all 378,269,696 FP32 outputs across eight projection candidates. For the winning 4×8 tile, the weighted sum of projection times gave a 22.0–22.2% rate improvement across rank shapes. This is a calculation over the individual matrix timings. It excludes attention, layer transitions and transfers.

## What failed or remains uncertain

The first four-card gather indexed arrays at runtime. Intel's compiler allocated 88 private bytes per lane, 1,408 bytes for a SIMD16 group. Selecting the source at a fixed index removed that allocation. Both versions matched the CPU layout at all 13,268,080 positions, including padding boundaries. On one device the change had little effect on short rows. The integrated image has 4,414 kernels with the same 19 spill entries as [the previous compiler baseline](../data/2026-12-19-arcane-compiler-baseline.json). Neither gather nor the new prompt kernel has a private or spill buffer.

These card comparisons include the cost of gathering the columns. We used direct peer access for the timings. Host staging passed the extra cases but has no speed result. More cards speed up a single reply at the cost of extra embedding tables, transfers and load time. Their combined memory footprint rises.

The two-card rates in each pair are close. Comparing the one-card result to a different build or a different day cannot isolate the prompt kernel or the cost of checking drafts. The paired runs above isolate one change at a time.

The test covers one chat and text weights. It does not establish vision support, concurrent slot performance or equivalence to a higher-precision checkpoint. The exception test injects a host failure after completed device work. Recovery from a device fault during a live peer read is outside that test.

## Evidence and patches

The first set of measurements uses the Glimmer files from `a9c7400d7d`. See the [copy follow-up](#follow-up-on-the-fp32-copies) for the subsequent change and repeat measurements. The measured worker includes the DeepSeek trials from the same development session. The receipt binds the executable by hash and records the Glimmer source files. The compiler scan compared the full build with the existing spill list. The CLI also passed 47 dispatch checks, including unsupported group sizes and conflicting settings.

The [CPU layout test](../arcane/tests/test_muse_glimmer_stage1_cpu.cpp), [probe driver](../arcane/tests/verify_muse_glimmer_tp_probe.py), [prompt benchmark](../arcane/tests/verify_muse_glimmer_prefill.py), [scaling check](../arcane/tests/verify_muse_glimmer_dflash.py) and [extra cases](../arcane/tests/verify_muse_glimmer_holdout.py) are in this tree. The [weight check and one-card reference](2026-12-19-muse-glimmer-15-q4k.md) explain how to produce the forced token files under `$OUT/rows`. Set `MODEL` and `DRAFT` to the GGUF files listed in the receipt. Use a fresh output directory in a monitored user unit and run one GPU job at a time.

```bash
inc=(-Iarcane/src/models -Iarcane/include -Iarcane/include/{runtime,loaders}
     -Iarcane/include/kernels/{dpas,moe,attention,ssm,norm_hc,quant,sampling})
flags=(-fsycl -std=c++20 -O2 -fsycl-targets=intel_gpu_bmg_g31 -fsycl-device-code-split=per_source
       -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt)
icpx "${flags[@]}" "${inc[@]}" arcane/tests/muse_glimmer_tp.cpp -o "$OUT/tp"
python3 -B arcane/tests/verify_muse_glimmer_tp_probe.py --model "$MODEL" \
  --probe "$OUT/tp" --rows "$OUT/rows" --output "$OUT/check"
bash arcane/scripts/build.sh "$OUT/b70_engine"
args=(--engine "$OUT/b70_engine" --model "$MODEL" --card 0)
pf=arcane/tests/verify_muse_glimmer_prefill.py
python3 -B "$pf" "${args[@]}" --output "$OUT/serial"
args+=(--draft "$DRAFT")
for n in 1 2 4; do
  python3 -B "$pf" "${args[@]}" --tp "$n" --reference "$OUT/serial/report.json" --output "$OUT/pf$n"
done
for k in 0 3; do
  for n in 2 4; do
    python3 -B arcane/tests/verify_muse_glimmer_dflash.py "${args[@]}" --spec "$k" \
      --control-depth "$k" --control-tp "$((n/2))" --tp "$n" --output "$OUT/scale$n-$k"
  done
done
for n in 2 4; do
  check=(python3 -B arcane/tests/verify_muse_glimmer_holdout.py "${args[@]}" --spec 3 --tp "$n" --edges)
  "${check[@]}" --output "$OUT/peer$n"
  "${check[@]}" --host --output "$OUT/host$n"
done
```

To repeat the two operator screens, use [the experimental projection variants](muse-glimmer-15/probes/q4k-variants.patch) only in an isolated include directory. The [projection screen](muse-glimmer-15/probes/prefill.cpp) uses actual layer-zero weight blocks and generated activations. The [column check](muse-glimmer-15/probes/gather.cpp) uses arbitrary bit patterns on one device. The times are diagnostic.

```bash
tests=notes/muse-glimmer-15/probes
git show d6af73dff9:arcane/include/kernels/dpas/xe2_gemv.hpp >"$OUT/xe2_gemv.hpp"
patch -s "$OUT/xe2_gemv.hpp" <"$tests/q4k-variants.patch"
icpx "${flags[@]}" -I"$OUT" "${inc[@]}" "$tests/prefill.cpp" -o "$OUT/projection"
mkdir "$OUT/historical"
git show a9c7400d7d:arcane/include/runtime/tp_row_gather.hpp >"$OUT/historical/tp_row_gather.hpp"
git show "a9c7400d7d:$tests/gather.cpp" >"$OUT/historical/gather.cpp"
icpx "${flags[@]}" "${inc[@]}" "$OUT/historical/gather.cpp" -o "$OUT/columns"
"$OUT/projection" "$MODEL" 5 measure
"$OUT/columns" 5
```

## Follow-up on the FP32 copies

We replaced a cast from an FP32 pointer to a vector of unsigned integers with a fixed 16-byte copy. Keeping the pointers typed as floats avoids relying on the compiler to treat two unrelated types as aliases. The source rank stays fixed at each read.

The [follow-up record](../data/2026-12-19-muse-glimmer-15-copy.json) covers three runs of a [local copy test](muse-glimmer-15/probes/compare.cpp) on card 5. We copied identical input bytes to separate typed allocations. Each run checked both kernels against an independent CPU layout for 13,268,080 arbitrary words. Every bit matched. The 13 kernels in the test used no private storage or spills.

This table shows **changes in summed copy time**. A negative number means less time. We used medians over eight paired rounds at each width, then added the times at 4,096, 19,968 and twice at 6,656 columns. We checked a deliberately uneven 136-column case separately. The one-row timings varied across runs. The measurement excludes all peer traffic and barriers.

| Rows | First run | Second run | Third run |
| ---: | ---: | ---: | ---: |
| 1 | -1.36% | +0.09% | +0.15% |
| 4 | +0.10% | -0.16% | -0.02% |
| 8 | -0.24% | -0.21% | -0.50% |
| 33 | +1.30% | +1.66% | +2.14% |
| 128 | -10.80% | -10.82% | -10.84% |
| 256 | -0.06% | -0.16% | -0.12% |

After the change the full GPU probe again matched each of 1,654,694,080 reference values. The integrated compiler scan found the same 19 existing spills. We repeated the prompt, scaling and extra cases. All 35,216 token observations, including stops, agreed with the earlier runs. Prompt processing with the draft loaded improved 17.74%, 15.49% and 12.05% over the generic prompt kernel on one, two and four cards respectively.

These are the fresh scaling pairs on the three 256-token tasks. Each pair used the same build and the same number of proposals. They measure the effect of card count. We made the copy change for correctness and portability.

| Compared cards | Proposals | Fewer cards, tokens/s | More cards, tokens/s | Change |
| --- | ---: | ---: | ---: | ---: |
| 1 → 2 | 0 | 29.52 | 42.22 | +43.01% |
| 2 → 4 | 0 | 42.11 | 54.15 | +28.58% |
| 1 → 2 | 3 | 52.45 | 66.05 | +25.92% |
| 2 → 4 | 3 | 66.07 | 82.79 | +25.30% |

To repeat the follow-up, run the same probe and worker commands above on the updated source. Use the same compiler flags and include directories for the separate local copy comparison.

```bash
icpx "${flags[@]}" "${inc[@]}" notes/muse-glimmer-15/probes/compare.cpp -o "$OUT/copy"
for pass in 1 2 3; do
  "$OUT/copy" 5
done
```

## When to revisit

The [verification experiment](2026-12-19-muse-glimmer-15-verify.md) tested the three-proposal target pass at its per-card matrix widths. A split across whole output channels can preserve each reduction. Changing the sequence of terms inside a dot product needs its own full reference comparison. Repeat the weight scan, residual and logit checks for any new checkpoint.
