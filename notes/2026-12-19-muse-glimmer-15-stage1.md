# Muse Glimmer 1.5 30B in Arcane

<!-- campaign-closeout -->

## Question and identity

On 2026-12-19 UTC we tested whether Arcane could serve Muse Glimmer 1.5 30B on a single Intel Arc Pro B70 and whether short prompt lookup could increase greedy decode speed while preserving the output. The [measurements](../data/2026-12-19-muse-glimmer-15-stage1.json) include the binary and target hashes, prompts, generated ID digests, timings and CPU reference differences.

The source build adds one text-only graph to the unified engine. The input is the publisher's INT4 Q4_K target on one B70 with one slot and FP16 KV. The pinned v2.3 universal archive predates this graph. The CLI checks both the engine and server before using a bundle.

The BF16 model includes the vision tower. The GGUF release provides a separate projector and DFlash-2 drafter. Both companion files are catalogued with automatic selection disabled. The graph has no vision, learned drafter or tensor-parallel execution. The layout tests cover future two- and four-card splits.

### Model identity

| Publisher repository | Revision |
| --- | --- |
| [GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa) | `916bf4e6737f6e99751310a7d4c569f21da516aa` |
| [BF16 target](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa) | `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa` |
| [BF16 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant/tree/f8417c127ef82fd30337acd210ea2a89c9f9f65c) | `f8417c127ef82fd30337acd210ea2a89c9f9f65c` |

The three GGUF SHA-256 digests match the [catalog](../cli/b70_cli/catalog.py). The BF16 index covers 1,436 tensors across 12 shards, including 809 vision tensors. The assistant contains 81 tensors.

## What worked

The [graph](../arcane/src/models/muse_glimmer_graph.hpp) follows the ordering in the [llama.cpp reference](https://github.com/ggml-org/llama.cpp/blob/7d7f0287530bc8981690f361d8c1627dbae1c99a/src/models/muse-glimmer.cpp). It loads the publisher's Q4_K weights directly. The embedding receives unweighted RMS normalization. Each layer applies per-head Q/K normalization, gated attention, then a SwiGLU feed-forward block. The two post-norms use epsilon `1e-8`. Other RMS norms use `1e-5`. Output logits are scaled before the soft cap.

The sliding-window metadata selects 39 local layers with interleaved RoPE and 13 full-attention layers without RoPE. At 1,024 bytes per layer per token, the mirrored local rings take 312 MiB in total. The global layers add 13,312 bytes per token. Logical positions drive RoPE even when a ring wraps.

The native ATEM template distinguishes low, medium, high and xhigh effort. The publisher's generation configuration stops on `200001` and `200008`. Token `200007` separates messages in one turn. Stopping there could discard the answer. Both HTTP paths process recipient headers and route commentary and final text to the content field. The CLI inspector uses the native tokenizer helper.

## Evidence and patches

Run from the repository root in the Arcane build environment. Set `MODEL` to the local target GGUF. The GPU commands use card 5 and read the Linux kernel journal. Choose an idle card and adjust its index as needed.

```bash
B70_MUSE_GGUF="$MODEL" python3 -B arcane/tests/test_muse_glimmer_stage1_cpu.py
python3 -B arcane/tests/verify_muse_glimmer_stage1.py --model "$MODEL" --card 5 --out /tmp/muse-stage1.json
for depth in 4 2
do
    python3 -B arcane/tests/verify_muse_glimmer_stage1.py --model "$MODEL" --card 5 \
        --lookup-abba --depth "$depth" --out "/tmp/muse-lookup-$depth.json"
done
python3 -B arcane/tests/verify_muse_glimmer_stage1.py --model "$MODEL" --card 5 \
    --lookup-abba --depth 2 --tokens 512 --out /tmp/muse-lookup-long.json
```

For an interactive launch, point the [CLI at this source build](../arcane/README.md#use-your-build-with-b70) and run `b70 serve "$MODEL" --quality lossless --lookup 2`. The CLI also recognizes the catalog alias `muse15`.

The CPU gate uses an in-memory HTTP worker, a small GGUF fixture and, when present, the real checkpoint. The real checkpoint passed both optimized and ASan/UBSan checks and seven Jinja template comparisons. The publisher's tokenizer and the native helper also produced identical IDs on eleven raw prompts covering code, multilingual text, whitespace and numbers.

The GPU gate compares generated token IDs for serial and prompt-lookup decoding. Its ring check overwrites stale cache rows with NaNs before attention. These are correctness checks. Timing lines from individual processes are diagnostic only.

The [GPU test](../arcane/tests/verify_muse_glimmer_stage1.py) matched 256 greedy code tokens at depth 7 and 64 sampled tokens at depth 4 with seed 531. For the 8,702-token prompt, both the clean and NaN-poisoned runs returned record 949 and matched all 37 generated IDs. Regular and streaming chat both answered `42` for six times seven over the local HTTP server. Neither ran a vision or DFlash request.

The [AOT build](../arcane/scripts/build.sh) used all eight translation units with one compile job and two link jobs on BMG G31. The compiler emitted 12 undefined-value warnings, the same count as the previous build. The [corrected compiler audit](../data/2026-12-19-arcane-compiler-baseline.json) flags 19 of 4,391 kernels in 54 device binaries. The new sampling kernel has no recorded spills. There were no new GPU faults.

### Reproduce the teacher-forced comparison

Use a CPU build of the linked llama.cpp revision with shared libraries under `$LLAMA/build-cpu/bin`. The [standalone program](../arcane/tests/muse_glimmer_reference.cpp) is separate from the Arcane build. The [input helper](../arcane/tests/muse_glimmer_reference_input.py) uses the local GPU report above, which contains the generated IDs. The repository receipt stores digests only.

```bash
python3 -B arcane/tests/muse_glimmer_reference_input.py "$MODEL" /tmp/muse-stage1.json > /tmp/muse-input
g++ -O2 -std=c++17 -I"$LLAMA/include" -I"$LLAMA/ggml/include" \
    arcane/tests/muse_glimmer_reference.cpp -L"$LLAMA/build-cpu/bin" \
    -Wl,-rpath,"$LLAMA/build-cpu/bin" -lllama -o /tmp/muse-ref-cpu
for flash in on off
do
    /tmp/muse-ref-cpu "$MODEL" "$flash" < /tmp/muse-input > "/tmp/muse-ref-$flash.txt"
done
```

## What failed or remains uncertain

The original standalone SYCL reference process exited 139 with a general protection fault before producing results. A bounded XPU health check then passed and the GPU journal remained clean. All external comparisons below use the CPU backend.

The CPU reference used the same Q4_K file with memory mapping enabled and repacking disabled. It required a `gpt-4o` alias for unrecognized `inkling2` metadata. Both engines received identical IDs. The reference scored one batch of 188 prompt tokens followed by the first 255 Arcane output tokens. This tests each next choice on the same prefix.

| CPU attention | Top choice matches | Zero-based mismatch positions | Rank of Arcane choice |
| --- | ---: | --- | --- |
| Flash on | 251/256 | 69, 123, 129, 162, 166 | Second for all five |
| Flash off | 251/256 | 122, 123, 129, 166, 218 | Third at 218, second elsewhere |

Changing CPU attention changed its top choice at four positions. Three differences persisted at 123, 129 and 166. The comparison establishes neither exact cross-engine parity nor the cause of those differences. No per-layer activation comparison has been made.

## Outcome

Use `--lookup 2` to try the faster text path. Explicit `--lookup 0` selects serial decoding. Each comparison used four fresh processes per prompt in serial, lookup, lookup, serial order. Each cell gives the arithmetic mean decode rate in tokens per second, with the serial measurement first. Percentages compare the means across the three prompts. The timed region excludes model loading and prefill.

| Maximum output | Depth | Code | Math | Prose | Mean change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 4 | 27.760 → 30.565 | 27.725 → 30.265 | 27.710 → 26.175 | +4.58% |
| 128 | 2 | 27.745 → 32.825 | 27.720 → 34.780 | 27.695 → 29.060 | +16.24% |
| 512 | 2 | 27.720 → 30.215 | 27.670 → 33.395 | 27.645 → 27.665 | +9.92% |

All 36 processes reproduced their respective serial baseline IDs. At 512 tokens, depth 2 improved code and math while prose was essentially unchanged. Prompt lookup remains opt-in.

Depth 4 lost speed on prose. Only 15 of 79 proposed tokens matched there. Depth 2 kept 13 of 44 proposals, cutting the work spent checking rejected tokens. The depth 2 follow-up targeted at least 5% mean improvement, no individual regression above 2% and identical output. These measurements cover three prompts on one card.

## When to revisit

See the [record of rejected options](muse-glimmer-15/DO-NOT-REPEAT.md). Compare per-layer activations on the shared mismatch positions before extending the graph to the learned drafter. Revisit deeper prompt lookup if the cost of verifying multiple rows drops or the proposal policy can skip low-acceptance stretches. Rerun the same paired measurements and compare every generated ID.
