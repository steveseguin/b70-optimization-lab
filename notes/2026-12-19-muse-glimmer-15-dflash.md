# Glimmer 1.5 with the published DFlash-2 companion

<!-- campaign-closeout -->

## Question and identity

Can the smaller model speed up text generation on one 32 GiB Arc Pro B70 while leaving every choice to the original model? We used the [publisher's Q4_K target and companion](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa) on card 5 of the six-card host. The [receipt](../data/2026-12-19-muse-glimmer-15-dflash.json) records file hashes, inputs, timings, output digests, counters and the independent checks. All benchmark runs used Lossless, FP16 KV, a single slot, a 12,288-token context, low reasoning effort, greedy decoding and empty caches.

## Outcome

Opting in to three proposals per step raised mean generation speed **70.11%**, from 28.979 to 49.295 tokens/s. All 3,072 IDs in four fresh workers matched the unchanged [serial reference](2026-12-19-muse-glimmer-15-q4k.md). We ran serial, assisted, assisted, serial in one build. Each worker processed code, math and prose in that order, resetting before each request. Each answer had 256 tokens. The first token is included in prompt processing. The mean gives equal weight to each prompt.

| Prompt | Serial tokens/s | Assisted tokens/s | Change | Proposals accepted per run |
| --- | ---: | ---: | ---: | ---: |
| Code | 28.994 | 51.208 | +76.62% | 169 of 255 |
| Math | 28.983 | 57.608 | +98.77% | 178 of 230 |
| Prose | 28.962 | 39.070 | +34.90% | 142 of 339 |

The companion added 1.86 GiB of device memory (15.12 → 16.98 GiB reported) and 0.824 s at launch (6.809 → 7.633 s). Prompt processing fell 3.49% (367.048 → 354.243 tokens/s). For a short answer, startup and prompt work may outweigh the gain.

Both the standard depth-three check and a seven-proposal run with single-row verification matched 2,098 IDs from serial generation, including two stops in each run. All eleven cases matched, including the final context slot. The local CLI and two loopback servers at depths three and seven returned 42 for six times seven. We checked ordinary and streamed responses on both servers. No GPU faults appeared.

## What worked

The target captures the input to layers 2, 14, 26, 38 and 50. The [five-layer companion](../arcane/src/models/muse_glimmer_dflash.hpp) uses these features and the target's embedding and output tables. It keeps a separate FP16 window, applies grouped dynamic convolution and ranks up to 16 candidates per position using the learned transitions. Only committed rows advance the logical history. The target still selects each ID, applies sampling and repetition penalties, and enforces stops. The [format check](../arcane/src/models/muse_glimmer_dflash_host.hpp) validates the layout and all 81 tensors. The device checked 9,984,000 Q4_K blocks across 36 companion matrices. The fast kernel is conditional on the weight headers.

The [standalone probe](../arcane/tests/muse_glimmer_dflash.cpp) reproduced all 5,376 target IDs across depths one through seven on the three prompts. It checked 106,496 convolution values and exercised the selector at every width. The [independent CPU calculation](../arcane/tests/muse_glimmer_dflash_reference.py) used NumPy and ggml weight unpacking. On the first block for each prompt, the 21 choices and all 336 top-16 memberships matched. The largest relative L2 difference across hidden and gate results was 0.00527%.

## What failed or remains uncertain

Deeper proposals cost more to verify. In the diagnostic sweep, seven proposals gave 20.48 tokens/s on prose versus 38.81 with three. The sweep selected three for the fresh-worker trial. The sweep does not establish the optimal depth for other prompts or devices. The CPU assistant check covers the first block. The exactness claim compares final Arcane outputs with serial Arcane on these inputs.

The companion must be supplied explicitly as a local GGUF. Without it the model runs serially by default. Prompt lookup is a separate option. For this run the lab CLI used one card. The assistant is a text feature. We used the GGUF geometry, [llama.cpp's DFlash implementation](https://github.com/ggml-org/llama.cpp/blob/7d7f0287530bc8981690f361d8c1627dbae1c99a/src/models/dflash.cpp) and the [vLLM Qwen3 DFlash-2 implementation](https://github.com/vllm-project/vllm/blob/4af586e185b028acf08312a4dee381b5998a137e/vllm/model_executor/models/qwen3_dflash2.py) as references for the model math. The execution path and tests here are Arcane code.

## Evidence and patches

Use a source build with this change. Set `MODEL` to the target, `DRAFT` to the matching `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, and `OUT` to a new results directory. Use the lab CLI or the worker with `--draft`. The default depth with this companion is three. To override it, supply `--spec 1` through `--spec 7` on a direct launch.

```bash
b70-lab run muse15 --cards 5 --quality lossless --draft "$DRAFT" --prompt "Explain how a sundial works."
```

Run each hardware check in its own monitored user unit with the engine's Level Zero environment. The [prior comparison](2026-12-19-muse-glimmer-15-q4k.md) produces the teacher-forced inputs in `$OUT/rows` and sets the include array and library paths. Use its CPU build of ggml, put its `gguf-py` on `PYTHONPATH` and install NumPy in the test environment.

```bash
python3 -B arcane/tests/test_muse_glimmer_dflash_cpu.py -v
icpx -std=c++20 -fsycl -O2 -fsycl-targets=intel_gpu_bmg_g31 -fsycl-device-code-split=per_source \
  -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt \
  "${inc[@]}" arcane/tests/muse_glimmer_dflash.cpp -o "$OUT/probe"
args=(--model "$MODEL" --draft "$DRAFT" --card 5)
python3 -B arcane/tests/verify_muse_glimmer_dflash_probe.py "${args[@]}" \
  --probe "$OUT/probe" --rows "$OUT/rows" --output "$OUT/depths"
python3 -B arcane/tests/muse_glimmer_dflash_reference.py --model "$MODEL" --draft "$DRAFT" \
  --ggml-base "$GGML_LIB/libggml-base.so" "$OUT"/depths/{code,math,prose}.bin
python3 -B arcane/tests/verify_muse_glimmer_dflash.py "${args[@]}" --spec 3 --output "$OUT/abba"
python3 -B arcane/tests/verify_muse_glimmer_holdout.py "${args[@]}" --edges --output "$OUT/holdout"
python3 -B arcane/tests/verify_muse_glimmer_holdout.py "${args[@]}" --edges --spec 7 \
  --scalar-verify --output "$OUT/scalar"
```

The [benchmark](../arcane/tests/verify_muse_glimmer_dflash.py) enforces a mean decode improvement above 10%, no prompt with slower decoding and a maximum mean prompt-rate loss of 15%. The [extra output checks](../arcane/tests/verify_muse_glimmer_holdout.py) cover SQL, French, reasoning, seeded sampling, penalties, stops, poisoned stale window entries, rollback near the window shift and the last two available context slots. The linked binary contains 4,411 kernels in 56 images. The [corrected compiler audit](../data/2026-12-19-arcane-compiler-baseline.json) flags the same 19 kernels as before. The seven new DFlash-2 kernels have no reported spills and the build added no compiler warnings. The independent DeepSeek offload experiment in this binary was disabled.

## When to revisit

Test a different depth after changing the cost of multi-row verification or adding a predictor for acceptance. Check the same output IDs and stop boundaries after any change to history retention, prompt processing or card count.
