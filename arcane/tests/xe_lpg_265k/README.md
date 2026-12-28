# Windows Xe-LPG measurements on the Core Ultra 7 265K

[Machine and replies](measurements.json) · [Standalone probe](xe1_probe.cpp) · [Fresh worker harness](measure.py) · [GGUF shape census](../../../data/inference-results/kernel-coverage/README.md)

These results cover the 64-CU integrated GPU, PCI ID 8086:7d67, on a 64 GiB Windows host with two DIMMs. Keep the worker SHA-256 with each measurement. The released Desktop 0.13.0 setup includes the older 0.1.0 engine. These measurements use separately staged workers.

## Automatic Gemma 4 Q8_0 prefill on Windows Xe-LPG

[Evidence, build checks and replay instructions](gemma_tiles_closeout.md) · [GPU checks](gemma_gpu.csv) · [Xe2 comparison and Xe1 image audit](gemma_check.json)

The worker chooses a [profile](../../include/kernels/dpas/xe_lpg_gemma_policy.hpp) once when loading a Gemma graph. SYCL must identify an Xe-LPG device with PCI ID `8086:7d67` and 64 compute units. The graph must match the layer count, width and per-layer embedding configuration of E4B or 12B. The [dispatcher](../../include/runtime/xe_lpg_gemma_dispatch.hpp) selects the [kernel](../../include/kernels/dpas/xe_lpg_gemma_tiles.hpp) for 8–256 input tokens per batch on the listed raw Q8_0 matrix shapes and strides in lossless mode with one device, one slot and FP16 KV. It does not choose a model or change the context, verification, vision encoder or decode settings. Set `B70_XE_LPG_GEMMA_TILES=0` before starting the worker to compare with the old dispatch. The existing global `B70_XE_LPG_FULL_TILES=0` also disables this path.

Each SIMD16 subgroup uses a pair of input values for two or four output rows. Four adjacent eight-token tiles visit the same weights. The final tile masks writes past the end. The arithmetic preserves the original lane pairing, Q8_0 block order, FP32 MAC and reduction order. The initial layout screen found no consistent decode win. Single-token dispatch stays on the existing path.

### Fresh worker comparison

[All 16 runs](gemma_tiles.json) on the 265K used a new process per request in stock, tiled, tiled, stock order. Each request used a 32,768-token context, greedy sampling, no draft, no restored prompt and 32 output tokens. Each of the 512 output IDs matched the corresponding prefix of the [recorded worker replies](measurements.json). This is a regression check against stock. No claim of independent CPU parity or a fully populated 32K cache follows from these runs.

| Model and prompt | Prompt tok/s | First token in seconds | Decode tok/s | Feed to completion in seconds |
| --- | ---: | ---: | ---: | ---: |
| E4B, 37-token Python request | 25.87 → 45.14 | 1.430 → 0.820 | 7.86 → 7.85 | 5.376 → 4.770 |
| E4B, 327-token records | 40.48 → 66.40 | 8.079 → 4.925 | 7.17 → 7.18 | 12.402 → 9.242 |
| 12B, 37-token Python request | 10.18 → 19.12 | 3.636 → 1.936 | 3.21 → 3.19 | 13.280 → 11.643 |
| 12B, 327-token records | 10.90 → 18.49 | 29.994 → 17.689 | 3.00 → 2.99 | 40.319 → 28.064 |

Rates pool tokens over time for two runs per arm. Times are means from feeding token IDs, excluding loading and tokenization. Both pairs finished faster in every case. Decode varied in both directions. Worker startup depended on filesystem cache state. Peak process commit was about 7 GiB for E4B and 23 GiB for 12B in both arms.

## Optional Qwen4 prefill experiment

The [paired runs](schedules.json) use the two-shard UD-Q4_K_XL model. All 32 requests matched the same 64 greedy output IDs for their respective prompts. The initial screens used the pre-update staging graph. The combined test uses a fresh Windows base built after the upstream VRAM-cap change at `fb82d19022` and the [reconciled builder](https://github.com/steveseguin/b70-optimization-lab/commit/55c0863d3c). Compare within each group. Startup is separate and varies with filesystem cache state.

| Fresh input | Original → combined prompt tok/s | Original → combined decode tok/s | Feed to completion |
| --- | ---: | ---: | ---: |
| 342 tokens, record reader | 32.72 → 36.44 | 9.13 → 9.05 | 17.35 → 16.35 s |
| 50 tokens, Python | 32.65 → 35.06 | 9.62 → 9.78 | 8.08 → 7.87 s |

The combined path improved prefill by 11.36% and 7.40%. Both requests finished faster in both pairs. Decode differences changed sign. Treat these as a short prefill study on one iGPU. The new path remains opt-in and outside the production targets.

- F32 and BF16 projections submit all complete eight-row tiles together and run the original kernel on leftover rows. The 342-token prompt gained 7.06% from this change alone.
- At 64 or more input rows, grouping the raw Q4_K and Q5_K gate/up jobs by expert improved prefill by 3.48–3.98% across three orderings. Layout 3 keeps row pairs together. It had the best pooled prompt throughput in the screening run. Output slots and down/reduce arithmetic stay in their original order.
- A separate constant-dimension specialization regressed prefill and decode on the longer input. It is excluded.
- The 54 selected baseline images matched the earlier worker byte for byte. The combined study selected 59 images and compiled all of them offline for arl-s. None of these contained matrix instructions. The bundle still contains 215 inactive matrix images. Never assume the entire binary is suitable for other device paths.
- The baseline matched 95 reference IDs and five repeated IDs with 101 tokens restored. The schedule check included the same 95 reference IDs plus 48 control IDs at lengths 7/8/9, 63/64/65, 127/128/129 and 255/256/257. Both schedules also agreed on all 29 incremental predictions through 2,176 tokens. The serial CPU agreed on 28. At prefix 2,042 both GPU paths returned 248044 and the CPU returned 18, matching the previously recorded difference before sparse attention starts. Keep the CPU fixture intact. This test did not repeat the entire 32,760-token load.

### Why Qwen4 remains experimental

The [next-token scores](prefix_scores.csv) use the [fixed sparse-transition prompt](../xe_lpg_qwen4_sparse.json). After the first 2,042 tokens, the prompt stops inside a locker number. Each implementation has a clear preference.

| Implementation | Highest ID | Highest score | Second ID | Second score | Gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Serial CPU | 18 | 19.05071 | 16 | 10.98316 | 8.06755 |
| Windows Xe-LPG | 248044 | 13.50144 | 16 | 9.08562 | 4.41582 |

The CPU scored 248044 at 4.20180. Xe1 scored 18 at 6.62183. The same two leading Xe1 scores appeared with all three feed patterns. Each pattern used a fresh worker and zero restored tokens.

- `checkpoints` feeds successive differences between all 29 prefix lengths in the fixture.
- `single` starts with 2,042 tokens at once. `split` starts with 2,041 and then one more. Each then feeds successive differences up to the remaining positions listed in the CSV. Both returned 47 at the end of the question, with IDs 19, 22 and end-of-turn 248046.
- The differing prediction precedes sparse attention. The measurements rule out a close tie and a dependence on those feed boundaries. They do not isolate the first differing layer.

For this diagnostic, the [serial CPU oracle](../reference_xe_lpg_qwen4.py) read the two largest values from `llama_get_logits_ith(ctx,-1)` at each checkpoint. The private Windows worker copied one 248,320-element FP32 row from `rk.d_logits` after the full-vocabulary head and before the greedy reduction. Each side also recorded IDs 18 and 248044 for comparison. Neither diagnostic fed its prediction back into the fixed input. Run `python -B replay.py` to validate the records against the independent fixture and compare all overlapping checkpoints.

The diagnostic used the source tree after [Wave NC4](https://github.com/steveseguin/b70-optimization-lab/commit/5a465f43cb3a153e72170d5fae44a421e6ec723d) with both prefill switches on. All 59 selected device images matched the timed worker byte for byte. The host copies exclude this run from timing comparisons. The Windows G31 and Xe-LPG engines both linked and passed startup, hard-link and UTF-8 tokenizer checks. G31 inference still requires a physical B70.

| Diagnostic executable | SHA-256 |
| --- | --- |
| CPU | `36d145a1ba8d67412b2fde3b8dc3be84f2defe29c9e0b83e504a173f9a6afefb` |
| Xe-LPG with score copies | `26f2382a4591123c3976ad3c2da8e9adec82123b11bc542e3c9efbbee7a306fa` |
| Xe-LPG without score copies after NC4 | `ce41f52a8e1ccb88526c247b64b5ad386c09928d7bf7cec77df54b61b9baed7e` |

### Desktop checks

The [Desktop integration tests](https://github.com/steveseguin/arcane-desktop/blob/5887d765b054e71e982631767248284f4df95dba/tests/Smoke.cs) used the private combined worker with both options on and a 32,768-token allocation. These are individual local checks. First visible text includes the host response time after submission. Each reported lookup returned the expected value.

| Document case | Prompt tokens | Reused | First visible text | Completed |
| --- | ---: | ---: | ---: | ---: |
| 90 assignments, whole document | 2,009 | 0 | 66.28 s | 70.10 s |
| Same question, reviewed excerpt | 155 | 0 | 4.04 s | 6.81 s |
| 1,700 assignments, late record | 169 | 0 | 4.44 s | 7.43 s |
| Same file, early record | 216 | 0 | 5.53 s | 7.08 s |
| Unfiltered long prompt | 2,440 | 0 | 78.80 s | 79.26 s |
| First follow-up | 2,472 | 2,444 | 1.05 s | 1.61 s |
| Second follow-up | 2,501 | 2,477 | 0.82 s | 1.27 s |

The focused 90-record answer cited line 85. The larger file returned locker 47 at line 1,695 and 158 at line 38. Excerpt selection changes what the model reads. Review the selected text before sending, especially for comparisons and whole-document questions.

Stopping a streaming Qwen4 response released the worker. The replacement Gemma E4B worker answered correctly and unloaded. The separate Xe-LPG base worker passed Gemma E4B text, Gemma 12B red and blue image input, Muse arithmetic and per-turn measurement checks. A separate test loaded the signed 0.13.0 assembly with temporary preferences. It generated Gemma E4B and Qwen4 arithmetic replies and identified both test images with Gemma 12B at 32K. The published ML Bottleneck page read both text exports after the browser went offline. The SDK excluded image inputs from fresh text prefill estimates.

Use `--local-document`, `--local-context-32k` and `--local-handoff` on the Desktop smoke executable to repeat the Qwen4 checks.

### Reproduce the study

Use a fresh Windows Xe-LPG build directory and a new private output directory. Both switches default to zero. From this directory in the oneAPI shell run the following. The checker runs the control and combined schedules sequentially. To time the two paths independently, use `measure.py` with the same worker before and after setting the two switches. Repeat in reverse order with new output paths. Close the shell to discard the switches.

```powershell
python -B build_schedule.py --check
python -B build_schedule.py --build-dir $base --output-dir $new
python -B check_schedule.py "$new\arcane.exe" $model --check-prefixes
$env:B70_XE_LPG_QWEN4_FULL = "1"
$env:B70_XE_LPG_QWEN4_SORTED = "3"
python -B measure.py "$new\arcane.exe" $model long "$env:TEMP\qwen4-combined.json"
python -B replay.py
```

### Drafting

The pinned worker explicitly refuses DFlash, MTP and prompt lookup. The local Muse assistant is incompatible with Qwen4. An offline replay used [native prompt IDs](inputs.json) and real committed tokens with both lookup policies from [the Qwen4 replay tool](../../tools/replay_prompt_lookup.cpp). Across 186 anchors, bigrams produced 10 eligible proposals with 3 matched continuation tokens. Trigrams yielded 2 proposals and 1 matched token. Four-grams yielded one proposal and no matches. Draft caps 2, 3, 5 and 7 gave the same counts. These are overlapping opportunities, not measured speedups. No draft is enabled. On Linux build the replay tool with C++20 and pass its absolute executable path to `python3 -B replay.py --lookup PATH`.

## Short text with a 32K allocation

All twelve requests started fresh, greedy, one device, one slot, lossless FP16 KV and no draft. The two rate ranges use the code and prose prompts only. The estimated decode speed divides their 126 timed steps by their combined decode time. The last column is a third request that was excluded from the estimate.

| Local GGUF | Prompt tok/s | Decode tok/s | Estimate | Longer prompt and observed decode |
| --- | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B UD-Q4_K_XL | 31.44–33.21 | 9.53–9.55 | 9.54 | 342 tokens, 9.39 tok/s |
| Gemma 4 E4B Q8_0 | 24.69–25.61 | 6.18–6.36 | 6.27 | 327 tokens, 7.07 tok/s |
| Gemma 4 12B Q8_0 | 10.09–10.49 | 3.01–3.06 | 3.04 | 327 tokens, 2.74 tok/s |
| Muse Glimmer 1.5 INT4 Q4_K | 8.38–8.43 | 2.97–3.45 | 3.19 | 444 tokens, 3.35 tok/s |

The 32,768-token allocation controls capacity. These rates are for short prompts. [Long-context replay](../../../notes/windows-xe-lpg/2026-12-27-qwen4-32k.md) separately covers a 32,760-token request and the known CPU token difference. Input timing comes from the worker. First-token time starts immediately before feed, excluding load and tokenization. First visible text in Desktop can be later. Peak working set and commit are Windows process counters, not GPU allocations. The two local Gemma conversions have slightly different file sizes than the SDK catalog. The SDK refuses to treat these as the same conversion.

### Probe and replay

In a Windows VS x64 and oneAPI shell, from this directory with the Intel iGPU selected, use the following commands. The standalone build does not enter CMake. The Python runner requires psutil. Use new paths for every output. Leave enough free memory and commit for the worker. Run one process at a time.

```powershell
icx /EHsc -fsycl -O2 -fsycl-targets=spir64 -o "$env:TEMP\xe1_probe.exe" xe1_probe.cpp
& "$env:TEMP\xe1_probe.exe"
python -B measure.py $worker $model prose "$env:TEMP\prose.json"
python -B measure.py $worker $model code "$env:TEMP\code.json"
python -B measure.py $worker $model long "$env:TEMP\long.json"
```

The standalone probe validates each result and includes queue waits. Three processes each ran three warmups and 11 timed iterations per test. Across all 33 samples the medians were 75.77 GB/s for 128 MiB reads, 73.38 GB/s for 512 MiB reads, 1.927 TFLOP/s for FP32 and 3.735 TFLOP/s for FP16. The three 512 MiB run medians ranged from 58.17 to 75.74 GB/s. Contention on shared memory matters. The 36.04 GB SYCL limit and the host RAM share physical storage. Qwen4 has a 24.71 GB core payload and 11.52 GB host lookup table. At 32K the worker accounted for 25,016,797,296 bytes of device allocations, including 671,088,640 bytes of FP16 KV and 139,054,192 bytes of scratch. No additional 36 GB of dedicated memory is assumed.

From the ML Bottleneck checkout, run `node scripts/check-xe1.mjs ../b70-optimization-lab/arcane/tests/xe_lpg_265k/measurements.json` to check the SDK rates and medians against this capture.
