# Windows Xe-LPG Gemma 4 prompt kernels

<!-- campaign-closeout -->

- models: dense Gemma 4 E4B and 12B Q8_0
- playbook: no-change(existing subgroup reuse, shape gating and ordered comparison patterns apply)

## Question and identity

Can the 64-CU integrated GPU in a Core Ultra 7 265K reuse activations across output rows without changing Gemma replies? On December 28, 2026 we compared the stock Windows SIMD16 path with two new Q8_0 kernels. The [machine details, GGUF sizes and original replies](measurements.json) identify the Windows host and reference runs. The stock worker came from the Xe-LPG build at `5a465f43cb`. Between that revision and the working base `7a77683d6b` the only Arcane source changes were two LTX headers outside this build.

## Outcome

Accepted the two-row and four-row kernels for [specific shapes](../../include/kernels/dpas/xe_lpg_gemma_policy.hpp) on the measured GPU. [Paired timings](README.md#automatic-gemma-4-q8_0-prefill-on-windows-xe-lpg) cover 37 and 327 input tokens at 32K capacity. The [short checks](gemma_check.json) cover a 21-token arithmetic request, a 34-token prose request with 64 generated tokens, the driver image audit and the G31 comparison. Both arithmetic pairs for each model produced the same IDs. Both prose replies matched their original 64 IDs. The signed Desktop 0.13.0 preview also returned 63 on E4B and identified separate red and blue images on 12B. The selectable local worker is separate from the shipped setup.

## What worked

[Host selection](../../include/runtime/xe_lpg_gemma_dispatch.hpp) checks device identity and model geometry once. [Each projection](../../src/models/gemma4_graph.hpp) checks the actual tensor layout and active mode. The [kernel](../../include/kernels/dpas/xe_lpg_gemma_tiles.hpp) shares activations across two or four output rows. It keeps each SIMD16 lane's pair of quantized values, FP32 arithmetic and reduction order. Each band visits four adjacent eight-token tiles for the same weights. The last tile masks invalid output stores and uses a valid input for every lane. No new scratch buffers or weight repacking are required.

The [GPU test](../test_xe_lpg_gemma_gpu.cpp) checked 17 shapes at 13 batch lengths, including 8, 9, 255 and 256. All 221 results matched the previous dispatcher bit for bit, with intact output guards. It also exercised the two disable switches, verification fallback, invalid pitches and expert counts. The [host policy assertions](../test_xe_lpg_gemma_policy.cpp) run in the Windows portability suite, including negative tests for other GPUs and graphs.

## What failed or remains uncertain

- The [pilot timings](gemma_screen.csv) showed no consistent single-token improvement. The existing decode kernels remain in use. The [final synthetic measurements](gemma_gpu.csv) include a near tie on a forced fused 30720 × 3840 matrix at eight tokens. Its tiled mean was about 1% slower in this run. The default 12B graph uses separate gate and up tensors. The synthetic run overlapped CPU compilation. Use the separate fresh-process study to assess application speed.
- The [offline audit](gemma_check.json) covers both new images. Each compiled for `arl-s` without matrix instructions. The rest of the worker still contains 214 matrix images for other paths. Only the tested paths are covered.
- G31 host preprocessing matched byte for byte after holding the pre-existing dense checkpoint build timestamp constant. Of 16 device modules, 14 had identical bitcode and two had identical SPIR-V despite differing intermediate bytes. Properties and symbols matched. The standalone post-link tool warned about unresolved `fmaf` on both inputs. The existing linked G31 build passed Windows startup and tokenizer checks. No physical B70 inference or speed measurement was made.
- The worker tests cover these two GGUFs with a 32K allocation. Full 32K histories, independent CPU parity and quality on other checkpoints remain untested. Prompt lookup and drafting were disabled.

## Evidence and patches

[Fresh measurements](gemma_tiles.json) and [replay harness](gemma_tiles.py) use the same prompts as [measure.py](measure.py). From the repository root in a Windows oneAPI x64 shell with both workers staged, set `$stock`, `$tiled`, `$e4b`, `$g12b`, the offline compiler path `$ocloc` and a new output path `$runs`. The first command checks the tracked data without model files. For a replay use the matching offline compiler, the iGPU, psutil and enough free system memory for one worker.

```powershell
$study = 'arcane/tests/xe_lpg_265k'
python -B "$study/gemma_tiles.py" check
python -B arcane/tests/check_xe_lpg_images.py $tiled --match 'gemma_xe1.*TileILi8ELi2ELi4E' --match 'gemma_xe1.*TileILi8ELi4ELi4E' --ocloc $ocloc --json (Join-Path (Split-Path $tiled) images.json)
python -B "$study/gemma_tiles.py" replay $stock $tiled $e4b $g12b $runs
```

The [original standalone pilot](gemma_screen.patch) restores `tile.hpp` and `probe.cpp` in an empty scratch directory using `git apply`. No production source is patched. Variant 0 is the previous kernel. The switch in the probe records each tuple of token count, row count and band size. Variants 1–8 tested prefill. Variants 9–12 tested decode. Each comparison checked every result before six alternating-order timing rounds. The pilot and the final GPU test are standalone programs. For either, take the flags before `/Fo` from the Xe-LPG CMake compile command for `other_models_tu.cpp`, add `-fsycl-device-code-split=per_kernel`, then the test source and a temporary `/Fe:` path. Put the staged DLL directory on PATH. Run the [G31 comparison tool](../check_xe_lpg_g31_isolation.py) with `other_models_tu.cpp` and the same compiler clock for both captures.

## When to revisit

Retest decode if the weight format or memory traffic changes. Benchmark other GPU identities, quantizations and wide slots separately before adding a new profile. Require independent B70 correctness and performance runs before changing any Xe2 dispatch.
