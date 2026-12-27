# Windows Xe-LPG on the 265K, December 27, 2026

<!-- campaign-closeout -->

- models: Codex for implementation and measurement, separate reviews of the routing, projection and graph experiments
- playbook: no-change(existing per-kernel isolation, staging and paired exact-token guidance applies)

## Question and identity

Can the Core Ultra 7 265K run the Qwen4-35B-A3B experts without XMX, and can it improve Muse INT4 while preserving the B70 path? Windows 11, Intel Graphics 8086:7d67 (64 compute units), driver 32.0.101.9261, oneAPI 2026.2.1. One GPU and slot, lossless, greedy, 512 context and F16 KV. The Desktop smoke checks have their own context and use the native worker protocol. Absolute paths, caches and local binaries stay outside version control.

## Outcome

The Windows Xe-LPG worker uses the two-row uniform Q4_K prompt kernel on verified matrices with 16–256 prompt rows. Set `B70_XE_LPG_MUSE_TILES=0` to restore the previous scheduling. Decode, verification, small prompts, other layouts and unverified matrices retain their previous dispatch.

The [paired projection runs](../../data/2026-12-27-xe1-muse-tiles.json) evaluated arithmetic, code and prose in fresh processes in control/candidate/candidate/control order. All 354 generated IDs per arm agreed. Mean prefill including the first token fell from 24.68 to 18.72 s. Mean process time fell from 51.01 to 44.33 s, including load and exit. Each of the six paired process times improved. These are local results for the publisher's uniform Q4_K checkpoint on 155–159 token prompts. They do not characterize mixed quants, long contexts, or other devices.

Qwen4 is experimental and remains outside the standard Xe-LPG worker. The [separate probe](../../data/2026-12-27-xe1-qwen4-probe.json) produced the same 64 greedy IDs over four short prompts as the serial FP32 CPU reference. Two fresh launches agreed. The first run took about 1.44–1.46 s per 15 decode steps after the initial token, with no drafting. This is a short diagnostic.

The [integrated Windows checks](../../data/2026-12-27-xe1-integration.json) cover Xe-LPG and G31 linking and startup, 288 exact projection comparisons, 153 small Qwen reference IDs and 17 CPU dispatch cases. Desktop b2e650a reported 739 passes including cancellation, recovery and model replacement. Its live Gemma E4B, Gemma 12B and Muse text checks answered 63. Gemma 12B identified red and blue. WSL passed 17 portability and 22 Qwen4 Wave 39?42 tests, 32 + 170 + 681 Muse Wave 2AJ?2AL checks, 377 loader checks and the CPU tokenizer smoke test.

## What worked

- [Pinned Qwen4 inputs and operators](../../data/2026-12-27-xe1-qwen4-ops.json) cover 24,719,106,144 bytes in the main shard and 11,520,258,240 bytes in the IQ4_NL embedding shard. The test mapped 160,003,584 rows of 72 bytes and sampled 2,067 reads. Raw Q4_K/Q5_K gate and up weights and Q5_K/Q6_K down weights used compile-time SIMD specializations. The 40-layer test compared all 1,600 routed expert IDs, weights and outputs. Projection, recurrent state, and GQA with empty and 503-token prefixes were checked separately.
- The private Qwen4 loader reads 23,991,738,368 bytes through a reusable 16 MiB staging buffer. Its measured peak working set was 24.92 GB versus 48.76 GB for the mapped load-only control. Load took 16.41 versus 32.69 s on those two launches. It still needs substantial system commit. The 24,294,183,536 bytes tracked on the GPU include 24,088,054,272 payload, 10,485,760 KV, 294,912 embedding state, 65,863,680 recurrent state and 129,484,912 scratch. Shared device memory and system RAM overlap on this GPU.
- [Muse projection trials](../../data/2026-12-27-xe1-muse-tile-shapes.json) use actual attention, gate, down and output weights. The two-row kernel reuses each weight across a band of four token tiles and retains the prefill dot product and reduction order even on a final one-token tail. Each of two layouts passed 258 bitwise comparisons, including guards. The tests also exercise one and four output rows.
- [Early Muse experiments](../../data/2026-12-27-xe1-muse-draft.json) separate prompt lookup from DFlash-2. Each assistant depth matched 6,465,536 target scores bit for bit over 32 positions. The test checked positions after each of 6, 8 and 12 rejections respectively. The draft increases tracked device allocation by 1,997,921,276 bytes. Use `--draft <matching-gguf> --spec 1`, `2` or `3` explicitly for single-shot Muse. Streaming and other drafter modes remain unavailable on this Xe-LPG path.

## Integrated Muse results

[Fresh-process runs](../../data/2026-12-27-xe1-muse-integrated.json) used worker 8c6e6c67ab. For each mode, the same three prompts ran once forward and once in reverse mode order. Every run started a new process with no prompt restoration. All 1,770 IDs matched. The rates below count decode steps after the first token, divided by aggregate decode time. Load and wall times are arithmetic means in seconds. Other host compilation overlapped part of the campaign. Treat small differences as inconclusive.

| Mode | Load (s) | Decode (tokens/s) | Process time (s) | Peak working set (GB) |
| --- | ---: | ---: | ---: | ---: |
| Plain | 9.26 | 3.78 | 47.03 | 31.99 |
| Prompt lookup 2 | 8.54 | 5.32 | 41.75 | 31.99 |
| DFlash-2 depth 1 | 9.88 | 5.79 | 42.37 | 35.88 |
| DFlash-2 depth 2 | 9.52 | 7.09 | 40.06 | 35.88 |
| DFlash-2 depth 3 | 9.44 | 7.27 | 39.74 | 35.88 |

Depths 2 and 3 gave similar wall times. Prompt lookup costs no assistant allocation. Timing depends on acceptance and answer length. These are local diagnostics, separate from any published benchmark.

## What failed or remains uncertain

- The earlier all-in-one worker reached unsupported grouped matrix kernels. The new [graph patch](../../arcane/tests/qwen4_xe1_probe.patch) is applied only to a pinned scratch copy. All 48 selected images were free of matrix instructions and compiled offline for arl-s. The executable still contains 214 unrelated matrix images, separated per kernel. An untested dispatch path needs its own offline gate.
- The [CPU comparison](../../arcane/tests/xe_lpg_qwen4_reference.json) preserves default llama.cpp CPU outputs alongside the serial FP32 results. Stock CPU quantizes activations and differed for code and arithmetic. The custom dequantized CPU path also produced a bad repeated sequence on the 13-token arithmetic input with full prompt batching. The underlying cause remains open. Single-token ingestion with FP32 inputs produced the correct sequence. Keep the failed comparison in the receipt. No GPU output was substituted for expected CPU IDs.
- The [417 MB Q6_K head experiment](../../data/2026-12-27-xe1-qwen4-head.json) was exact but 1, 2 and 4 rows per subgroup lost all five paired rounds each versus the existing 8-row projection. Keep the original kernel. The [mapped load control](qwen4-mapped-load-control.patch) is retained for inspection only. Its available physical memory briefly fell below 0.5 GB. Avoid repeating it on this host.
- Windows G31 preprocessing was identical for both changed translation units. CLI device bitcode matched. In Muse, two intermediate bytes differed. After splitting, symbols and properties matched. Fifteen device modules matched directly and the remaining ESIMD module produced identical 50,861,164-byte SPIR-V. The [comparison tool](../../arcane/tests/check_xe_lpg_g31_isolation.py) checks both levels. No physical B70 timing claim follows from these checks.

## Evidence and patches

Use a Windows oneAPI x64 developer shell in the primary lab checkout. Choose separate, unused build and results folders. The standalone tests require the generated Windows headers, Intel runtime and `ocloc`. Put the compiler directory holding `sycl-post-link` and `llvm-spirv` on PATH for the G31 check. The benchmark needs Python 3.12 and psutil. Set `$main`, `$target` and `$draft` to the first Qwen4 shard, the Muse INT4 GGUF and its matching DFlash-2 GGUF. The companion shard stays beside the first. Use the hashes in the receipts.

```powershell
$build = 'arcane/build/xe1-check'
$out = Join-Path $env:TEMP 'arcane-xe1-check'
$tests = 'arcane/tests'
& arcane/scripts/build_windows.ps1 -XeLpg -BuildDir $build -StageRuntime
& "$tests/build_xe_lpg_tests.ps1" -BuildDir $build -OutputDir $out
& "$out/test_xe_lpg_qwen4_expert.exe" $main --all
& "$out/test_xe_lpg_qwen4_ops.exe" $main
& "$out/test_xe_lpg_qwen4_q6_head.exe" $main 5 4
python -B "$tests/build_xe_lpg_qwen4_probe.py" --build-dir $build --output-dir $out
python -B "$tests/check_xe_lpg_images.py" "$out/q4probe.exe" --qwen4-probe --json "$out/arl.json"
if ($LASTEXITCODE) { throw 'Review device images before running' }
python -B "$tests/check_xe_lpg_qwen4.py" "$out/q4probe.exe" $main --log "$out/probe.log"
& "$out/test_xe_lpg_muse_tiles.exe" $target 1
& "$out/test_xe_lpg_muse_draft.exe" $target $draft
python -B "$tests/bench_xe_lpg_muse.py" "$build/arcane.exe" $target "$out/tiles" --control-set B70_XE_LPG_MUSE_TILES=0 --set B70_XE_LPG_MUSE_TILES=1
python -B "$tests/bench_xe_lpg_muse.py" "$build/arcane.exe" $target "$out/draft" --draft $draft --reference "$out/tiles/runs.jsonl" --arms control lookup2 draft1 draft2 draft3 draft3 draft2 draft1 lookup2 control
```

[Regenerate the independent CPU reference](../../arcane/tests/reference_xe_lpg_qwen4.py) from the listed pinned source archive in a temporary directory. Use `--stock` for the upstream CPU comparison or `--batch-diagnostic` to reproduce the failed control. For the first Muse layout, apply the [unbanded variant](muse-unbanded.patch) to a scratch copy of the standalone header only.

## When to revisit

Keep Qwen4 out of general dispatch until larger prompt and chat checks, memory headroom and all reachable image paths are established. Re-evaluate the head only with a change in memory traffic, arithmetic or compiler. Run matching correctness and performance checks on an idle physical B70 before promoting any change that could affect its execution. Do not interrupt another machine's work.
