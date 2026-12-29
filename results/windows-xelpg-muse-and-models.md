# Windows Xe-LPG model qualification

29 December 2026 · AI-5090 · Intel Core Ultra 7 265K · 64 GiB installed · Windows 11 Pro 25H2 26200.7840 x64 · Intel Graphics Xe-LPG 8086:7d67, 64 CUs, driver 32.0.101.9261 · Intel oneAPI icx 2026.2.1 build 20261118

- models: opus=none kimi=none astra=none carbon=none codex=windows-integration+voice+serving+weights
- playbook: no-change(uses the existing per-shape qualification rule, no new hardware ceiling)
- Workloads — Muse Glimmer 1.5 INT4, Gemma 4 E4B and 12B Q8_0, Qwen2.5 0.5B, Qwen3 0.6B and 4B, LiquidAI LFM2-VL 1.6B

See the [worker measurements](../arcane/windows/worker-runs.csv), [paired projection measurements](../arcane/windows/muse-r2.csv), [native voice and installer results](windows-xelpg-voice-and-install.md) and [IKC demo](windows-xelpg-ikc-demo.md). These are local checks on one integrated GPU. No B70 host, release or website was changed.

## Method and builds

[check_worker.py](../arcane/windows/check_worker.py) launched one fresh process per trial with Windows and System32 on PATH, device 0, one slot, greedy sampling, `--mode lossless --kv f16` and no drafter. It checked the capability and ready messages, matched the submitted and evaluated prompt length, required `restored=0`, checked full ID sequences including the separate stop condition when present, and waited for BYE, EOF and exit zero. SHA-256 covers the ASCII decimal generated IDs joined by commas without spaces or a newline. EOS is recorded separately. No prefix from another trial was restored. The OS file cache and driver cache were left alone.

| CSV build | Source | Worker SHA-256 |
| --- | --- | --- |
| stock | initial pull `4eb4c04265`, original R2 policy | `08c7b5f6deb604c0257746945b8a0f167163b571c1f8b447afcc39a07b9d2a82` |
| matrix | same engine base with narrow fallback | `2185f589f7b93a9890a98def2461bb3ca2968e9155477276beaeafdd9fe0a2aa` |
| h1b | all worker units rebuilt on `2afd494a60`, Windows changes rebased as `16876d4127` | `6c05f9149aaacd3a70bf537ff6114405594682bd5d6d6356a117cf5fb4141a16` |

Use **h1b** for the rates below. Earlier runs overlapped compiler work in part and are included for parity. Load measures process spawn through READY. TTFT starts just before submitting F to the ready worker. Prefill uses the worker's FED time. Decode uses the timed steps after selection of the first token, including the final stop step if present. Rates are in tokens per second. Short capped runs test repeatability, not sustained generation or answer quality. The engine's GPU allocations, peak working set and peak page-file usage (process commit) overlap on this UMA system. Do not add them. The CSV retains exact peak bytes from GetProcessMemoryInfo just after generation.

## [#385](https://github.com/steveseguin/b70-optimization-lab/issues/385) · 32K Windows text runs

For each row, the pair shows fresh processes in order. The default worker prompt was “Write a short Python function that merges two sorted lists. Include a test.” Both Gemmas accepted 24 prompt tokens. The Qwens accepted 23. Each produced 32 tokens. This verifies **32,768 configured KV positions** at launch and a short generation. It does not test a full 32K prefill.

| Local GGUF | Load, s | TTFT, s | Prefill | Decode | GPU GiB | Peak WS / commit GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma 4 E4B Q8_0 | 7.61 / 3.77 | 0.92 / 0.53 | 26.16 / 44.97 | 7.41 / 7.48 | 6.60 | 11.63 / 6.94 |
| Gemma 4 12B Q8_0 | 23.61 / 11.10 | 1.56 / 1.55 | 15.42 / 15.48 | 3.12 / 3.00 | 22.36 | 34.35 / 22.67 |
| Qwen3 4B Q4_K_M | 5.01 / 2.23 | 1.00 / 0.65 | 22.97 / 35.26 | 9.80 / 10.28 | 6.88 | 9.38 / 7.12 |
| Qwen3 0.6B Q4_K_M | 1.27 / 0.81 | 0.11 / 0.11 | 212.75 / 215.15 | 52.49 / 52.52 | 3.89 | 4.46 / 4.16 |
| Qwen2.5 0.5B Instruct Q8_0 | 1.34 / 0.79 | 0.10 / 0.10 | 228.45 / 232.98 | 50.13 / 50.12 | 1.03 | 1.81 / 1.24 |

The working set and commit columns use the higher value across the two trials. Each pair returned identical prompt IDs and generated IDs. The matching full digests for all 54 trials including earlier builds are in the CSV. The extra Qwen2.5 interruption after one token returned `reason=cancelled` in both runs, then R, tokenization, Q and EOF succeeded.

### Reference checks

The two small Qwen checkpoints matched the [FP32 dequantized CPU reference with FP16 KV](../arcane/tests/check_xe_lpg.py) twice in separate h1b processes at context 512. Five prompts covered a single row, partial and multiple SIMD tiles, and chat. SHA-256 over the flattened comma-separated IDs including stop tokens was `09b1b9557652c23686d9341fb6a57ac3a92ac144f3430cf06ee6a8c953166086` for Qwen2.5 (73 IDs) and `e7e71a816a8f7675f7e2ee2a05b2447599be17475a39cc17b21631afc4ba6df9` for Qwen3 (80 IDs). These results apply only to the listed weights.

For an additional Gemma check, [the CLI chat fixture](../arcane/tests/check_xe_lpg_models.py) asked “What is 9 times 7? Answer with just the number.” in four fresh processes per model at context 512. The two existing flags `B70_XE_LPG_Q8_R4` and `B70_XE_LPG_FULL_TILES` were set together to 0, 1, 1, 0. Both the fallback and optimized routes produced 63 each time. These checks compare to the same GPU's generic path. The CLI sequences below include the stop ID.

| Model | IDs | SHA-256 |
| --- | --- | --- |
| E4B | `236825,236800,106` | `c6b7fa821fd486fedc115209623e88638f8eb9d456879a0b7c2b26467c5af9b1` |
| 12B | `100,45518,107,101,236825,236800,106` | `de959ff8e160fd690b61d66ab3c0c600e7ff0c75413f0621ab6f2531f40fcafd` |

The 12B raw CLI output has a thought marker before the answer. The configured GPU allocation rose from 4.88 to 6.60 GiB on E4B and from 12.02 to 22.36 GiB on 12B between context 512 and 32,768.

### Local text checkpoint identities

| GGUF | Bytes | SHA-256 |
| --- | ---: | --- |
| gemma-4-E4B-it-Q8_0 | 8192951456 | `a2232a649523c36bf530f1dc3614eb8c800645c4227390381c8b05d4d6eee05a` |
| gemma-4-12B-it-Q8_0 | 12669645728 | `11907658f28eb70cd300f4678198ad462a358e64b2a2eadea3326a3f93a99363` |
| Qwen3-4B-Q4_K_M | 2497281312 | `f6f851777709861056efcdad3af01da38b31223a3ba26e61a4f8bf3a2195813a` |
| Qwen3-0.6B-Q4_K_M | 396705472 | `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a` |
| qwen2.5-0.5b-instruct-q8_0 | 675710816 | `ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e` |
| Muse-Glimmer-1.5-30B-INT4-Q4_K | 15686273440 | `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91` |

## [#709](https://github.com/steveseguin/b70-optimization-lab/issues/709) · Muse projection timing

The input was the 15,686,273,440-byte uniform Q4_K file `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`. The [standalone probe](../arcane/windows/muse_probe.cpp) checked uniform headers and ran block 0 attention K, V, Q and output, FFN gate and down with deterministic FP32 activations. It tested 16, 17, 31, 32, 155 and 256 rows with the host compiler idle. It alternated initial order across four fresh processes, then ran 12 ABBA or BAAB blocks per process. The two short K/V projections used four queued launches per steady sample. All other samples used one. First-use timings are per shape in a fresh process and can include driver cache effects.

The probe checked 7,200 sampled output buffers, including first calls and both 32-word guards, against the first result for each shape. Both arm orders were exercised. All output words agreed. A pilot exposed a timer wrap. After checking system events and a short Qwen3 replay, the probe retained correctness checks even when timing was invalid. In the measured set, FFN down at 155 rows had one backwards event clock (223661829375 to 121186666). The entire matched block was excluded, leaving 47 blocks there and 48 elsewhere.

The CSV reports median first device ratios, median first wall times and steady device times in microseconds. The paired ratio is generic time divided by R2 time. It uses the mean log difference per block, equal weighting of process means, and a two-sided 95% Student t interval with three degrees of freedom. The acceptance floor for the lower bound was 0.99.

| Rows | K ratio [95% interval] | V ratio [95% interval] | Windows choice |
| ---: | ---: | ---: | --- |
| 16 | 0.690 [0.587, 0.810] | 0.697 [0.603, 0.806] | generic |
| 17 | 0.790 [0.666, 0.936] | 0.823 [0.711, 0.954] | generic |
| 31 | 1.361 [1.143, 1.621] | 1.339 [1.105, 1.622] | R2 |
| 32 | 0.935 [0.779, 1.122] | 0.960 [0.821, 1.121] | generic, inconclusive |
| 155 | 1.166 [1.092, 1.245] | 1.149 [1.090, 1.210] | R2 |
| 256 | 1.109 [1.097, 1.122] | 1.108 [1.102, 1.115] | R2 |

Only the Windows Xe-LPG Muse translation unit defines the selective guard. For R2 at N=256 and K=6656, the graph takes its existing generic SIMD path at M=16, 17 or 32. It preserves the original result for every other shape. Q and output at 17 rows had lower bounds of 0.974 and 0.976. These two wider projections remain unqualified at that width and their existing policy is unchanged. The Q6 head, decode kernels, lookup and draft defaults are unchanged.

Run after the standard Xe-LPG build from the repository root in an Intel x64 shell.

```powershell
.\arcane\windows\build_muse_probe.ps1
$b = 'arcane\build\windows-xe-lpg'
$m = 'C:\Models\Arcane\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf'
$env:ONEAPI_DEVICE_SELECTOR = 'level_zero:*'
foreach ($i in 0..3) {
    & "$b\muse_probe.exe" $m $i > "$b\sample-$i.csv"
    if ($LASTEXITCODE) { throw "probe $i failed" }
}
py -3 -B arcane/windows/summarize_muse.py "$b\sample-0.csv" "$b\sample-1.csv" "$b\sample-2.csv" "$b\sample-3.csv"
```

### Whole worker

[check_worker.py](../arcane/windows/check_worker.py) used a 512-token context for this isolated diagnostic. For each width it started four processes in the order `B70_XE_LPG_MUSE_TILES=0,1,1,0`. The generic arm disables the existing tiled path for every projection. The tiled arm includes the selective fallback. Both arms produced the same IDs at all four widths. Each shared prompt also matched the stock runs and earlier matrix where available.

| Input | Generated | Generic prefill | Tiled prefill | Tiled decode | Tiled TTFT, s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 12 | 6.338 / 6.372 | 7.870 / 8.114 | 3.467 / 3.361 | 2.034 / 1.973 |
| 17 | 12 | 5.590 / 5.561 | 6.256 / 6.234 | 3.907 / 3.919 | 2.718 / 2.728 |
| 32 | 12 | 6.431 / 6.432 | 8.476 / 8.446 | 3.653 / 3.476 | 3.776 / 3.789 |
| 159 | 24 | 6.281 / 6.339 | 8.521 / 8.524 | 3.841 / 3.872 | 18.660 / 18.654 |

The long prompt took 25.316 and 25.084 seconds to first token on generic SIMD. Its tiled prefill rate was 35% higher. The stock worker already reached 8.478 and 8.499 on this prompt. This comparison supports keeping the long-prompt route. It cannot establish a whole-model speed gain from changing only narrow K/V. Decode is outside this change. GPU allocations were 14.98 GiB, with a process peak working set of about 15.21 GiB and peak commit about 15.30 GiB.

The 16, 17 and 32 cases are raw prompt prefixes. The native chat template with low reasoning effort produced 159 rows for the last case. A 24-ID cutoff is insufficient to grade the code answer.

```powershell
$p = 'Write a function that merges two sorted lists of integers. Handle duplicates and empty inputs. Include tests. Use a single pass without sorting the entire joined list. Output only Python code.'
$run = 'arcane\build\muse-' + [guid]::NewGuid().ToString('N')
foreach ($n in 16,17,32) {
    py -3 -B arcane/windows/check_worker.py "$b\arcane.exe" $m "$run\p$n" --abba --ctx 512 --length $n --limit 12 --prompt $p
    if ($LASTEXITCODE) { throw "worker test failed" }
}
py -3 -B arcane/windows/check_worker.py "$b\arcane.exe" $m "$run\chat" --abba --ctx 512 --limit 24 --prompt 'Write a one-line Python function named square that returns its argument squared. Output only code.'
```

## [#417](https://github.com/steveseguin/b70-optimization-lab/issues/417) · Vision and Desktop

[LiquidAI LFM2-VL-1.6B](https://huggingface.co/LiquidAI/LFM2-VL-1.6B-GGUF/tree/6121de267003bb4d4f325fe10abdc735aee06747) was tested with its own paired files. Keep both files in the same directory for Desktop.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| LFM2-VL-1.6B-Q8_0.gguf | 1246252448 | `4c3b66c0a6bf25d5ef876edf118a96deebc15de04d58f4e280cdcfda708b7932` |
| mmproj-LFM2-VL-1.6B-F16.gguf | 830339008 | `b637bfa6060be2bc7503ec23ba48b407843d08c2ca83f52be206ea8563ccbae2` |

[check_gateway.py](../arcane/windows/check_gateway.py) launches the real Python server and `--serve --vision <projector> --ctx 4096 --kv f16 --mode lossless` worker. See the [commands](../arcane/windows/README.md#desktop-and-local-checks). The two h1b processes reported 2.36 GiB and `vision=1 cancel=0`. An image turn must respect that cancellation limitation. The chat completions API accepted 224 × 224 red and blue PPM data URLs. Each fresh image registered a distinct picture ID and 64 image tokens. A follow-up reused only the corresponding image. All four FED requests reported zero restored tokens with lengths 86, 108, 86 and 108. The test verified each response, reset conversation history between colors, and found no staged RGB file after requests.

The outputs were **Red, Red, Blue, Blue**, each followed by EOS 7. In order, IDs were `16185,16185,31466,31466`, SHA-256 `ec92d79e42925ae425202896e3b4f5db0b14ac02617168c125e5641d30d2c422`. These also match the earlier two fresh runs. The stock worker's text-only test used 1.25 GiB and advertised `vision=0`. Two attempts with a mismatched Gemma projector exited 2 before READY and identified the expected LiquidAI projector type.

Desktop at `10f454cbdbe1af8fe261e1a3734555cf595ac0a6` discovered the installed `ArcaneEngine` 0.1.0 Xe-LPG worker using its own Preferences class. The legacy worker kept its text-only status. Selecting the staged build in an in-memory profile detected its Xe-LPG metadata and Gemma and Muse vision flags. A flag confirms discovery only.

The separate Desktop `Smoke.exe` used a temporary profile, the staged h1b worker, and 32,768 positions. Two fresh `--local-chat-32k` tests on E4B answered 63. Two fresh `--local-vision-32k` tests on LFM2-VL detected the projector and returned Red then Blue for separate chats. All six turns passed the stored first-visible and prompt-token measurement checks. The UI test verifies visible answers, while the gateway test above verifies exact IDs. The two Desktop image sessions each took about 70 seconds from launch through both answers. Compilation or CPU tests ran concurrently, so these timings are indicative only. No user preferences or installed binaries changed.

## Scope and isolation

The [Xe-LPG allowlist](../arcane/src/engine.hpp) retains its restrictions on unsupported architectures and multiple cards. The [Muse graph](../arcane/src/models/muse_glimmer_graph.hpp) excludes IQ3_XXS on this GPU. This run did not load IQ3_XXS, Qwen3.5 or Qwen4-35B, change B70 kernels or enable a new architecture. The measured Qwen3-4B checkpoint came from [Unsloth](https://huggingface.co/unsloth/Qwen3-4B-GGUF/tree/22c9fc8a8c7700b76a1789366280a6a5a1ad1120). The other text weights were already present locally.

The [isolation test](../arcane/tests/check_xe_lpg_g31_isolation.py) compared the G31 `muse_tu.cpp` before and after the Windows change. Host preprocessing SHA-256 `cbb6de031073a2868b5ecd2c42bdf1aedae5b5205abff935dfff6826082ee1c2` and device bitcode SHA-256 `c07c6bc9050b764d3b1c842d966b90f46ace4471ae72f0bf747ff3c96ac16b86` matched. The no-allowlist kernel environment gate reported zero direct reads and zero mutable sites. The nine-unit G31 configuration was checked without a full link or physical B70 run. Linux engine source lists and launch parameters were unchanged.

The `8c06bbaacd` pull added offline profiles and Tier B changes. No engine, serving or voice sources used by the tested Windows targets changed across that rebase. Ninja's five worker and tokenizer object dependency lists had no Tier B entries. The IKC demonstration and CPU profiles were retested on the new revision.

The [CPU-only Muse dispatch suite](../arcane/tests/check_xe_lpg_muse_dispatch.py) accepted the local companion at depths 1–3 and rejected incompatible serving, KV and slot combinations. No live draft was used. During this test window the System and Application logs had no matching graphics resets, WHEA events or worker crashes. Checks at shutdown found no remaining engine, voice or loopback gateway processes.

Changed-document link and manifest checks passed. The full checker flagged 446 links in 19 unchanged documents on Windows and WSL using the same NTFS checkout. Here `core.symlinks=false` leaves tracked symlinks as small text files. A read-only walk of the Git tree resolved **all 446** through 11 mode-120000 symlinks, with zero missing targets. No archive files or Git settings changed. The repository hygiene checker flagged the existing size of CURRENT.md and reported no errors.
