# Windows Xe-LPG mixed Muse weights, Qwen4 and installer

29 December 2026 · AI-5090 · Intel Core Ultra 7 265K · 64 GiB installed · Windows 11 Pro 25H2 26200.7840 x64 · Intel Graphics Xe-LPG 8086:7d67, 64 CUs, driver 32.0.101.9261 · Intel oneAPI icx 2026.2.1 build 20261118

- models: opus=none kimi=none astra=none carbon=none codex=windows-realtime+voice+xe-lpg
- playbook: no-change(Windows-only dispatch of existing SIMD16 kernels, no B70 kernel tuning)

## Muse Glimmer 1.5 30B

The approved [Unsloth UD-IQ3_XXS file](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/blob/3fd47b689ebdc2e160b537717cae869a85e1811a/Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf) is 13,124,419,872 bytes. The downloaded SHA-256 matched the pinned publisher metadata, `918bf98a2073289dae48e07bfcd3de764140a68ae1fda41e472cc99328ad4de1`. This particular mixture has 731 tensors. There are 313 F32, 214 Q4_K, 16 Q5_K, 52 IQ3_XXS, 120 IQ3_S and 16 IQ2_S. The GSQ-RCO variant was not acquired or tested.

The old Muse metadata guard rejected all three I-quant matrix formats. The Windows dense switch also had no projection case for them. The [Windows dispatch](../arcane/windows/xe_lpg_muse.hpp) accepts only these three additional raw formats on the Windows Xe-LPG graph. It specializes the existing `iquant_detail::visit_block` unpacker and preserves the device lookup tables, SIMD16 lane assignment, FP32 FMA order and group reduction. Four prompt rows share each unpack. Decode and the last one to three rows use a one-row kernel. It leaves embeddings, Q4_K tiling, B70 permutations, Linux and general model admission alone.

[The probe](../arcane/windows/muse_iq_probe.cpp) used the first 19 real rows for each of five format and K combinations. K was 6,656 for IQ3_XXS and IQ2_S. IQ3_S used 4,096, 6,656 and 19,968. At each M from 1 through 9 it compared the output bits to CPU dequantization followed by ordered lane FMAs and a tree reduction, checking both guards and unused rows. Both fresh probe processes passed all 4,275 output comparisons each. All six selected kernels passed offline compilation for arl-s in the probe and the linked worker. None had matrix instructions. The linked worker contains 214 other images with matrix operations among 1,369 total. This check applies to the selected kernels.

[Warm projection measurements](../arcane/windows/muse-iq.csv) used the first 2,048 real weight rows of the same five shapes and FP32 activations, with three launches per sample and two samples. Every variant matched the output bits and guards. `fixed_rows=0` is the generic kernel. At M=1 the one-row specialization was 1.51–1.72× faster. At M=8 the four-row specialization was 1.74–2.40× faster. Four rows won for IQ3_XXS and IQ3_S. IQ2_S alone favored eight rows. The worker keeps just two variants per type.

### Full worker at 32K

[Eight fresh processes](../arcane/windows/muse-iq-runs.csv) used one GPU, one slot, `--mode lossless --kv f16`, greedy decoding without draft, 32,768 context and the same 159-token native chat prompt. Load and first-token time are separate. The request was “Write a one-line Python function named square that returns its argument squared. Output only code.” Each generation stopped at 24 tokens. These runs test speed and repeatability, not answer quality. The first four ran IQ3, INT4, INT4, IQ3 with the initial generic worker (`1f217f3ea8bcc978036399f6e796210ebaad57141548b0d2e97ba545ff719bb4`). The next four used the packaged worker, two per model.

| Worker and model | Load s | First token s | Prefill tokens/s | Decode tokens/s |
|---|---:|---:|---:|---:|
| Initial IQ3 | 8.27 / 10.87 | 122.99 / 123.62 | 1.293 / 1.286 | 0.761 / 0.762 |
| Tuned IQ3 | 9.80 / 4.96 | 68.46 / 68.25 | 2.322 / 2.330 | 1.077 / 1.091 |
| Initial INT4 | 13.72 / 6.09 | 19.66 / 19.68 | 8.088 / 8.080 | 3.524 / 3.380 |
| Packaged INT4 | 13.87 / 6.09 | 19.30 / 19.38 | 8.240 / 8.204 | 3.639 / 3.262 |

Averaging each pair, the two row specializations improved IQ3 prefill 1.80× and decode 1.42×. For speed on this machine use uniform INT4. At 32K it decoded 3.18× faster than tuned IQ3. The earlier 3.8–3.9 tokens/s came from a different context. The mixed model reduced reported GPU allocation from 15.38 GiB to 13.00 GiB. The CSV peak working set and peak commit are Windows process counters in bytes. They overlap with shared GPU memory. Decode rates count 23 steps after the first token.

SHA-256 of the comma-separated decimal prompt IDs was `4d8d4d0fa5abc47bcb55759f41157f752f2248f7866deef72b525a168ed49448`. All 24 generated IDs matched between processes and builds for each checkpoint. The output hashes were `c11eae0268f9a9a048efe3c62e9125f3df9e0abc9ad97d2cd04e0d362bdd9d9a` for UD-IQ3_XXS and `c796ccf972145d9a011c1056e74b423858dd50c6bce37563bc6fc0ab5777ca6e` for INT4. Different quantizations produced different answers.

## B70 isolation

The baseline used the same main checkout, compiler and G31 flags. The first guard changed an integer in the intermediate bitcode. The Windows code was moved to its own header. The intermediate still tracked the shared file's byte length even with identical host preprocessing and SPIR-V. LLVM's bitstream dump showed the integer shifted by twice the header size delta. The Windows include now explains why the size of this header matters. No binary was patched. Fresh [G31 capture and comparison](../arcane/tests/check_xe_lpg_g31_isolation.py) of `muse_tu.cpp` produced these byte-identical SHA-256 digests.

| File | Before and after |
|---|---|
| Compiler flags | `2559ccae61acda25fb08cb3b37707d68ed2f60076a03083a6b2c9deb3b97bd12` |
| Host preprocessing | `cbb6de031073a2868b5ecd2c42bdf1aedae5b5205abff935dfff6826082ee1c2` |
| Device bitcode | `c07c6bc9050b764d3b1c842d966b90f46ace4471ae72f0bf747ff3c96ac16b86` |

The kernel gate `env-check --no-allowlist` scanned 66 headers with zero environment or mutable-state sites. WSL host-only tests passed 170 Wave 2AK, 681 Wave 2AL and 267 Wave 2AM checks. No tests ran on either Linux B70 machine. This demonstrates compiler isolation for the affected translation unit only.

## Qwen4-35B-A3B

The [Windows build](../arcane/scripts/build_windows.ps1) and [CMake target](../arcane/CMakeLists.txt) omit `qwen4_tu.cpp` on Xe-LPG. The [standard engine](../arcane/src/engine.hpp) separately excludes `qwen4exp` and its MoE graph. A syntax-only check of the current TU with the actual Xe-LPG flags passed. I also compiled the current `qwen4_tu.cpp` for spir64 device code in a scratch directory with the Xe-LPG target's compiler flags, omitting Muse's R2 define. SYCL post-link emitted 47 `MoeGroupedXmxGemmKernel` symbols. Splitting out `MoeGroupedXmxGemmKernel<12,4,8>` and `<12,4,4>` and translating to SPIR-V exposed `SPV_KHR_cooperative_matrix` and opcodes 4456–4460 in both. Neither passes the Xe-LPG matrix-free check. Offline arl-s compilation of these individual diagnostic images returned IGC −11. Another attention image also returned −11, so that error alone does not identify the offending instruction. I did not submit any of these images to the GPU.

The [experimental expert path](../arcane/src/models/xe_lpg_qwen4_expert.hpp) selects raw Q4_K or Q5_K gate/up and Q5_K or Q6_K down at compile time. It cannot cover IQ3_S or XeBit4. The [builder](../arcane/tests/build_xe_lpg_qwen4_probe.py) pins an earlier LF-normalized Qwen4 graph, `99830c85fe2199126981c1aa1f34e9424403864f3883f892c94ef0618df05476`. The reviewed graph was `0acee15a5332458b5f7e1fb0da9e20174120c53b72872a7fd2b57cb00a9fa65b`. Reapplying those patches without reviewing the new graph would bypass the guard. The [265K study](../arcane/tests/xe_lpg_265k/README.md) still records a large CPU/GPU prediction disagreement at the 2,042-token boundary. A 32K allocation and deterministic short answers cannot resolve that disagreement.

Two fresh runs of the [private chat check](../arcane/tests/check_xe_lpg_qwen4_chat.py) used a scratch copy of the archived 32K worker `96c75a53db22a21c55ad46d5a10bfcc481db22750495f93042e54d172b10688e`. The check verified both UD-Q4_K_XL shard hashes against its oracle. All 54 selected per-kernel images passed arl-s offline compilation. The binary also contains unused matrix images. Selection is essential. Its narrow CLI fixes lossless mode and reported `mode=lossless kv=f16 slots=1 spec=none ctx=32768`.

Each process passed seven chat templates, 11 original cases with 95 reference IDs and five repeated IDs with 101 tokens restored. Both returned `@@BYE` and identical SHA-256 `e14fa0a1122895d988bc816a6b902795829070673ee925c8699e30021a6c24c4` over all 100 comma-separated token and EOS IDs. The four 16-token cases per process measured 9.59–9.90 decode tokens/s counting 15 steps after the first token. Load took 21.68 and 16.40 s at 23.30 GiB reported device use. The system had only 2.28 and 2.18 GiB commit headroom at the last load samples and fell to about 1.3 GiB during one run. These are short oracle replays on the archived worker. The installer leaves Qwen4 unavailable.

## Local installer

The x64 oneAPI shell built the worker with `arcane/scripts/build_windows.ps1 -XeLpg -BuildDir arcane\build\windows-realtime -StageRuntime -Jobs 4 -LinkJobs 4`. The staged package used seven Intel runtime DLLs. Provenance reported Xe-LPG and `spir64` and matched `arcane.exe` SHA-256 `629c7706b46bfc6926ea2ad14aea691f46337b4f7117eef9649a6cb5bb4de1bf`. The [Muse dispatch checks](../arcane/tests/check_xe_lpg_muse_dispatch.py) passed 17 CPU checks including the depth 1–3 preflight and incompatible combinations. No live drafter was used.

[Studio gateway](../arcane/windows/check_gateway.py) passed with two fresh 32K Qwen2.5-0.5B Q8_0 workers, the MSVC voice binary and the Social Stream browser origin. Both passed CORS and private network preflight, speech synthesis, HTTP transcription, paced and accelerated streaming, realtime follow-ups and shutdown. The same 4.55 s utterance produced identical PCM with SHA-256 `ca3a90be1de91e83d86b0d1d33ec9bd570ed272678499ad3a6af62868a379bf3`. Kokoro used 0.118 / 0.129× real time and Whisper 0.049 / 0.043×. Manual cancel took 0.56 / 0.63 ms. Injected speech cancellation took 2.41 / 3.03 ms. Zero deltas arrived after cancellation. The completed two-token control matched (`22324b4608e62edff0cb6589970172dac0211de1e1d1099444f01edad4fe826d`). Interrupted answers matched over 22 and 19 shared tokens. As a separate check, both fresh Qwen3-0.6B 32K workers reproduced the input hashes, transcripts, opening clauses and complete output IDs from all six [paced realtime turns](windows-xelpg-realtime.md). First audio was 1,189.9 ms p50 on this replay. The two spoken interruptions took 2.84 and 2.96 ms and both had zero stale packets.

The [installer](../arcane/windows/installer/build.ps1) and [isolated smoke test](../arcane/windows/installer/test.ps1) both ran with `-Target xe-lpg -Version 2.9.0`. The smoke test builds the same payload with a disposable destination and registry key. Clean-PATH help and tokenization passed with spaces and Unicode in `weights café 東京\petit modèle.gguf`. Installation, upgrade, user PATH preservation, preferences, uninstall and offline update selection passed. The installed engine was left alone. The voice service and its weights remain separate.

Local unsigned `arcane\build\installers\Arcane-Setup-x64-xe-lpg-2.9.0.exe` SHA-256 was `a61b19dce952ba26be2360df162a2baec4d3dae920e4a5bb0ec32cabb05340ab`. There was no public release or tag. After the smoke test there was no setup sandbox, registered smoke state or running voice, gateway or engine process. The Windows System and Application logs showed no display reset or Arcane crash in the test window.
