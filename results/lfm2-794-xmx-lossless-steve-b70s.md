# Wave #794 v4: LFM2/LFM2.5/LFM3 Lossless Gating & Opt-In 3P-BF16 XMX (`steve-b70s`)

- **Wave:** `b70-issue794-lfm2-lfm3-xmx-lossless` (Issue `#794`, revision `v4`, oracle commit `613ee01cde`)
- **Host / GPU:** `steve-b70s`, Intel Arc Pro B70 (BMG-G31, card 0, 32,656 MiB)
- **Policy (Option A):** `B70_LFM3_LOSSLESS_XMX3P` defaults to **`false`** — `QualityMode::Lossless` stays strictly on canonical `SerialFp32` GEMV (`10/10` exact vs `BASE_XMX0`). Opt-in `B70_LFM3_LOSSLESS_XMX3P=1` enables 3P-BF16 XMX for `Q8_0`/`Q8_0_P` prefill (`M >= 8, N > 512, !(K <= 512 && N <= 2048), 16B X, 4B Y, !drafter`; `Q8_0_P` additionally requires `M % 8 in {0,5,6,7}` and `16B W`; `Q8_0` requires `2B W`) so every admitted shape maps strictly to `GemvMRKernel` under production `SerialFp32`, including bias-free `tot + 0.0f` epilogue.
- **Binary SHA-256:** `0cd792b3ff08956ea7cd00cadeb1764adbd17661849f8c8b013d068994856816` (baseline `97bc6cbf90d46d317c81b97cb7c19046b8a291d0519b9dcf5d21a5a31d7ef659`; standalone GPU `5fec9fbd1424d2c45e988ddb8c962f18be29fc9994f463ad0ebaadf75a5ba06b`; 1-TU `lfm3_tu.o` rebuild `-O2`, dual-installed)
- **`.ze_info`:** `(75, 6583, 19, 17, 42)` → **`(76, 6590, 19, 17, 42)`** (`+1` image, `+7` kernels, `+0` spills, `+0` private, `+0` thread_buffer; `VALUE_DIFFS=0` across all 42 pre-existing resource kernels)
- **Kernel health (`dmesg`):** `4223 → 4223` (`DIFF=0`, byte-identical); pre-existing `er_re`: `17 → 17` (`NEW=0`; `11` Engine reset + `5` CAT error + `1` Timedout job); word-boundary `broad_fault_re`: `808 → 808` (`NEW=0`; `394` empty GT headers, `394` fault responses, `11` engine resets, `5` CAT errors, `1` timeout, `3` coredump lines)
- **Models:** `opus=impl kimi=k3.1-pro-kernel+k3.2-flash-bench+k3.2-flash-audit-v4 astra=xhigh-audit-v1+v2+v3+v4 carbon=pro-audit-v1+v2+v3`
- **Playbook:** `no-change(existing 3P-BF16 Lossless, .ze_info, and host-cache verification procedures apply)`

## `.ze_info` Added Kernels (All `0/0/0/0/False`)

`arcane_zeinfo.py --baseline` keys on `(name, image_index)` and shifted 4 pre-existing resource kernels (and 1,023 total embedded `.ze_info` kernel entries) by `+1` because device image `53` was inserted. By kernel name, all 42 pre-existing resource kernels have `VALUE_DIFFS=0`. `Lfm3Q8PredicatedFallbackKernel` uses direct L1-cached scale reads (zero subgroup shuffle/broadcast builtins), `sycl::half`-free `f16_bits_to_f32_no_fp16` (subnormals scale via exact `2^-24` FP32 multiply), and bias-free `tot + 0.0f` epilogue matching `GemvMRKernel`; `Lfm3Q8Xmx3pKernel` retains shared `f16_bits_to_f32` in its own device image.

| Kernel | `image_index` | `spill` | `private` | `scratch` | `thread_buffer` |
|---|---:|---:|---:|---:|:---:|
| `_ZTSN3b704lfm312xmx_lossless17Lfm3Q8Xmx3pKernelILj1008ELi1ELi8EEE` | 53 | 0 | 0 | 0 | False |
| `_ZTSN3b704lfm312xmx_lossless17Lfm3Q8Xmx3pKernelILj1008ELi2ELi8EEE` | 53 | 0 | 0 | 0 | False |
| `_ZTSN3b704lfm312xmx_lossless17Lfm3Q8Xmx3pKernelILj8ELi1ELi8EEE` | 53 | 0 | 0 | 0 | False |
| `_ZTSN3b704lfm312xmx_lossless17Lfm3Q8Xmx3pKernelILj8ELi2ELi8EEE` | 53 | 0 | 0 | 0 | False |
| `_ZTSN3b704lfm312xmx_lossless21Lfm3Split3pBf16KernelE` | 56 | 0 | 0 | 0 | False |
| `_ZTSN3b704lfm312xmx_lossless30Lfm3Q8PredicatedFallbackKernelILj1008EEE` | 56 | 0 | 0 | 0 | False |
| `_ZTSN3b704lfm312xmx_lossless30Lfm3Q8PredicatedFallbackKernelILj8EEE` | 56 | 0 | 0 | 0 | False |

## Standalone BMG-G31 GPU v4 Microbenchmark

- **`.ze_info`:** `(3, 9, 0, 0, 0)` (`0` spills, `0` private, `0` thread_buffer)
- **FP64 `rel_l2` range:** **`7.408e-08` – `3.593e-07`** (`n=29`, tolerance `< 1e-6`, 4 significant digits / 3 decimal places; `max_cell_rel` up to `2.438e-02`)
- **Safety & parity checks:** 18 isolated per-case `d_unsafe` boundary checks (9 `Q8_0_P` + 9 `Q8_0` on `N=2064, K=64, M=8`), 3 conservative negative launch controls (`N=512`, `Q8_0_P M=33`, 4B-only aligned `X`), **Astra v3 P1-1 signed-zero epilogue parity** (`d_unsafe=1`, `got_bits=0x00000000`, `ref_bits=0x00000000`, `bad=0`), and combined fallback matrix (`N=528, K=576, M=8`) verified against a CPU mirror of `GemvMRKernel` (butterfly reduction, `+0.0f` epilogue, NaN class match; does not execute production `GemvMRKernel` directly on GPU). Includes `4*2^126*2*0.125==2^126` (finite) and `(2^24, 1, -2^24)==1.0f` proofs.

| Type | `M` | XMX-3P (ms) | Fallback Kernel (ms) | GB/s | TF/s | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `Q8_0_P` | 64 | 0.112225 | 0.713980 | 49.05 | 4.78 | **6.36×** |
| `Q8_0_P` | 256 | 0.276742 | 2.522595 | 31.26 | 7.76 | **9.12×** |
| `Q8_0_P` | 512 | 0.439342 | 3.683120 | 29.24 | 9.78 | **8.38×** |
| `Q8_0` | 64 | 0.117668 | 0.875253 | 46.78 | 4.56 | **7.44×** |
| `Q8_0` | 256 | 0.381121 | 3.463170 | 22.70 | 5.63 | **9.09×** |
| `Q8_0` | 512 | 0.796754 | 6.964312 | 16.12 | 5.39 | **8.74×** |

## Live Card-0 Cold-Prompt Lossless A/B/B/A (`mode=lossless, kv=f16, B70_HOST_CACHE=0`)

8-slot palindromic **A/B/B/A** (`16` batched sessions, `2` fresh servers per arm per model). **Zero repeated prompt warmups:** each session ran one distinct 8-token queue warmup (`[1..8]`, `max_gen=1`, `do_reset=True`), then measured each prompt cold. Both **prefill** (`prefill_ms`) and **full-turn** (`wall_turn_ms`) speedups vs `BASE_XMX0` are reported. `first_diff` is 0-based into `full_sequence = [next_tok] + gen_tokens[1:]`. All non-exact rows (both `NEW_XMX3P` and `BASE_XMX1`) are marked `(diag)`.

| Model | Prompt | Arm Role (`arm`) | Prefill (ms) | Full-Turn (ms) | Prefill Spd | Full-Turn Spd | `next_tok` | `first_diff` | Exact |
|---|---|---|---:|---:|---:|---:|---:|---:|:---:|
| `LFM2.5-2.6B-Q8_0.gguf` | `M64` | `BASE_XMX0` (`BASE_XMX0`) | 68.38 | 536.87 | 1.000× | 1.000× | 22 | none | YES |
| `LFM2.5-2.6B-Q8_0.gguf` | `M64` | `BASE_XMX1` (`BASE_XMX1`) | 37.52 | 493.66 | 1.823× | 1.088× | 22 | none | YES |
| `LFM2.5-2.6B-Q8_0.gguf` | `M64` | `NEW_DEFAULT` (`NEW_XMX0`) | 67.20 | 524.11 | 1.018× | 1.024× | 22 | none | YES |
| `LFM2.5-2.6B-Q8_0.gguf` | `M64` | `NEW_XMX3P` (`NEW_XMX1`) | 44.50 | 501.63 | 1.537× | 1.070× | 22 | none | YES |
| `LFM2.5-2.6B-Q8_0.gguf` | `M256` | `BASE_XMX0` (`BASE_XMX0`) | 271.80 | 684.89 | 1.000× | 1.000× | 1951 | none | YES |
| `LFM2.5-2.6B-Q8_0.gguf` | `M256` | `BASE_XMX1` (`BASE_XMX1`) | 56.23 | 468.69 | 4.833× | 1.461× | 1951 | none | YES |
| `LFM2.5-2.6B-Q8_0.gguf` | `M256` | `NEW_DEFAULT` (`NEW_XMX0`) | 272.32 | 686.86 | 0.998× | 0.997× | 1951 | none | YES |
| `LFM2.5-2.6B-Q8_0.gguf` | `M256` | `NEW_XMX3P` (`NEW_XMX1`) | 134.93 | 550.48 | 2.014× | 1.244× | 1951 | none | YES |
| `LFM2.5-2.6B-Q8_0.gguf` | `M1024` | `BASE_XMX0` (`BASE_XMX0`) | 1116.97 | 1541.89 | 1.000× | 1.000× | 4679 | none | YES |
| `LFM2.5-2.6B-Q8_0.gguf` | `M1024` | `BASE_XMX1` (`BASE_XMX1`) | 237.38 | 664.27 | 4.705× | 2.321× | 4679 | none | YES |
| `LFM2.5-2.6B-Q8_0.gguf` | `M1024` | `NEW_DEFAULT` (`NEW_XMX0`) | 1118.82 | 1544.70 | 0.998× | 0.998× | 4679 | none | YES |
| `LFM2.5-2.6B-Q8_0.gguf` | `M1024` | `NEW_XMX3P` (`NEW_XMX1`) | 575.01 | 1003.46 | 1.943× | 1.537× | 4679 | none | YES |
| `LFM2.5-2.6B-Q8_0.gguf` | `M2048` | `BASE_XMX0` (`BASE_XMX0`) | 2283.08 | 2725.07 | 1.000× | 1.000× | 24 | none | YES |
| `LFM2.5-2.6B-Q8_0.gguf` | `M2048` | `BASE_XMX1` (`BASE_XMX1`) | 525.11 | 969.77 | 4.348× | 2.810× | 24 | none | YES |
| `LFM2.5-2.6B-Q8_0.gguf` | `M2048` | `NEW_DEFAULT` (`NEW_XMX0`) | 2285.12 | 2727.61 | 0.999× | 0.999× | 24 | none | YES |
| `LFM2.5-2.6B-Q8_0.gguf` | `M2048` | `NEW_XMX3P` (`NEW_XMX1`) | 1205.22 | 1650.25 | 1.894× | 1.651× | 24 | none | YES |
| `LFM2.5-2.6B-Q8_0.gguf` | `M512_stress` | `BASE_XMX0` (`BASE_XMX0`) | 551.02 | 969.90 | 1.000× | 1.000× | 547 | none | YES |
| `LFM2.5-2.6B-Q8_0.gguf` | `M512_stress` | `BASE_XMX1` (`BASE_XMX1`) | 112.02 | 530.92 | 4.919× | 1.827× | 547 | none | YES |
| `LFM2.5-2.6B-Q8_0.gguf` | `M512_stress` | `NEW_DEFAULT` (`NEW_XMX0`) | 552.02 | 971.55 | 0.998× | 0.998× | 547 | none | YES |
| `LFM2.5-2.6B-Q8_0.gguf` | `M512_stress` | `NEW_XMX3P` (`NEW_XMX1`) | 277.69 | 699.47 | 1.984× | 1.387× | 547 | none | YES |
| `LFM2.5-24B-A2B-Q8_0.gguf` | `M64` | `BASE_XMX0` (`BASE_XMX0`) | 122.47 | 576.25 | 1.000× | 1.000× | 22 | none | YES |
| `LFM2.5-24B-A2B-Q8_0.gguf` | `M64` | `BASE_XMX1` (`BASE_XMX1`) (diag) | 120.11 | 571.74 | 1.020× | 1.008× | 22 | 22 | no |
| `LFM2.5-24B-A2B-Q8_0.gguf` | `M64` | `NEW_DEFAULT` (`NEW_XMX0`) | 122.71 | 576.46 | 0.998× | 1.000× | 22 | none | YES |
| `LFM2.5-24B-A2B-Q8_0.gguf` | `M64` | `NEW_XMX3P` (`NEW_XMX1`) | 117.60 | 574.37 | 1.041× | 1.003× | 22 | none | YES |
| `LFM2.5-24B-A2B-Q8_0.gguf` | `M256` | `BASE_XMX0` (`BASE_XMX0`) | 412.30 | 818.82 | 1.000× | 1.000× | 59361 | none | YES |
| `LFM2.5-24B-A2B-Q8_0.gguf` | `M256` | `BASE_XMX1` (`BASE_XMX1`) (diag) | 350.93 | 757.09 | 1.175× | 1.082× | 59361 | 30 | no |
| `LFM2.5-24B-A2B-Q8_0.gguf` | `M256` | `NEW_DEFAULT` (`NEW_XMX0`) | 413.23 | 819.77 | 0.998× | 0.999× | 59361 | none | YES |
| `LFM2.5-24B-A2B-Q8_0.gguf` | `M256` | `NEW_XMX3P` (`NEW_XMX1`) | 389.58 | 796.33 | 1.058× | 1.028× | 59361 | none | YES |
| `LFM2.5-24B-A2B-Q8_0.gguf` | `M1024` | `BASE_XMX0` (`BASE_XMX0`) | 1664.87 | 2085.35 | 1.000× | 1.000× | 4679 | none | YES |
| `LFM2.5-24B-A2B-Q8_0.gguf` | `M1024` | `BASE_XMX1` (`BASE_XMX1`) | 1412.62 | 1833.07 | 1.179× | 1.138× | 4679 | none | YES |
| `LFM2.5-24B-A2B-Q8_0.gguf` | `M1024` | `NEW_DEFAULT` (`NEW_XMX0`) | 1668.01 | 2088.53 | 0.998× | 0.998× | 4679 | none | YES |
| `LFM2.5-24B-A2B-Q8_0.gguf` | `M1024` | `NEW_XMX3P` (`NEW_XMX1`) | 1571.11 | 1991.95 | 1.060× | 1.047× | 4679 | none | YES |
| `LFM2.5-24B-A2B-Q8_0.gguf` | `M2048` | `BASE_XMX0` (`BASE_XMX0`) | 3367.58 | 3810.39 | 1.000× | 1.000× | 24 | none | YES |
| `LFM2.5-24B-A2B-Q8_0.gguf` | `M2048` | `BASE_XMX1` (`BASE_XMX1`) | 2872.59 | 3315.39 | 1.172× | 1.149× | 24 | none | YES |
| `LFM2.5-24B-A2B-Q8_0.gguf` | `M2048` | `NEW_DEFAULT` (`NEW_XMX0`) | 3367.94 | 3811.55 | 1.000× | 1.000× | 24 | none | YES |
| `LFM2.5-24B-A2B-Q8_0.gguf` | `M2048` | `NEW_XMX3P` (`NEW_XMX1`) | 3186.54 | 3630.14 | 1.057× | 1.050× | 24 | none | YES |
| `LFM2.5-24B-A2B-Q8_0.gguf` | `M512_stress` | `BASE_XMX0` (`BASE_XMX0`) | 812.47 | 1224.20 | 1.000× | 1.000× | 547 | none | YES |
| `LFM2.5-24B-A2B-Q8_0.gguf` | `M512_stress` | `BASE_XMX1` (`BASE_XMX1`) (diag) | 690.21 | 1102.32 | 1.177× | 1.111× | 430 | 0 | no |
| `LFM2.5-24B-A2B-Q8_0.gguf` | `M512_stress` | `NEW_DEFAULT` (`NEW_XMX0`) | 812.31 | 1224.24 | 1.000× | 1.000× | 547 | none | YES |
| `LFM2.5-24B-A2B-Q8_0.gguf` | `M512_stress` | `NEW_XMX3P` (`NEW_XMX1`) (diag) | 769.08 | 1181.67 | 1.056× | 1.036× | 430 | 0 | no |

- **`NEW_DEFAULT` (`B70_LFM3_LOSSLESS_XMX3P=0`) vs `BASE_XMX0`:** **`10/10` exact**, prefill `0.998×–1.018×`, full-turn `0.997×–1.024×`.
- **Opt-in `NEW_XMX3P` (`B70_LFM3_LOSSLESS_XMX3P=1`):** dense `2.6B` **`5/5` exact** (prefill `1.537×–2.014×`, full-turn `1.070×–1.651×`); MoE `24B` **`4/5` `next_tok`**, **`4/5` full-64** (prefill `1.041×–1.060×`, full-turn `1.003×–1.050×`, diagnostic on non-exact rows).

## Balanced Parity & Latency Check (6-Slot Cold-Prompt A/B/B/A/B/A, `3` Fresh Servers/Arm)

| KV | Model | `M` | Base mean (med) `[samples]` | New mean (med) `[samples]` | Ratio (N/B) | Exact | `first_diff` |
|---|---|---:|---|---|---:|:---:|---:|
| `q8_0` | `LFM2.5-2.6B-Q8_0.gguf` | 256 | 65.31 (64.08) `[69.38, 64.08, 62.48]` | 63.91 (63.21) `[63.21, 65.51, 63.01]` | 0.979 | YES | none |
| `q8_0` | `LFM2.5-2.6B-Q8_0.gguf` | 1024 | 213.91 (213.91) `[214.16, 213.91, 213.65]` | 214.01 (214.04) `[214.04, 214.13, 213.86]` | 1.000 | YES | none |
| `q8_0` | `LFM2.5-24B-A2B-Q8_0.gguf` | 256 | 87.27 (88.25) `[84.51, 88.25, 89.04]` | 85.73 (84.62) `[88.26, 84.32, 84.62]` | 0.982 | YES | none |
| `q8_0` | `LFM2.5-24B-A2B-Q8_0.gguf` | 1024 | 299.32 (299.22) `[299.22, 299.10, 299.65]` | 299.43 (299.28) `[299.21, 299.28, 299.80]` | 1.000 | YES | none |
| `f16` | `LFM2.5-2.6B-Q8_0.gguf` | 256 | 65.22 (66.48) `[66.48, 62.24, 66.94]` | 64.48 (65.55) `[62.28, 65.62, 65.55]` | 0.989 | YES | none |
| `f16` | `LFM2.5-2.6B-Q8_0.gguf` | 1024 | 212.81 (212.81) `[212.81, 212.81, 212.82]` | 212.73 (212.71) `[212.87, 212.61, 212.71]` | 1.000 | YES | none |
| `f16` | `LFM2.5-24B-A2B-Q8_0.gguf` | 256 | 87.48 (85.82) `[85.50, 91.11, 85.82]` | 88.35 (89.18) `[85.86, 89.18, 90.00]` | 1.010 | YES | none |
| `f16` | `LFM2.5-24B-A2B-Q8_0.gguf` | 1024 | 297.57 (297.57) `[297.24, 297.57, 297.89]` | 297.67 (297.76) `[297.76, 297.76, 297.48]` | 1.000 | YES | none |

## Host Prefix Cache (`#817` Real `<think></think>\n` Tail & `hc_key()` Isolation, `B70_HOST_CACHE_MB=1024`)

- **Rolling prompt metadata:** `prompt_kind=rolling_chat_think_tail`, `think_tail_len=3`, `think_tail_ids=[124901, 124902, 207]`, `lengths=[276, 376, 458]`, `expected_prefixes=[273, 373]`.
- **`hc_key()` encoding:** unconditional `key.quality_mode = int(quality_mode_)`, bit `1u << 24` for `B70_LFM3_LOSSLESS_XMX3P`, bit `1u << 25` for `B70_XMX_PREFILL`, combined with single-process `HostPrefixCache` lifetime. Both `cross_xmx_process_lifetime_*` arms held bit `25` set and varied bit `24` (proving process isolation and warm reuse, not independent bit-25 isolation).

| Check | Target | Observed `restored` | `next_tok` exact | Full-64 parity vs `hc=0` (0-based) | Result |
|---|---|---|:---:|:---:|:---:|
| `same_mode_warm_lossless_f16` | `LFM2.5-24B-A2B-Q8_0.gguf mode=lossless kv=f16` | `[0, 273, 373]` (expected `[273, 373]`) | 3/3 | YES (T1=exact, T2=exact, T3=exact) | **PASS** |
| `same_mode_warm_balanced_q8_0` | `LFM2.5-24B-A2B-Q8_0.gguf mode=balanced kv=q8_0` | `[0, 273, 373]` (expected `[273, 373]`) | 3/3 | no (T1=exact, T2=fd=2, T3=exact) | chunk-geometry drift |
| `cross_mode_isolation_26b` | `LFM2.5-2.6B-Q8_0.gguf (dense)` | `init=0, bal=0, back=256` | — | — | **PASS** |
| `cross_mode_isolation_24b` | `LFM2.5-24B-A2B-Q8_0.gguf (MoE)` | `init=0, bal=0, back=256` | — | — | **PASS** |
| `cross_xmx_process_lifetime_NEW_DEFAULT` | `NEW_DEFAULT LFM2.5-2.6B-Q8_0.gguf (in-process cache lifetime)` | `T1=0, T2=256` | — | — | **PASS** |
| `cross_xmx_process_lifetime_NEW_XMX3P` | `NEW_XMX3P LFM2.5-2.6B-Q8_0.gguf (in-process cache lifetime)` | `T1=0, T2=256` | — | — | **PASS** |

## CPU & Static Gates

- `test_lfm_xmx_lossless_794_cpu`: PASS (111806/111806, ASan+UBSan and TSan -O2 via setarch x86_64 -R)
- `test_lfm3_host_cache_think_tail_cpu`: PASS (ALL PASSED, 0 failures, ASan+UBSan and TSan -O2 via setarch x86_64 -R)
- `test_lfm3_attn_hd64_cpu`: PASS (815/815, ASan+UBSan and TSan -O2 via setarch x86_64 -R)
- `test_lfm3_nonmoe_xmx_dispatch_794_cpu`: PASS (20/20 unittest; Option A, bit 24/25, N>512, Q8_0_P M%8, W/X/Y alignment guards)
- `test_lfm3_shortconv_and_dense_safety`: PASS
- `bench_794_self_test`: PASS (68/68; logged directly in cpu_sanitizers_v4.log)
- `env_check_strict_allowlist`: PASS (0/69, 0 stale)
- `env_check_no_allowlist_new_header`: direct_getenv=0, direct_any=0, transitive_only=1 (via gguf.hpp -> platform.hpp; RC=1 expected)
- `tu_coupling_check`: PASS (0 violations)

## Disclosures

- Option A default: B70_LFM3_LOSSLESS_XMX3P defaults to false, keeping QualityMode::Lossless strictly on canonical SerialFp32 GEMV (10/10 exact vs BASE_XMX0). F32 and NVFP4 non-MoE weights also stay on SerialFp32 alongside IQ3_S, IQ4_XS, and K-quants even when B70_LFM3_LOSSLESS_XMX3P=1; Balanced mode retains shared XMX prefill dispatch.
- v3/v4 fallback-parity tightening: opt-in LosslessXmx3p excludes N <= 512 (which can select launch_gemv_kpar under additional production predicates), excludes Q8_0_P M % 8 in {1..4} (which can select launch_gemv_q8p_esimd<1..4> tails under additional production predicates), and requires 16-byte aligned X (matching xe2_gemv.hpp:9877 x_ok). Every admitted shape maps strictly to GemvMRKernel under production SerialFp32, and v4 matches GemvMRKernel's bias-free tot + 0.0f epilogue (canonicalizing -0.0f -> +0.0f).
- Opt-in B70_LFM3_LOSSLESS_XMX3P=1 is experimental for MoE models: dense 2.6B matched 5/5 full-64 (prefill 1.537x-2.014x, full-turn 1.070x-1.651x). MoE 24B matched 4/5 next_tok and 4/5 full-64 (prefill 1.041x-1.060x, full-turn 1.003x-1.050x; all non-exact rows across NEW_XMX3P and BASE_XMX1 are marked diagnostic_only=true / (diag)). Safe [2^-103, 2^112] activation representation is exact, but K-block FP32 reduction order differs from lane-local GEMV and can amplify under near-cancellation (standalone rel_l2 7.408e-08..3.593e-07, max_cell_rel up to 2.438e-02). Full-logit, conv-state, and KV-byte certification remain open before any default flip.
- Balanced Parity & Latency Check (6-slot cold-prompt A/B/B/A/B/A, 3 fresh servers/arm): all 8/8 rows matched token-for-token (ratio new/base 0.979..1.010). With n=3 cold sessions per arm, small mean shifts at M=256 remain within single-host variance rather than a formal statistical zero-regression proof.
- #817 same_mode_warm (LFM2.5-24B-A2B-Q8_0, real 3-token <think></think>\n tail [124901, 124902, 207], lengths [276, 376, 458], expected_prefixes=[273, 373]): lossless/f16 (NEW_DEFAULT) restored=[0, 273, 373] (T1=exact, T2=exact, T3=exact, PASS). balanced/q8_0 restored=[0, 273, 373] (T1=exact, T2=fd=2, T3=exact, T2 first_diff_0based=2). With MAX_PREFILL_CHUNK=256, hc=1 cuts T2 (len=376) at 373 after restoring 273 ([273..373)(M=100)+[373..376)(M=3)), whereas hc=0 (cut==0) evaluates T2 as [0..256)(M=256)+[256..376)(M=120) with no cut at 373. No isolated Balanced XMX-off control was run, so causal attribution remains unisolated.
- bench_794.py gate required_checks_pass=False solely because same_mode_warm_balanced_q8_0 T2 had first_diff_0based=2; all_q_exit_clean=True, no_fatal_errors=True, total_sessions=48.
- dmesg (4223 -> 4223, DIFF=0, byte_identical=True): pre-existing er_re=17 (NEW=0: 11 Engine reset, 5 CAT error, 1 Timedout job). Pre-existing word-boundary broad regex count=808 (NEW=0: 394 empty GT headers, 394 fault responses, 11 engine resets, 5 CAT errors, 1 timeout, 3 coredump lines; no boot/init lines in saved snapshots).
- Audit history: v1-v3 internal research subagent reports (Carbon Pro) are not persisted in git; Astra v1/v2/v3 reports were generated via Codex Astra 6.3 xhigh read-only runs: v1 FAIL (0/5/7), v2 FAIL (0/2/8), v3 FAIL (0/1/7: signed-zero epilogue + 7 receipt/comment P2s, all addressed in v4). test_dsv41 untouched (disjoint lfm3_tu.o lane).

## Dual Read-Only Audits

- **`carbon_pro_v1`:** FAIL (P0=0 P1=1 P2=6)
- **`codex_astra_6_3_xhigh_v1`:** FAIL (P0=0 P1=5 P2=7)
- **`carbon_pro_v2`:** PASS_WITH_NITS (P0=0 P1=0 P2=5)
- **`codex_astra_6_3_xhigh_v2`:** FAIL (P0=0 P1=2 P2=8)
- **`carbon_pro_v3`:** PASS_WITH_NITS (P0=0 P1=0 P2=1)
- **`codex_astra_6_3_xhigh_v3`:** FAIL (P0=0 P1=1 P2=7)
- **`kimi_k3_2_flash_high_v4`:** PASS (P0=0 P1=0 P2=0)
- **`codex_astra_6_3_xhigh_v4`:** PASS_WITH_NITS (P0=0 P1=0 P2=4; offline IGA verified epilogue `+0.0f`; non-blocking P2s noted)
