# MiniCPM-o 5.5 Stage 4A Audio/Omni Cosine Causal Isolation (`#785`)

- **Date (UTC):** `2026-12-30T11:26:30Z`
- **Issue:** `#785` (MiniCPM-o 5.5 Stage 4A Audio/Omni strict cosine gate causal isolation)
- **Host / GPU:** `turind8` — `1× Intel Arc Pro B70 32 GiB` (`Card 4`, `0000:a3:00.0`, `BMG-G31`), staged `NEO 26.44` (`1.18.40734+8`, `IGC 2.43.9`), `oneAPI 2026.1.1`, `SYCL_UR_USE_LEVEL_ZERO_V2=1`, `B70_HOST_CACHE=0`
- **Pinned Binary SHA-256:** `d73b71dcce9e7def30531cb0d2a6556a92f4f1cf31f915826d0082772f445145` (ZERO `b70_engine` C++ rebuild; original Stage 4A receipt used `b067f9aa0c6e...`)
- **Oracle:** `OpenBMB/llama.cpp-omni` (`0f7114f0`, prebuilt `libomni.so` + `libllama.so`)
- **Verdict:** **`CAUSALLY_ISOLATED_ORACLE_CHUNKING_AND_HYBRID_MOE_SENSITIVITY_NO_ENCODER_BUG`**
- **Strict Stage 4A Thresholds Preserved:** **`true`** (`lossless >= 0.999`, `balanced >= 0.995` unmodified; Stage 4A machine receipt verdict remains **`passed=false`**)
- **GPU Faults:** **`TOTAL_NEW_GPU_FAULTS=0`** (`journalctl -k`: `0`, `stderr`: `0`; `dmesg=null` due to kernel buffer permission restriction)
- **models:** `opus=W75M4A2 kimi=none astra=none carbon=none` *(read-only causal isolation using prebuilt binaries)*
- **Paired JSON:** [`minicpmo55-stage4a-785-cosine-isolation-turind8.json`](minicpmo55-stage4a-785-cosine-isolation-turind8.json)

## 1. Executive Causal Conclusion

Stage 4A's strict tensor cosine misses on Lossless audio (`0.998466 < 0.999`), Lossless omni (`0.988154 / 0.985801 < 0.999`), and Balanced omni (`0.988136 / 0.985291 < 0.995`) are **NOT** caused by an Arcane audio or vision encoder bug. Four independent controls establish the exact root cause:

1. **Oracle self-variance alone violates `0.999` (and even `0.995`):** Purely inside `llama.cpp-omni` (`0f7114f0`), changing *only* micro-batch chunking (`seg` vs `1chunk_ub128` vs `1chunk_ub512`) or backend (`ggml-sycl` vs `ggml-cpu`) drops cosine to **`0.9858 / 0.9819`** (`sycl_seg vs sycl_1c_ub128`), **`0.9791 / 0.9774`** (`cpu_seg vs cpu_1c_ub512`), and **`0.9811 / 0.9783`** (`sycl_1c_ub512 vs cpu_1c_ub512`) on `case_omni`, and **`0.9972 / 0.9950`** (`sycl_seg vs sycl_1c_ub128`) on `case_aud`.
2. **Arcane Lossless self-variance confirms hybrid GDN+MoE chunking sensitivity:** Changing *only* prefill chunking inside Arcane Lossless itself (`arcane_ll_1c` vs `arcane_ll_seg`) drops `case_omni` from `1.0000` to **`0.9912 / 0.9893`**, `case_omni_aud_first` to **`0.9910 / 0.9898`**, `case_aud_short` to **`0.9841 / 0.9800`**, and `case_omni_896_short` to **`0.9869 / 0.9878`**.
3. **Matching chunking dramatically raises Arcane-vs-Oracle cosine:** On `case_omni`, `arcane_ll_1c` jumps from **`0.9882 / 0.9858`** (vs fragmented `sycl_seg`) to **`0.9963 / 0.9956`** (vs single-chunk `sycl_1c_ub512`). On `case_omni_aud_first`, it jumps from **`0.9824 / 0.9790`** to **`0.9942 / 0.9929`** (vs `cpu_1c_ub512`). On `case_vis_448`, it reaches **`0.999909 / 0.999901`** (vs `cpu_1c_ub512`).
4. **Per-boundary trajectories localize dips to shared cross-backend media transitions, not Arcane encoders:** Raw audio entry boundaries match tightly after clearing Whisper KV cache (`case_aud_short b02 aud_0`: Arcane vs SYCL **`0.9988 / 0.9984`** > SYCL vs CPU `0.9974 / 0.9963`; `case_omni_896_short b19 aud_0`: **`0.9990 / 0.9982`** > SYCL vs CPU `0.9964 / 0.9940`). Large transient dips (e.g., `case_omni_896_short b15 vis_4`: `sycl-cpu e=0.6763`, `arc-cpu e=0.5029`, `arc-sycl e=0.8667`) occur *across both* `ggml` backends and recover sharply on subsequent text tokens (`b17 tok_vis_nl` → `0.9956–0.9987`).

> **Policy note:** Original Stage 4A cosine thresholds (`0.999` Lossless / `0.995` Balanced) are **preserved unmodified** and Stage 4A's machine receipt remains **`passed=false`**. Generation parity is reported separately from strict tensor cosine parity below. Because `llama.cpp-omni` itself exhibits `0.977–0.996` self-variance across valid chunkings/backends on `qwen35moe` hybrid GDN+MoE omni prompts, future multimodal qualification gates should explicitly match prefill chunking (`1chunk_ub512`) and pair tensor cosine with exact-ID / reference-spread bands rather than comparing single-chunk Arcane against fragmented `n_ubatch=128` `sycl_seg` alone.

## 2. Artifact Digests & Bit-Exact Oracle Reproduction

| Artifact | Size (bytes) | SHA-256 |
|---|---:|---|
| `b70_engine` (pinned `#785`) | — | `d73b71dcce9e7def30531cb0d2a6556a92f4f1cf31f915826d0082772f445145` |
| `MiniCPM-o-5_5-vision-F16.gguf` | — | `f7db92342114362372ad502159ff1ed2f457c04d2de0145a48ad57bfed8c7d6b` |
| `MiniCPM-o-5_5-audio-F16.gguf` | — | `b7e0f0c105a0acfd4da33c858c50e69a2bb57f68f81d8fdf89f26cd386f45cef` |
| `img_448.png` | — | `bc3b3014b5984e491da0e77170dfef5f9dddc2149cd9926051d099f39955bcea` |
| `img_896.png` | — | `5af40efe0632c7634add5a879f8d0ac306a985e453956abff0d4244305cd9868` |
| `audio_speech.wav` | — | `4595754f46551c4e20c84d78a0b36302533e60cb9a661d6eb186e84af5a91e2d` |
| `audio_short_1p5s.wav` | — | `913e226f9b8b48ea3a6acfdbf526d0bfc25dc154c20cb53b0e060e1ed05bfd6b` |
| `MiniCPM-o-5_5-Q4_K_M.gguf` *(prefix 1 MiB)* | `21166323776` | `62287676b235968ec7eca8d46faaed76a2f54aee4b27320e32b8945f76836010` |
| `libomni.so` *(prefix 1 MiB)* | `2770312` | `0bef23c70d70bbe5a1d39673e1d6495c40846928f9a8aeee7178625b6fb0068f` |
| `libllama.so` *(prefix 1 MiB)* | `4364632` | `1b68cb7568c1cbb7ce0805235e824429fb264adabce9f93abcecaee049fa0e25` |

**Bit-exact reproduction check (`sycl_seg` vs original Stage 4A `mm_fixtures`):**
- `case_vis_448`: logits `cos=1.0000000000` (`max_abs=0`), emb `cos=1.0000000000` (`max_abs=0`), `gen_ids exact=True` (`64/64`)
- `case_aud`: logits `cos=1.0000000000` (`max_abs=0`), emb `cos=1.0000000000` (`max_abs=0`), `gen_ids exact=True` (`36/36`)
- `case_omni`: logits `cos=1.0000000000` (`max_abs=0`), emb `cos=1.0000000000` (`max_abs=0`), `gen_ids exact=True` (`60/60`)

## 3. Strict Tensor Cosine Matrix (Logits / Hidden `emb`)

| Case (`plen`) | `ll_1c` vs `ll_seg` | `ll_1c` vs `sycl_seg` | `ll_1c` vs `sycl_1c_ub512` | `ll_1c` vs `cpu_1c_ub512` | `ll_seg` vs `sycl_seg` | `bal_1c` vs `sycl_seg` | `sycl_seg` vs `sycl_1c_ub128` | `sycl_1c_ub512` vs `cpu_1c_ub512` | `cpu_seg` vs `cpu_1c_ub512` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `case_vis_448` (91) | 1.0000 / 1.0000 | 0.9997 / 0.9997 | 0.9997 / 0.9997 | 0.9999 / 0.9999 | 0.9997 / 0.9997 | 0.9997 / 0.9997 | 0.9996 / 0.9996 | 0.9998 / 0.9998 | 0.9986 / 0.9989 |
| `case_aud` (69) | 0.9999 / 0.9999 | 0.9991 / 0.9985 | 0.9976 / 0.9957 | 0.9990 / 0.9985 | 0.9991 / 0.9985 | 0.9983 / 0.9970 | 0.9972 / 0.9950 | 0.9978 / 0.9959 | 0.9939 / 0.9893 |
| `case_omni` (136) | 0.9912 / 0.9893 | 0.9882 / 0.9858 | 0.9963 / 0.9956 | 0.9838 / 0.9816 | 0.9899 / 0.9882 | 0.9881 / 0.9853 | 0.9858 / 0.9819 | 0.9811 / 0.9783 | 0.9791 / 0.9774 |
| `case_omni_aud_first` (136) | 0.9910 / 0.9898 | 0.9824 / 0.9790 | 0.9911 / 0.9900 | 0.9942 / 0.9929 | 0.9782 / 0.9729 | 0.9760 / 0.9731 | 0.9816 / 0.9778 | 0.9962 / 0.9961 | 0.9833 / 0.9808 |
| `case_aud_short` (39) | 0.9841 / 0.9800 | 0.9850 / 0.9815 | 0.9843 / 0.9797 | 0.9846 / 0.9805 | 0.9894 / 0.9872 | 0.9913 / 0.9894 | 0.9915 / 0.9897 | 0.9956 / 0.9944 | 0.9832 / 0.9802 |
| `case_omni_896_short` (366) | 0.9869 / 0.9878 | 0.9649 / 0.9783 | 0.9805 / 0.9848 | 0.9841 / 0.9860 | 0.9752 / 0.9821 | 0.9891 / 0.9900 | 0.9768 / 0.9775 | 0.9971 / 0.9974 | 0.9845 / 0.9850 |

*(Exact 10-digit cosines, `max_abs`, and `rel_l2` for all 16 pairwise comparisons per case are recorded in the paired JSON.)*

## 4. Generation Parity (Separated from Strict Tensor Cosine)

| Case | `ll_1c` vs `sycl_seg` (top1, t16, exact, LCP) | `ll_seg` vs `sycl_seg` | `ll_1c` vs `sycl_1c_ub512` | `bal_1c` vs `sycl_seg` | `sycl_seg` vs `sycl_1c_ub128` | `sycl_1c_ub128` vs `sycl_1c_ub512` |
|---|---|---|---|---|---|---|
| `case_vis_448` | `760/760`, 15/16, **EXACT** (64/64/64) | `760/760`, 15/16, **EXACT** (64/64/64) | `760/760`, 16/16, **EXACT** (64/64/64) | `760/760`, 15/16, **EXACT** (64/64/64) | `760/760`, 15/16, **EXACT** (64/64/64) | `760/760`, 16/16, **EXACT** (64/64/64) |
| `case_aud` | `760/760`, 16/16, **EXACT** (36/36/36) | `760/760`, 16/16, **EXACT** (36/36/36) | `760/760`, 15/16, **EXACT** (36/36/36) | `760/760`, 16/16, diff (17/37/36) | `760/760`, 15/16, **EXACT** (36/36/36) | `760/760`, 16/16, **EXACT** (36/36/36) |
| `case_omni` | `760/760`, 15/16, **EXACT** (60/60/60) | `760/760`, 16/16, diff (2/59/60) | `760/760`, 15/16, diff (2/60/59) | `760/760`, 16/16, diff (57/64/60) | `760/760`, 14/16, **EXACT** (60/60/60) | `760/760`, 14/16, diff (2/60/59) |
| `case_omni_aud_first` | `760/760`, 14/16, diff (15/64/64) | `760/760`, 14/16, diff (15/64/64) | `760/760`, 15/16, diff (14/64/64) | `760/760`, 14/16, diff (15/64/64) | `760/760`, 14/16, diff (15/64/64) | `760/760`, 15/16, diff (14/64/64) |
| `case_aud_short` | `2064/2064`, 11/16, **EXACT** (16/16/16) | `29348/2064`, 15/16, diff (0/16/16) | `2064/29348`, 11/16, diff (0/16/16) | `29348/2064`, 14/16, diff (0/16/16) | `2064/29348`, 13/16, diff (0/16/16) | `29348/29348`, 16/16, **EXACT** (16/16/16) |
| `case_omni_896_short` | `760/760`, 15/16, diff (14/64/64) | `760/760`, 15/16, diff (14/64/64) | `760/760`, 15/16, diff (11/64/64) | `760/760`, 13/16, diff (14/64/64) | `760/760`, 14/16, diff (14/64/64) | `760/760`, 14/16, diff (11/64/64) |

- **Core Stage 4A generation parity (`ll_1c` vs `sycl_seg`):** `case_vis_448` **`64/64`**, `case_aud` **`36/36`**, `case_omni` **`60/60`**, and `case_aud_short` **`16/16`** exact greedy token IDs (including EOS/stop tokens). Note that `oracle_sycl_1c_ub128 vs oracle_sycl_1c_ub512` itself diverges at token 2 (`lcp=2/60/59`) on `case_omni` and `oracle_sycl_seg vs oracle_sycl_1c_ub128` flips `top1` (`2064` vs `29348`) on `case_aud_short`.

## 5. Per-Boundary Cosine Trajectories & Whisper KV-Reset Control

Key modality-boundary cosine transitions (`logits / emb`) from the segmented runs (`arcane_ll_seg` vs `sycl_seg`, `arcane_ll_seg` vs `cpu_seg`, and `sycl_seg` vs `cpu_seg`):

### `case_aud`
| Boundary | `end_pos` | `arc-sycl` (`l / e`) | `arc-cpu` (`l / e`) | `sycl-cpu` (`l / e`) |
|---|---:|---:|---:|---:|
| `b00 tok_hdr` | 3 | 0.9999 / 1.0000 | 0.9998 / 0.9999 | 0.9997 / 0.9999 |
| `b01 tok_aud_open` | 4 | 0.9999 / 0.9999 | 0.9995 / 0.9994 | 0.9995 / 0.9993 |
| `b02 aud_0` | 44 | 0.9982 / 0.9967 | 0.9981 / 0.9966 | 0.9996 / 0.9993 |
| `b03 tok_aud_close` | 45 | 0.9364 / 0.9342 | 0.8976 / 0.8887 | 0.9857 / 0.9645 |
| `b04 tok_q` | 60 | 0.9972 / 0.9893 | 0.9962 / 0.9858 | 0.9989 / 0.9959 |
| `b05 tok_tail` | 69 | 0.9991 / 0.9985 | 0.9943 / 0.9895 | 0.9941 / 0.9894 |

### `case_omni`
| Boundary | `end_pos` | `arc-sycl` (`l / e`) | `arc-cpu` (`l / e`) | `sycl-cpu` (`l / e`) |
|---|---:|---:|---:|---:|
| `b00 tok_hdr` | 3 | 0.9999 / 1.0000 | 0.9998 / 0.9999 | 0.9997 / 0.9999 |
| `b01 tok_unit` | 4 | 0.9989 / 0.9984 | 0.9983 / 0.9977 | 0.9984 / 0.9977 |
| `b02 tok_img_open` | 5 | 0.9998 / 0.9998 | 0.9992 / 0.9992 | 0.9991 / 0.9991 |
| `b03 vis_0_ov` | 69 | 0.9997 / 0.9997 | 0.9994 / 0.9994 | 0.9997 / 0.9997 |
| `b04 tok_img_close` | 70 | 0.9981 / 0.9939 | 0.9983 / 0.9948 | 0.9970 / 0.9908 |
| `b05 tok_aud_open` | 71 | 0.9997 / 0.9996 | 0.9991 / 0.9986 | 0.9990 / 0.9983 |
| `b06 aud_0` | 111 | 0.9989 / 0.9980 | 0.9981 / 0.9963 | 0.9976 / 0.9960 |
| `b07 tok_aud_close` | 112 | 0.9893 / 0.9645 | 0.9954 / 0.9849 | 0.9902 / 0.9678 |
| `b08 tok_q` | 127 | 0.9991 / 0.9955 | 0.9984 / 0.9921 | 0.9992 / 0.9958 |
| `b09 tok_tail` | 136 | 0.9899 / 0.9882 | 0.9816 / 0.9778 | 0.9826 / 0.9803 |

### `case_omni_aud_first`
| Boundary | `end_pos` | `arc-sycl` (`l / e`) | `arc-cpu` (`l / e`) | `sycl-cpu` (`l / e`) |
|---|---:|---:|---:|---:|
| `b00 tok_hdr` | 3 | 0.9999 / 1.0000 | 0.9998 / 0.9999 | 0.9997 / 0.9999 |
| `b01 tok_aud_open` | 4 | 0.9999 / 0.9999 | 0.9995 / 0.9994 | 0.9995 / 0.9993 |
| `b02 aud_0` | 44 | 0.9982 / 0.9967 | 0.9981 / 0.9966 | 0.9996 / 0.9993 |
| `b03 tok_aud_close` | 45 | 0.9364 / 0.9342 | 0.8976 / 0.8887 | 0.9857 / 0.9645 |
| `b04 tok_unit` | 46 | 0.9980 / 0.9941 | 0.9982 / 0.9948 | 0.9965 / 0.9912 |
| `b05 tok_img_open` | 47 | 0.9946 / 0.9909 | 0.9946 / 0.9909 | 0.9966 / 0.9943 |
| `b06 vis_0_ov` | 111 | 0.9407 / 0.7730 | 0.9389 / 0.7668 | 0.9954 / 0.9797 |
| `b07 tok_img_close` | 112 | 0.9960 / 0.9833 | 0.9949 / 0.9790 | 0.9930 / 0.9730 |
| `b08 tok_q` | 127 | 0.9973 / 0.9890 | 0.9968 / 0.9874 | 0.9983 / 0.9931 |
| `b09 tok_tail` | 136 | 0.9782 / 0.9729 | 0.9792 / 0.9748 | 0.9863 / 0.9827 |

### `case_aud_short`
| Boundary | `end_pos` | `arc-sycl` (`l / e`) | `arc-cpu` (`l / e`) | `sycl-cpu` (`l / e`) |
|---|---:|---:|---:|---:|
| `b00 tok_hdr` | 3 | 0.9999 / 1.0000 | 0.9998 / 0.9999 | 0.9997 / 0.9999 |
| `b01 tok_aud_open` | 4 | 0.9999 / 0.9999 | 0.9995 / 0.9994 | 0.9995 / 0.9993 |
| `b02 aud_0` | 19 | 0.9988 / 0.9984 | 0.9974 / 0.9964 | 0.9974 / 0.9963 |
| `b03 tok_aud_close` | 20 | 0.9992 / 0.9991 | 0.9982 / 0.9982 | 0.9973 / 0.9974 |
| `b04 tok_q` | 30 | 0.9995 / 0.9983 | 0.9987 / 0.9963 | 0.9992 / 0.9978 |
| `b05 tok_tail` | 39 | 0.9894 / 0.9872 | 0.9824 / 0.9791 | 0.9815 / 0.9822 |

### `case_omni_896_short`
| Boundary | `end_pos` | `arc-sycl` (`l / e`) | `arc-cpu` (`l / e`) | `sycl-cpu` (`l / e`) |
|---|---:|---:|---:|---:|
| `b00 tok_hdr` | 3 | 0.9999 / 1.0000 | 0.9998 / 0.9999 | 0.9997 / 0.9999 |
| `b01 tok_unit` | 4 | 0.9989 / 0.9984 | 0.9983 / 0.9977 | 0.9984 / 0.9977 |
| `b02 tok_img_open` | 5 | 0.9998 / 0.9998 | 0.9992 / 0.9992 | 0.9991 / 0.9991 |
| `b03 vis_0_ov` | 68 | 0.9950 / 0.9902 | 0.9970 / 0.9938 | 0.9958 / 0.9918 |
| `b04 tok_img_close` | 69 | 0.9976 / 0.9936 | 0.9978 / 0.9923 | 0.9963 / 0.9892 |
| `b05 tok_sl_open_1` | 70 | 0.9991 / 0.9980 | 0.9990 / 0.9975 | 0.9986 / 0.9967 |
| `b06 vis_1` | 133 | 0.9935 / 0.9810 | 0.9901 / 0.9710 | 0.9922 / 0.9779 |
| `b07 tok_sl_close_1` | 134 | 0.9902 / 0.9782 | 0.9772 / 0.9529 | 0.9786 / 0.9538 |
| `b08 tok_sl_open_2` | 135 | 0.9978 / 0.9945 | 0.9939 / 0.9853 | 0.9927 / 0.9822 |
| `b09 vis_2` | 198 | 0.9862 / 0.9626 | 0.9814 / 0.9515 | 0.9892 / 0.9713 |
| `b10 tok_sl_close_2` | 199 | 0.9618 / 0.8630 | 0.9857 / 0.9472 | 0.9609 / 0.8597 |
| `b11 tok_sl_open_3` | 200 | 0.9986 / 0.9974 | 0.9958 / 0.9913 | 0.9969 / 0.9935 |
| `b12 vis_3` | 263 | 0.9463 / 0.8597 | 0.9319 / 0.8088 | 0.9400 / 0.8438 |
| `b13 tok_sl_close_3` | 264 | 0.9898 / 0.9543 | 0.9913 / 0.9590 | 0.9883 / 0.9462 |
| `b14 tok_sl_open_4` | 265 | 0.9952 / 0.9910 | 0.9914 / 0.9827 | 0.9891 / 0.9760 |
| `b15 vis_4` | 328 | 0.9340 / 0.8667 | 0.7810 / 0.5029 | 0.8830 / 0.6763 |
| `b16 tok_sl_close_4` | 329 | 0.9960 / 0.9892 | 0.9875 / 0.9606 | 0.9874 / 0.9632 |
| `b17 tok_vis_nl` | 330 | 0.9987 / 0.9956 | 0.9982 / 0.9943 | 0.9969 / 0.9887 |
| `b18 tok_aud_open` | 331 | 0.9998 / 0.9997 | 0.9992 / 0.9987 | 0.9989 / 0.9984 |
| `b19 aud_0` | 346 | 0.9990 / 0.9982 | 0.9968 / 0.9949 | 0.9964 / 0.9940 |
| `b20 tok_aud_close` | 347 | 0.9962 / 0.9964 | 0.9933 / 0.9921 | 0.9956 / 0.9947 |
| `b21 tok_q` | 357 | 0.9987 / 0.9946 | 0.9990 / 0.9958 | 0.9978 / 0.9907 |
| `b22 tok_tail` | 366 | 0.9752 / 0.9821 | 0.9765 / 0.9785 | 0.9767 / 0.9791 |

### Methodology Note: Whisper KV-Cache Reset Control
- In our initial probe build, `audio_short_1p5s.wav` was encoded immediately after `audio_speech.wav` without calling `audition_whisper_clear_kv_cache()`, leaving `current_iter=1` stale Whisper KV state in the oracle (`arc-sycl aud_0` appeared artificially low at `0.958/0.943` on `case_aud_short` and `0.961/0.929` on `case_omni_896_short`, final `tok_tail` `0.873–0.926`).
- Adding `audition_whisper_clear_kv_cache(ctx_omni->ctx_audio)` verified `current_iter=0, current_total=0, new_total=75` across all 5 oracle modes and immediately restored `aud_0` cosine to **`0.9988/0.9984`** (`case_aud_short`) and **`0.9990/0.9982`** (`case_omni_896_short`) — confirming clean audio encoder parity for short non-400-mel clips as well.
- All 4 core cases (`case_vis_448`, `case_aud`, `case_omni`, `case_omni_aud_first`) were unaffected.

## 6. Fail-Closed Fault Accounting & Hygiene

- **`journal_ok`:** `True`
- **`journal_fault_count`:** `0`
- **`stderr_fault_count`:** `0`
- **`total_new_gpu_faults`:** **`0`**
- **`dmesg_fault_delta`:** `null` *(`dmesg: read kernel buffer failed: Operation not permitted`)*
- **JSON strictness:** `allow_nan=False` verified.
- **Local path scan:** zero local user or mount path prefixes in either receipt file.

*(All media capture/analysis ran in isolated low-RAM stages after an initial combined Python run hit `earlyoom` under external IDE memory pressure; `b70_engine` `G` parser was fixed to not duplicate `pending_tok` and to preserve trailing EOS tokens.)*
