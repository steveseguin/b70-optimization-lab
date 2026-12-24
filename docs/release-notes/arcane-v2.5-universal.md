# Arcane v2.5-universal — release notes

Arcane is the lab's single unified inference runtime for Intel Xe2 (Arc Pro B70): one binary (`bin/arcane`) and one shared kernel layer for all supported model families. **`v2.5-universal`** ships all headline improvements from **Waves `25A–27E`** since `v2.4-universal`: **Qwen4-35B-A3B INT8/FP16 XMX prefill** (`13,103.9 tok/s` `1×` XeBit4, `10,479 tok/s` `UD-Q4_K_XL` ATHs), the **wide DFlash-2 target-verify overhaul** (`530.4 tok/s` `1× c=8` XeBit4 FP16, `518.6 tok/s` `UD-Q4_K_XL` Q8, `1,432.6 tok/s` `6×1 slots=8` independent, `1,962.2 / 103,945.4` shared), **Inkling-2-Mini wide Q8/Q4 KV + `WR`/`WC` prefix cache**, **DeepSeek-V4.1-Flash-1214 `--slots 2..32` wide batching + `WC`/`WR` cache + mixed MXFP4 fix `#611`**, **Arcane L0 Runtime Phase 0–3b**, and community/serving/Windows-CI fixes (`#601–#633`).

## Download

| | |
| --- | --- |
| Tag | `arcane-v2.5-universal` (packaged from commit `30f809ca6b`, Wave-27E `23c080ebee`) |
| Asset | `arcane-v2.5-universal-bmg_g31-ubuntu2404-x86_64.tar.gz` |
| Size | 78,199,543 bytes (74.6 MiB) |
| SHA-256 | `2b49a33c7145a021a89a16f7620e238e44fecc9b9a3ed6c65630cf4ddcc33c63` |
| `manifest.json` SHA-256 | `04fb0db8d87505ae2dbbeddd0f14c5c7eed37fb577fe19d651805308b06e5f93` |
| `bin/arcane` SHA-256 | `030b8306d924e8490d712b16f1dfafc10ac32baf1252253d71e11bffd6cba82f` (228,963,936 bytes, 218.4 MiB) |
| `bin/arcane_tokenizer` SHA-256 | `79456a42cb6fc953844e4cf98607c79cd95488ae502216a146ef768d31541e24` (353,376 bytes) |
| `serve/universal_server.py` SHA-256 | `a914f1b86e2f3552207821ab9b733ce8cc2363375ea56487cc7facd8e433d726` (542,131 bytes) |
| `serve/tts_helper_server.py` SHA-256 | `883cf12d02538a8355fe37cfb1cdb096458368324f8bb879aaf9c2b9ac34536e` (95,558 bytes) |
| `serve/audio_helper_server.py` SHA-256 | `bcb0eddcf8a8c5bded2e3716036415490b6aeaa5059f5d627543e07fa0819b04` (38,569 bytes) |

The bundle carries its own SYCL / Level Zero / UMF runtime so no Intel oneAPI install is required on Ubuntu 24.04 x86-64 hosts, and ships `serve/universal_server.py`, `serve/audio_helper_server.py`, `serve/tts_helper_server.py`, `serve/examples/tts_browser_demo.html`, `bin/arcane_tokenizer`, and `share/dsp-vocab-freq.txt`. `bin/b70_engine`, `bin/ink_run`, `bin/ink_run_multi`, and `bin/inkling2` are compatibility symlinks to `bin/arcane`.

```bash
sha256sum -c SHA256SUMS.txt   # from the release page
tar xzf arcane-v2.5-universal-bmg_g31-ubuntu2404-x86_64.tar.gz
```

Or update an existing CLI installation (`b70 pull --engine-only` installs the release pinned by the running CLI without fetching weights):

```bash
bash scripts/install-b70.sh
b70 pull --engine-only
```

## Wave-27E Headline Benchmarks (`bin/arcane` `030b8306d924e849`)

Measured on solo Arc Pro B70s (`NEO 26.44.40734.8` + `IGC 2.43.9`, `TOTAL_NEW_GPU_FAULTS=0`; ELF `.ze_info`: `images=62`, `kernels=5193`, `spills=6 (+0)`, `private_kernels=21 (+0)`, `thread_buffer_kernels=33 (+0)`, `new_or_changed=[]`).

### Qwen4-35B-A3B + `DBlaze-FT` Wide Verify (`1×` B70, `B70_HOST_CACHE_MB=0`, `0-ULP` Lossless exact)

| Cell | `c` | `Wave-27E` med ms | `Wave-27E` tok/s | vs `Wave-27E` OFF (`P3=0`) | Parity / VRAM |
| --- | ---: | ---: | ---: | ---: | --- |
| `q4g_c4_bal_q8` | `4` | `26.67 ms` | **`302.1 tok/s`** | `1.0646×` ms (`+6.9%` tok/s) | `same_all_rows=True`, `25.59 GiB` |
| `q4g_c8_bal_q8` | `8` | `53.12 ms` | **`518.6 tok/s`** | `1.1145×` ms (`+10.6%` tok/s) | `same_all_rows=True`, `27.53 GiB` |
| `xeb_c4_bal_q8` | `4` | `33.35 ms` | **`463.6 tok/s`** | `1.0160×` ms (`+1.7%` tok/s) | `same_all_rows=True`, `21.78 GiB` |
| `xeb_c8_bal_q8` | `8` | `61.79 ms` | **`516.8 tok/s`** | `1.0190×` ms (`+2.2%` tok/s) | `same_all_rows=True`, `23.72 GiB` |
| `xeb_c8_bal_f16` | `8` | `63.18 ms` | **`530.4 tok/s`** | `1.0288×` ms (`+1.9%` tok/s, **1× ATH**) | `same_all_rows=True`, `23.70 GiB` |

Cumulative wide-verify impact across Waves `27C–27E` (`Q4G c=8` `412.3 → 518.6 tok/s`, `+25.8%`, `launches 4,035.6 → 1,860.8`; `XEB c=8` FP16 `485.6 → 530.4 tok/s`, `+9.2%`, `launches 4,016.4 → 1,838.1`, `99.2%` GPU busy, `0` extra permanent VRAM).

### `6×1` HTTP Code-Swarm Showcase (`--ctx 12288 --mode balanced --kv q8_0 --server-env B70_HOST_CACHE_MB=256`, `err=0`, `faults=0`)

| Cell | Prompt (`hit %`) | Out tok/s | Steady tok/s | Prefill tok/s | TTFT p50/p95 ms | ITL p50/p95 ms | Peak GiB/card |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q4g_6x1_s8_df2_indep` | `1907` (`0.0%`) | **`1,399.8`** | `1,715.2` | **`26,594.4`** | `2,816 / 3,291` | `0.0 / 66.0` | `28.369` |
| `xeb_6x1_s8_df2_indep` | `1907` (`0.0%`) | **`1,432.6`** | `1,688.2` | **`32,056.5`** | `2,284 / 2,713` | `0.0 / 74.9` | `24.562` |
| `xeb_6x1_shared` (`slots=32`) | `7317` (`76.1%`) | **`1,962.2`** | `2,430.0` | **`103,945.4`** | `4,061 / 5,534` | `23.4 / 74.1` | `23.176` |

### Qwen4 `1×` Uncached Warm-PLE Prefill ATHs (Wave-26Z, `B70_QWEN4_GDN_STEP_V2=1`, `--spec 0`)

- **XeBit4:** `P4K` (`L=3,676`) **`12,543.2 tok/s`** Balanced / **`13,103.9 tok/s`** Speed; `WC8K` (`L=7,352`) **`10,812.2 tok/s`** Balanced.
- **UD-Q4_K_XL:** `P4K` (`L=3,676`) **`10,045.2 tok/s`** Balanced / **`10,861.1 tok/s`** Speed; `WC8K` (`L=7,352`) **`8,908.5 tok/s`** Balanced.

## Highlights since `arcane-v2.4-universal` (Waves `25A–27E`)

- **Qwen4-35B-A3B INT8/FP16 XMX prefill (`Waves 26E–26Z`):** Sparse `Q8_0` XMX prefill, XeBit4/K-quant/Q8_0_P INT8 XMX MoE & dense prefill, INT8 XMX HC chain, 0-spill ESIMD FP16-DPAS dense `Q8_0`-KV FA2, single-launch `BT=32` GDN prefill, in-place FP16 HC residual, `Q5_K` DPAS-tile prefill, `KqPlan` route reuse, fused `Q8_0_P` norm/gate-to-INT8, and FP16 `Q/K/V/out` GDN chain.
- **Qwen4 wide DFlash-2 & target verify (`Waves 27A–27E`):** Wide `Q4_0_P` DFlash-2 trunk DPAS (`1.73–1.79×`), wide `Q8_0_P` `df2_lm_head` (`1.88×` live CJK), wide `Q8_0_P` verify (`qwen4_wide_verify_fast.hpp`), wide `GGML_XEBIT4` verify (`qwen4_wide_verify_xb.hpp`), and wide verify part 3 (`qwen4_wide_verify_p3.hpp`: `Q6_K` `lm_head`, `Q8_0_P` `shexp`, BF16 `moe_router`, `Q8_0_P` `gdn_beta_alpha`).
- **Inkling-2-Mini wide serving (`Waves 25C–26B`):** Wide `Q8_0` & opt-in `Q4` KV (`WC512` `2.61×`, `1× s32 1,011.9 tok/s`, `4×1 shared 1,092.5 tok/s`), 1-plane FP16 DPAS NVFP4 MoE, `WR`/`WC` `HostPrefixCache`, and `0-ULP` DF2 fast path.
- **DeepSeek-V4.1-Flash-1214 wide batching & fixes (`Waves 25D–26V`):** `--slots 2..32` wide batching, `WC` chunked prefill, `WR`/LCP prefix cache, single-pass `M32` dense (`+11.9%` `s32` Balanced, `262.4 tok/s` `1×6` shared in Wave-25N), `0-ULP` IQ dequant, fused EP6 HC combine, and `#611` mixed `MXFP4` striping fix.
- **Arcane L0 Runtime & modularization (`Waves 25T–25Y`):** Phase 0 host/SYCL/UR tax audit, Phase 1 `L0Kernel`/`zebin`, and Phase 3 7-pack `dlopen` (`-52.5%` MiB common pack, `-70.7%` relink).
- **Serving, CLI, hygiene & Windows CI fixes (`#601–#633`):** `socketpair` FIN-vs-RST + urgent-data `select` fix (`#621`), retained Windows long-path archive destinations & pinned dry-run snapshot (`#633`), secret scrub (`#608`), strict JSON gate (`#619`), omitted `max_tokens` context-room default (`#631`), Inkling `kv=q4` reporting (`#612`, `#625`), and Muse DF2 pure-CPU validation extraction (`#626`).

## Clean zero-oneAPI packaged smoke receipt

Executed from the unpacked tarball in `env -i` (with only `PATH=/usr/bin:/bin`, `HOME=/tmp`, `LD_LIBRARY_PATH="$UNP/lib"`, `ONEAPI_DEVICE_SELECTOR=level_zero:2`, `B70_HOST_CACHE_MB=0`, no Intel oneAPI installation required), Card `0` (`0000:43:00.0`), `Qwen4-35B-A3B-XeBit4` + `DBlaze-FT` (`--ctx 4096 --kv q8_0 --mode balanced --dflash`):

- `HEALTH_OK ready_s=15` (`arch=qwen4exp`, `mode=balanced`, `kv=q8_0`, `spec=dflash2`, `dflash_spec=7`, `pci_bdfs=0000:43:00.0`)
- `CHAT_OK finish=stop content='ARCANE_V25_OK'` (`prompt_tokens=33`, `completion_tokens=6`, `total_tokens=39`)
- `SIGTERM_RC=0`
- `TOTAL_NEW_GPU_FAULTS=0`
