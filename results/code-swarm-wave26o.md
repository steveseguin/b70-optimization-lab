# Wave-26O: INT8 XMX Hyper-Connection Chain (`XeBit4` + `UD-Q4_K_XL`!) + `#610` / `#613` / `10 ms` Coalesce

- **Base commit:** `dab4e90d61` (Wave-26N)
- **Installed binary (`arcane/build/b70_engine` & `~/.local/bin/b70_engine`):** SHA-256 `10c4043357662c4031acf49b41089ab33735facfb32119053a4820dafe55d2c1` (`216 MiB`, `817 s`, `7/8` TUs reused — `qwen4_tu.o` only, `INCLUDE_DIFF=0`, NEO `26.44` + IGC `2.43.9`)
- **`.ze_info` audit vs Wave-26N:** `images=61 (+0)`, `kernels=5132 (+8 exact)`, **`spills=6 (+0)`**, **`private_kernels=21 (+0)`**, **`thread_buffer_kernels=33 (+0)`**, **`new_or_changed=[]`**
- **Kernel GPU faults (`journalctl -k --since "2026-12-23 03:21:43"`):** **`TOTAL_NEW_GPU_FAULTS=0`**

---

## 1. Track A — INT8 XMX DPAS Hyper-Connection Chain (`qwen4_hc_int8_prefill_fast.hpp`)
- **Author:** Claude Opus 5.6 `high` (**25-for-25**, Card 4 `0000:a3:00.0`)
- **Auditor:** Gemini 4 Carbon Pro (`94cfe904`) — **`GO`** (`0` P0, `0` P1, `6` minor non-blocking P2)
- **Files:** `arcane/src/models/qwen4_hc_int8_prefill_fast.hpp` (new), `arcane/src/models/qwen4_graph.hpp` (`qwen4_hc_prefill_fast.hpp` untouched, `0` edits under `arcane/include/`)
- **Runtime switch:** `B70_QWEN4_HC_INT8_PREFILL` (default `1`; `=0` restores exact Wave-26G FP16 `qwen4_hc` chain). `Lossless`, `verify_mode_on()`, `wide`, `wide_mtp`, `sp_hc_active`, `tree_active`, `tp>1` untouched.
- **Key mechanism:** `HcNormInt8` keeps FP32 residual `res` **`0-ULP` identical** to Wave-26G while quantizing normed `Xn` to `int8_t` (**half DRAM traffic**: `16.78 MB` vs `33.55 MB`); `HcDownInjectInt8` & `HcUpPreMeanInt8<FWHT>` run `es::xmx::dpas<8, 8, int32_t>` with `1.5×2^23` float accumulation on exact `Q8_0_P` `int8_t` weights.

### 1.1 Card-4 Standalone (`0000:a3:00.0`, `M=2048`, `8/8` kernels `grf=128, spill=0, priv=0, tb=False`)
| Stage | FP16 µs | INT8 µs | Speedup |
|---|---:|---:|---:|
| `combine_norm` | `304.0` | **`277.7`** | **`1.10×`** |
| `down_inject` | `139.3` | **`97.0`** | **`1.44×`** |
| `up<false>` | `191.1` | **`127.6`** | **`1.50×`** |
| `up<true>` | `180.5` | **`121.0`** | **`1.49×`** |
| Full cycle (`up<false>`) | `627.3` | **`529.0`** | **`1.19×`** |
| Full cycle (`up<true>`) | `611.8` | **`509.8`** | **`1.20×`** |

- **FP64 accuracy (`cur` rel-L2):** `1.1%` normal, `1.9%` lognormal, `2.0%` 40× outliers (`4.7%` worst row); `res` **`0-ULP` identical** to Wave-26G; NaN/Inf/zero-row/padding all pass.

### 1.2 Card-0 (`0000:43:00.0`) Verification Suite
- **Lossless `0-ULP` Parity (`--mode lossless --kv f16`):** `q4g_flat` `EXACT=True`, `xeb_flat` `EXACT=True`, `q4g_wide_s16` `EXACT=True` (**3/3**).
- **16-Case Paired `4K`/`8K` Quality (`XeBit4` + `UD-Q4_K_XL`, `q8_0` & `f16` KV, `B70_HOST_CACHE_MB=0`):** **`new_only_fail=0`**, **`coherence_bad=0`** — INT8 even flipped **2 `XeBit4` cases from `False→True`** (`q8_0 code_4k`, `f16 json_4k`); `UD-Q4_K_XL` **8/8 PASS** (`6/8 same=True`, `4/4 q8_0 same=True`).
- **Uncached Warm-PLE `PROF=0` ABBA (`0→1→1→0`, `B70_HOST_CACHE_MB=0`, 6/6 WINS!):**

| Cell | `OFF` ms (`tok/s`) | `ON` ms (`tok/s`) | Speedup | Runs |
|---|---:|---:|---:|---|
| **`xeb_p4096_bal_q8`** | `423.49` (`9,672.0`) | **`403.35` (`10,155.0`)** | **`1.0499×`** | `[[0, 422.58], [1, 402.88], [1, 403.82], [0, 424.4]]` |
| **`xeb_p4096_spd_q8`** | `406.57` (`10,074.4`) | **`388.76` (`10,535.9`)** | **`1.0458×`** | `[[0, 406.46], [1, 390.09], [1, 387.44], [0, 406.69]]` |
| **`xeb_p8192_bal_q8`** | `901.99` (`9,082.1`) | **`860.74` (`9,517.4`)** | **`1.0479×`** | `[[0, 901.55], [1, 860.09], [1, 861.38], [0, 902.43]]` |
| **`q4g_p4096_bal_q8`** | `536.14` (`7,639.8`) | **`515.39` (`7,947.3`)** | **`1.0403×`** | `[[0, 535.95], [1, 515.59], [1, 515.2], [0, 536.33]]` |
| **`q4g_p4096_spd_q8`** | `507.07` (`8,077.8`) | **`485.92` (`8,429.4`)** | **`1.0435×`** | `[[0, 506.76], [1, 486.09], [1, 485.75], [0, 507.39]]` |
| **`q4g_p8192_bal_q8`** | `1,125.77` (`7,276.8`) | **`1,083.58` (`7,560.1`)** | **`1.0389×`** | `[[0, 1124.34], [1, 1083.03], [1, 1084.13], [0, 1127.2]]` |

- **Full EOF `B70_PROF=1` (`P4096 Bal q8_0`):**
  - **`XeBit4`:** `wall 212.178 → 205.407 ms/step (-6.77 ms/step, 98.8% busy)`; `hc_combine 26.860 → 24.862 (1.080×)`, **`hc_up 14.521 → 10.449 (1.390×)`**, **`hc_down_inject 11.686 → 9.103 (1.284×)`** (`HC total 53.067 → 44.414 ms/step, 1.195×`).
  - **`UD-Q4_K_XL`:** `wall 263.898 → 256.031 ms/step (-7.87 ms/step, 98.5% busy)`; `hc_combine 26.706 → 24.473 (1.091×)`, **`hc_up 15.024 → 11.509 (1.305×)`**, **`hc_down_inject 11.493 → 9.124 (1.260×)`** (`HC total 53.223 → 45.106 ms/step, 1.180×`).

---

## 2. Track B — Host Python & Release Packaging (`#610`, `#613`, `10.0 ms` Coalesce)
- **Author:** Kimi K3.2 Flash `high` (`3m27s`)
- **Auditor:** Gemini 4 Carbon Pro (`6c7e069b`) — **`GO-WITH-FIXES`** (`0` P0, `0` P1, `4` P2; applied 3 runtime P2 fixes)
- **Fixes:**
  - **`#610` (`arcane/serve/test_universal_server.py`):** Replaced synthetic invalid fds `101`/`102` with real `os.pipe()` descriptors (closing `w_fd` before `readers.close()` for immediate Windows EOF); `10/10` pass under `_FORCE_NON_SELECT_PIPES=True`.
  - **`#613` (`arcane/scripts/make-release.sh`, `scripts/make-b70-runtime-release.sh`, `arcane/tests/test_make_release_packs_613.py`):** Detects dynamic-pack binaries via `B70_PACK_DIR must be an absolute directory without '..'`, bundles `bin/packs/` (`packs.manifest` + all 8 `libarcane_*.so`), validates `abi_id` / SHA-256 / bounded 1025-byte manifest read / `readlink -f` / rejects extra entries in `verify` mode / normalizes `0755`/`0644` modes; static builds 100% unchanged.
  - **`B70_WIDE_BURST_COALESCE_MS` `6.0 → 10.0 ms` (`universal_server.py`):** Eliminated **100% of cold-replica `81,765` drops** (**10/10 cold replicas hit `88,046+` across both models!**).
- **Verification:** **215/215 tests OK** (`test_universal_server.py`, `test_make_release_packs_613.py`, `test_windows_portability_cpu.py`) + `bash -n` OK on both release scripts.

---

## 3. Live `8K` HTTP `6×1` Code-Swarm Showcase (`--ctx 12288 --slots 32 --mode balanced --kv q8_0 --server-env B70_HOST_CACHE_MB=256`, `err=0, faults=0`)

| Cell | Out tok/s (vs W26M) | Prefill tok/s (vs W26M) | Uncached PF tok/s | Hit % | TTFT p50 ms | ITL p95 ms | Spread |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`xeb_6x1_shared` `C=96`** | **`1,977.9` (ATH!)** | **`105,935.6` (ATH!)** | **`25,135.2`** | **`76.3%`** | `4,906.8` | **`74.7` (`-10.1%`!)** | **`+13.5%`!** (`5/5` = `88,046+`) |
| **`xeb_6x1_indep` `C=48`** | **`765.5` (ATH!)** | **`33,460.7` (ATH!)** | **`33,460.7`** | `0.0%` | `9,643.6` | **`22.8`** | — |
| **`q4g_6x1_shared` `C=96`** | **`1,844.3` (`+5.3%` ATH!)** | **`98,668.1` (`+10.0%` ATH!)** | **`23,412.0` (`+14.4%`!)** | **`76.3%`** | **`5,074.2` (`-263 ms`!)** | `82.5` | **`+17.9%`!** (`5/5` = `88,046+`) |
| **`q4g_6x1_indep` `C=48`** | `642.5` (`R5` = `68.8K` tok) | `26,624.3` | `26,624.3` | `0.0%` | **`10,999.1` (`-446 ms` ATH!)** | **`22.9`** | — |

*(Note: In `q4g_6x1_indep`, `R5` randomly drew `68,810` prompt tokens vs `R0`'s `53,867`, lowering aggregate wall-bound throughput while `TTFT p50` hit an all-time best `10,999.1 ms` — first sub-11 s on `UD-Q4_K_XL`!)*

---

## 4. Next Wave (Wave-26P) Leads
1. **Track A (`UD-Q4_K_XL` `mtp_eh` + `mtp_layer`):** Still **`16.19 ms/step` (`1,410 / 2,578 = 54.7%` of all launches!)** — `blk.40.nextn.eh_proj.weight` (`Q5_K`, `K=4096, N=2048`) falls through `select_cfg` to `M=8` (`1,024` launches!). Cutting this targets **`~485–490 ms` Bal / `~455–460 ms` Spd** on `UD-Q4_K_XL P4096`!
2. **Track A2 / Next (`XeBit4` `#1` bucket):** **`qsa_attn` (`29.32 ms/step`, `14.27%` of `XeBit4` prefill, `11.41%` of `Q4G`)**.
3. **Track B:** **`#611`** (DeepSeek V4.1 MXFP4 down stripe) and **`#612`** (Inkling wide Q8 vs Q4 KV handshake).
