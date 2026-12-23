# Wave-26N: INT8 XMX K-Quant MoE Prefill (`UD-Q4_K_XL`) + Host Fixes (`#609`, `#615`, `#616`)

- **Base commit:** `85ad7c3ec7` (Wave-26M)
- **Installed binary (`arcane/build/b70_engine` & `~/.local/bin/b70_engine`):** SHA-256 `db7d2e2f49860196b913112e60a534d8bbbe7803eff2d17512f8578683a21edb` (`216 MiB`, `814 s`, `7/8` TUs reused — `qwen4_tu.o` only, `INCLUDE_DIFF=0`, NEO `26.44` + IGC `2.43.9`)
- **`.ze_info` audit vs Wave-26M:** `images=61 (+0)`, `kernels=5124 (+4 exact)`, **`spills=6 (+0)`**, **`private_kernels=21 (+0)`**, **`thread_buffer_kernels=33 (+0)`**, **`new_or_changed=[]`**
- **Kernel GPU faults (`journalctl -k --since "2026-12-23 02:22:54"`):** **`TOTAL_NEW_GPU_FAULTS=0`**

---

## 1. Track A — INT8 XMX DPAS K-Quant MoE Prefill (`Q4_K` / `Q5_K`)
- **Author:** Claude Opus 5.6 `high` (Card 4 `0000:a3:00.0`)
- **Auditor:** Gemini 4 Carbon Pro (`a6242cb9`) — **`GO`** (`0` P0, `0` P1, `2` minor P2; applied P2-1 `top_k >= 1 && top_k <= 8` in `KqBufs::fits` + `static_asserts`)
- **Files:** `arcane/src/models/qwen4_kq_prefill_fast.hpp` (new, 456 lines), `arcane/src/models/qwen4_graph.hpp` (+11/−2 lines; `qwen4_wide_fast.hpp` untouched, `0` edits under `arcane/include/`)
- **Runtime switch:** `B70_QWEN4_KQ_INT8_PREFILL` (default `1`; `=0` restores exact Wave-26D FP16 `PfMoeGateUp`/`PfMoeDown`). Lossless `0-ULP`, `wide`, `wide_mtp`, `vmode`, `tp>1`, `Q6_K` down, and `top_k==1` stay strictly untouched / fallback cleanly.
- **Key mechanism:** Exact `int8_t` `Q4_K`/`Q5_K` weights with `es::xmx::dpas<8, 8, int32_t>` (1 DPAS per 32-element sub-block), group-wise activation scaling (256-wide inputs, 128-wide activations), exact `sum_sb(x_q)` min cancellation, and fused INT8 `gate_up -> down` handoff inside existing `rk.d_moe_act` (`1,112 / 2,048 B/route` at `top_k=8`).

### 1.1 Card-4 Standalone (`0000:a3:00.0`, `grf=128, spill=0, priv=0, tb=False`)
| `M=2048, top_k=8` | `gate_up` | `gu+quant` | `down` | `gu+quant+down` | `combined` (w/ reduce) |
|---|---:|---:|---:|---:|---:|
| `skew=0.0` | **1.468×** (`995.6→678.2 µs`) | **1.403×** | **1.242×** (`657.8→529.5 µs`) | **1.359×** | **1.308×** |
| `skew=0.7` | **1.369×** | **1.311×** | **1.210×** | **1.284×** | **1.244×** |
| `skew=2.0` | **1.313×** | **1.263×** | **1.234×** | **1.252×** | **1.230×** |
| `skew=4.0` | — | **1.36×** | **1.34×** | — | **1.30–1.32×** |

- **FP64 accuracy (relative L2):** normal `1.7%` avg / `2.1%` worst (vs FP16 `0.14%`), beats FP16 on `1e6`/`1e-7` scales (`1.3–1.5%` vs `100%` fail), zero rows exact `0`, `Q6_K` down refuses INT8 cleanly (`0.12%`).

### 1.2 Card-0 (`0000:43:00.0`) Verification Suite
- **Lossless `0-ULP` Parity (`--mode lossless --kv f16`):** `q4g_flat` `EXACT=True`, `xeb_flat` `EXACT=True`, `q4g_wide_s16` `EXACT=True` (**3/3**).
- **Paired `UD-Q4_K_XL` `4K`/`8K` Quality (`q8_0` & `f16` KV, `B70_HOST_CACHE_MB=0`):** **8/8 PASS** (`6/8 same=True`, `4/4 q8_0 same=True`), `0 new_only_fail`, `0 coherence_bad` — real prompts dropped **`-13.0 to -32.9 ms`**:
  - `q8_0`: `needle_4k_mid 537.6→515.7 ms`, `needle_8k_late 1117.2→1087.9 ms`, `json_4k 539.1→519.2 ms`, `code_4k 532.3→513.5 ms`
  - `f16`: `needle_4k_mid 515.2→502.2 ms`, `needle_8k_late 1075.6→1042.7 ms`, `json_4k 526.0→509.7 ms`, `code_4k 518.0→501.9 ms`
- **Uncached Warm-PLE `PROF=0` ABBA (`0→1→1→0`, `B70_HOST_CACHE_MB=0`, 2 warms + median of 3):**

| Cell | `OFF` ms (`tok/s`) | `ON` ms (`tok/s`) | Speedup | Runs |
|---|---:|---:|---:|---|
| **`q4g_p4096_bal_q8`** | `553.64` (`7,398.2`) | **`536.12` (`7,640.1`)** | **`1.0327×`** | `[[0, 553.47], [1, 535.96], [1, 536.28], [0, 553.82]]` |
| **`q4g_p4096_spd_q8`** | `519.87` (`7,878.9`) | **`506.38` (`8,088.8`)** | **`1.0266×`** | `[[0, 519.99], [1, 506.69], [1, 506.07], [0, 519.75]]` |
| **`q4g_p8192_bal_q8`** | `1,159.38` (`7,065.8`) | **`1,125.35` (`7,279.5`)** | **`1.0302×`** | `[[0, 1158.62], [1, 1124.03], [1, 1126.66], [0, 1160.14]]` |
| **`q4g_p4096_bal_f16`** | `539.72` (`7,589.1`) | **`521.94` (`7,847.6`)** | **`1.0341×`** | `[[0, 539.82], [1, 522.47], [1, 521.42], [0, 539.62]]` |
| `xeb_p4096_bal_q8` | `424.52` (`9,648.4`) | `424.46` (`9,649.9`) | **`1.0002×`** | `[[0, 425.21], [1, 424.59], [1, 424.33], [0, 423.84]]` |

- **Warm-PLE `B70_PROF=1` (`Q4G P4096 Bal q8_0`, EOF exit):**
  - `wall`: `270.709 →` **`265.033 ms/step`** (`-5.68 ms/step`, `gpu_busy 265.215 → 259.418 ms/step`, `98.2%` busy)
  - `moe_gate_up`: `44.666 →` **`40.337 ms/step`** (`1.107×`, `294.5 → 326.1 GB/s`, `96.0 lnch/step` incl. `quant_x`)
  - `moe_down`: `30.498 →` **`28.521 ms/step`** (`1.069×`, `270.1 → 288.8 GB/s`)
  - **Wave-26O #1 Lead Confirmed:** `mtp_eh` **`11.984 ms/step` (`1,050.0` launches/step, `11.41 µs/lnch`, `23.6 GB/s`)** + `mtp_layer` **`4.365 ms/step` (`360.0` launches/step)** = **`16.35 ms/step` (`1,410` launches/step = `54.7%` of all launches!)** — `blk.40.nextn.eh_proj.weight` (`Q5_K`, `K=4096, N=2048`) hits `select_cfg -> {1,1,16}` and falls through to the `M=8` loop (`8,192/8 = 1,024` launches!).

---

## 2. Track B — Host Python Bug Fixes (`#609`, `#615`, `#616`)
- **Author:** Kimi K3.2 Flash `high`
- **Auditor:** Gemini 4 Carbon Pro (`b953ba81`) — **`GO-WITH-FIXES`** (`0` P0, `3` P1, `6` P2 — all 3 P1s & clean P2s applied)
- **Fixes:**
  - **`#609` (`universal_server.py`, `test_universal_server.py`):** Scoped `allow_half_close=True` strictly to single-slot `EngineWorker` HTTP requests so client `SHUT_WR` returns HTTP 200 (both `stream=False` and `stream=True`) without breaking wide-slot/speech/live disconnect semantics; removed `POLLPRI` (prevents `MSG_OOB` wedge on `EngineWorker.lock`), added `MSG_DONTWAIT` + `BlockingIOError` guard, Windows `SO_LINGER` `"HH"` fix, and loopback `MSG_OOB` regression test.
  - **`#615` / `#616` (`qualify_wide_tasks.py`, `test_qualify_wide_tasks.py`):** Resolved `engine_bin.resolve().parent / "packs"`, restricted scanning to `pack_registry.hpp`'s 8-file allowlist, checked Qwen4 dynamic pack for `B70_QWEN4_PREFILL_FAST`, recorded SHA-256 pack identities in `provenance()` (even under `--smoke`), and re-evaluated `_pack_identities(engine_bin, False)` per arm to catch symlink retargets / `B70_PACK_DIR` changes / added pack files.
- **Verification:** `test_universal_server.py` **194 OK**, `test_qualify_wide_tasks.py` **44 OK** (incl. symlink + new-pack-drift test), `#609`/`#615`/`#616` issue reproducers all PASS, combined run **261 OK (5 Windows-only skipped)**.

---

## 3. Live `8K` HTTP `6×1` Code-Swarm Showcase (`--ctx 12288 --slots 32 --mode balanced --kv q8_0 --server-env B70_HOST_CACHE_MB=256`, `err=0, faults=0`)

| Cell | Out tok/s (vs W26M) | Steady tok/s | Prefill tok/s (vs W26M) | Uncached PF tok/s | Hit % | TTFT p50/p95 ms | ITL p50/p95 ms | Peak VRAM/card |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`q4g_6x1_indep` `C=48`** | **`675.0` (`+2.1%` ALL-TIME HIGH)** | **`1,228.8` (`+3.0%`)** | **`28,378.9` (`+3.0%`)** | **`28,378.9` (`+3.0%`)** | `0.0%` | **`11,016 / 12,472` (`-429 ms`)** | `21.3 / 23.9` | `26.185 GiB` |
| **`q4g_6x1_shared` `C=96`** | `1,672.6` (`-4.5%`) | `2,109.4` | `82,087.0` | **`21,685.6` (`+5.9%`!)** | `73.6%` | `5,356 / 7,131` | `25.1 / 105.9` | `26.695 GiB` |
| `xeb_6x1_shared` `C=96` | `1,852.8` | `2,335.8` | `93,416.3` | `23,840.6` | `74.5%` | `4,813 / 6,242` | `23.5 / 88.8` | `22.941 GiB` |
| `xeb_6x1_indep` `C=48` | `743.0` | `1,355.0` | `32,276.6` | `32,276.6` | `0.0%` | `9,810 / 11,085` | `20.9 / 23.4` | `22.313 GiB` |

*(Note: `q4g_6x1_shared` and `xeb_6x1_shared` both saw cold-burst `81,765` vs `88,046` cached-token variance on 2–3 peers — **`R0` warm replica beat W26M on both**: `q4g R0 11,653 vs 11,750 ms`, `xeb R0 10,499 vs 10,773 ms`, and `q4g` `uncached_prefill` surged **`+5.9%`**. Earlier `q4g_6x1_indep` run at `--ctx 10240` rejected 1 prompt that encoded to `11,257` tokens with clean HTTP 400 `context_length_exceeded`; re-run cleanly at `--ctx 12288` with `48/48 OK, err=0`.)*

---

## 4. Next Wave (Wave-26O) Leads
1. **Track A (`UD-Q4_K_XL` prefill):** Eliminate **`Q4G mtp_eh` (`11.98 ms/step`, `1,050` launches!) + `mtp_layer` (`4.37 ms/step`, `360` launches!)** (`1,410 / 2,578 = 54.7%` of all launches — `blk.40` `Q5_K` `eh_proj` falling through to `M=8` loop!). Projects **`~505–510 ms` Bal / `~475–480 ms` Spd** on `P4096`.
2. **Track B (`#602` / `#611` / `#612`):** Stabilize `WR` burst-coalescing so cold peers consistently hit `88,046` (zero `81,765` drops), and triage `#611` / `#612`.
