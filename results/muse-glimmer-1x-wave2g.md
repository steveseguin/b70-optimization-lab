# Muse Glimmer 1.5 (`UD-Q5_K_XL`, 1× Arc Pro B70) — Wave-2G Receipt

- **Binary:** `c23905339406088facd5204cbf5ec5e213ab0a885d95ad47471836229341e241` (baseline Wave-2F `4e45f8694c8b...`)
- **Scope:** `muse_tu.o` ONLY (`muse_glimmer_{kq_int8,q8p_int8,norm_fast,gqa16_decode,graph}.hpp`, `test_muse_2g_m32_p32_gpu.cpp`, `test_muse_2f_gu_down_p32_gpu.cpp`, `test_muse_2d_q8p_int8_gpu.cpp`)
- **Build & Spill Audits:** `7/8` cached TUs reused (`muse_tu.o` only), `images=63`, `kernels=5685 (+30)`, `spills=19 (+0)`, `private_kernels=19 (+0)`, `thread_buffer_kernels=44 (+0)`, `new_or_changed=[]`, raw `audit.py {'kernels': 591, 'bad': 0}`.

## Key Changes
1. **True cold-DRAM `WK` re-sweep & `Q8_0_P qkv WK=4` (default win):** Replaced Wave-2F's `q8p::split_ks` (`t8.run` bug showed `>1 TB/s`) with `kq::wide_norm(width, K) ? 2 : 4` (required `K`, no default `=0`), boosting live `qkv_gate` **`449.2 → 458.0 GB/s` (`5.991 → 5.876 ms/step`, `-0.115 ms/step`)** and **`df2_spd` to a new record `120.376 tok/s` (`math 193.842`, `wall 47.961 ms/step`, `launches 532.0`)**.
2. **Universal `ToScratch32` (`B70_MUSE_KQ_P32_ALL=0` default, `1` opt-in) + 1-fold `MT=4, WM=1` (`M=17..32`):** Full `p32` input support across `PostNormKernel<ToScratch32>`, `EsimdGqa16MergeGateQuantKernel<ToScratch32>`, `AttnGateKqQuantKernel<ToScratch32>`, `kq::SplitKernel`, and `q8p::Q8SplitKernel` (`1.60–1.71×` lower `relL2` plain, `2.24–2.40×` lower heavy-tailed across `Q5_K`/`Q6_K`/`Q8_0_P`), plus vectorized `next16` + 64B `block_store<float, 16>` tail-zeroing in `ToScratch`/`ToScratch32` (cut opt-in `p32` `post_norm_add` `2.780 → 2.296 ms` and `wall` `52.556 → 52.110 ms`; remaining `~1.5 ms` is scalar stride-`pad` scale stores, logged for follow-up). Default `0` keeps `p256` on `qkv`/`wo`/`gate_up`/`head` + `p32` on `down` (`fuse_gu_down=1`).
3. **Opt-in `B70_MUSE_WIDE_TREE=1` on `UD-Q5_K_XL` (default `0`, `0 B` default VRAM delta, `+14 MiB` opt-in):** Unlocked `all_kq` (excluding unsupported `Q8_0_P` fused `gate_up`, per-format `min_M` gating, allowing raw `Q5_K` `N=256` `wk`/`wv`). Wide tree raised `math` `tok/step` to `9.44–10.20` (`+12%` vs `9.11`), while `M=32` `gate_up` (`23.5–25.7 ms`, `386–422 GB/s`) remains the blocker (`1.257×` cold-DRAM projection ratio).

## Audits (0 P0s)
- **Codex Astra 6.3 `xhigh` cumulative W2E+W2F+W2G sweep:** `FIX-FIRST` (`0 P0 / 3 P1 / 4 P2`) — folded all P1s (`kq::int8_ok` weight-overlap check, `all_kq` excluding `Q8_0_P` fused `gate_up`, `ScratchTag::holds` non-null guard) and clean P2s (`q8p::split_ks` required `K`, per-format `min_M` gating).
- **Carbon Pro Wave-2G audit:** `FIX-FIRST` (`0 P0 / 1 P1 / 4 P2`) — folded `q8p::split_ks` + `test_muse_2d_q8p_int8_gpu.cpp:466` and comment/log clarity.
- **Post-fix standalone `final3`:** `GPU_MUSE_2G PASS checks=3066 failures=0`, `audit.py {'kernels': 519, 'bad': 0}`, `syn.sh bmg rc=0 errors=0 warnings=0`, `lpg rc=0 errors=0`, `NEW_GPU_FAULTS=0`.

## Live Card-0 Results (`UD-Q5_K_XL` + `dflash-Q4_K_M`, `ctx=8192`, `kv=f16`, `effort=low`, `gen=256`, `TOTAL_NEW_GPU_FAULTS=0`)
| Arm | Mean tok/s | Code | Math | Prose | P2048 | P4096 | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| `plain_ll` | `25.252` | `25.260` | `25.257` | `25.239` | `465.1` | `451.8` | 3/3 golden SHAs + P2048/P4096 exact |
| `df2_ll` (`spec=3`) | `49.743` | `49.704` | `59.869` | `39.655` | — | — | 3/3 golden SHAs |
| `df2_bal` (auto) | `106.446` | `97.842` | `160.663` | `60.832` | `2,079.1` | `2,016.0` | `VRAM=22.63 GiB` |
| **`df2_spd` (auto)** | **`120.376`** | `106.079` | **`193.842`** | `61.208` | `2,083.5` | `2,015.1` | **`wall=47.961 ms/step`, `532.0 lnch`** |
| `df2_spd` (`P32_ALL=1`) | `109.115` | `100.127` | `165.240` | `61.978` | — | — | `wall=52.110 ms`, `1.6–2.4×` lower `relL2` |
| `df2_spd` (`WIDE_TREE=1`) | `105.464` | `94.383` | `168.875` | `53.133` | — | — | `VRAM=22.64 GiB` (`+14 MiB`) |

- **Safety:** `O mode 1→0→2→0` (`14e42e803951` ×5), `mid_seq_err == "@@ERR bad_option"`, `code64 == 874876ba89b7`, CLI `17*23=391` PASS, `TOTAL_NEW_GPU_FAULTS=0`.
