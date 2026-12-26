# Muse Glimmer 1.5 (`UD-Q5_K_XL`, 1× Arc Pro B70) — Wave-2J Receipt

- **Binary:** `545f2d0ea4ee7c4e70e2e4d44b5cd1da4118997a55401d041cb1f6c106fc0253` (baseline Wave-2I `3c1d604dfabcbaa0857bdc81f12d9d77b619a0682271550c8f1f5edf3bb7cffa`)
- **Scope:** `muse_tu.o` ONLY (`muse_glimmer_{kq_int8,q8p_int8,tree}.hpp`, `test_muse_2j_down_qkv_sweep_gpu.cpp`)
- **Build & Spill Audits:** `6/8` cached TUs reused (`mla_moe_tu.o` from Wave-29K rebase + `muse_tu.o`), `images=63`, `kernels=5720 (+5)`, `spills=19 (+0)`, `private_kernels=19 (+0)`, `thread_buffer_kernels=44 (+0)`, `new_or_changed=[]`, raw `audit.py {'kernels': 612, 'bad': 0}`.

## Root Cause Solved (`gate_up(kPastL2) → down` Dirty-L2 Accounting)
Wave-2I saw `down` rise `10.671 → 10.973 ms` (`+0.302 ms`) even though `down` never called `past_l2`. Wave-2J's `STAGE dirty` microbenchmark proved **why**: the first `L2=cached` kernel following dirty L2 writes pays ~`3.5 us/MiB` of write-backs. When `gate_up` streams `past L2` (`L1=streaming, L2=uncached`), it avoids evicting those dirty lines and defers the write-back to `down` — **still winning net layer latency** across `1–4M` dirty L2 (`prof_w2j_on 47.402 ms` vs `prof_w2j_gu_off 47.509 ms`, **`-0.107 ms/step`** live on identical golden SHA `6b8fa94bc693`!).

## Key Changes (All with `=0` Env Rollbacks, `0 B` Default Extra VRAM)
1. **Split `B70_MUSE_KQ_STREAM_L2`** into `_HEAD`, `_GU`, `_DOWN`, `_SPLIT` (all default `1`; master `B70_MUSE_KQ_STREAM_L2=0` disables all 4).
2. **`Q5_K down p32 WK=3 + kPastL2`** (`B70_MUSE_KQ_STREAM_L2_DOWN=1`): `78` tiles divide evenly by `3` (`26` each) → cold-DRAM **`167.01 → 160.68 us (568.7 GB/s, 1.039×!)`**, paired `Q5_K→Q5_K dirty 1–4M` **`1.0159–1.0235×`**, live `down` **`10.964 → 10.829 ms (-0.135 ms)`**.
3. **`Q5_K` split `past L2`** (`B70_MUSE_KQ_STREAM_L2_SPLIT=1`, `K <= 8192`): `gate 1.052× (511.9 GB/s)`, `qkv 1.055× (517.6 GB/s)`, `wo 1.007× (483.0 GB/s)`.
4. **`Q8_0_P qkv WK=1`** (`B70_MUSE_Q8P_QKV_KS1=1`): fixes `26 % 4 == 2` tail imbalance → **`65.85 → 63.32 us (514.7 GB/s, 1.040×!)`**, live `qkv_gate` **`5.891 → 5.760 ms (-0.131 ms, 456.8 → 467.1 GB/s)`**.
5. **`Q8_0_P wo WK=1 WN=2 lsc_prefetch_2d`** (`B70_MUSE_Q8P_WO_AHEAD=1`): **`57.71 → 56.46 us (513.1 GB/s, 1.022×)`** (chains `Q8 wo+Q8 qkv`: **`127.85 → 123.36 us, 1.0364×`**).
6. **`L1C = false → 0` cleanup** in `muse_glimmer_{kq_int8,q8p_int8}.hpp`.

## Cumulative Dual Audits — Waves 2H + 2I + 2J (0 P0s)
- **Carbon Pro (`1122e157`):** `FIX-FIRST` (`0 P0 / 0 P1 / 1 P2 / 6 P3`).
- **Codex Astra 6.3 `xhigh` (`task-4424`, `94.8 KB` diff `d008d9dcc7..WT`):** `FIX-FIRST` (`0 P0 / 2 P1 / 4 P2`; zero bugs on live Muse 1.5).
- **All P1/P2/clean P3 fixes folded:** per-matrix `(a.n0|a.n1|a.n2|a.n3) % 32 == 0` guard in `wo_ahead`, `picks` overlap validation in `head_argmax_ok()`, `size_t` group-ID division & `INT_MAX` check in `launch_compact_muse_kv_path_hybrid()`, `i + 64 <= Q::WORDS` in `#ifdef` sweep prefetch, `if constexpr (WK > 1) es::slm_init<SLM>()` + `static_assert(WM>=1 && WN>=1)` in `Q8SplitKernel`, plus `[48, 48]` multi-matrix & `head_argmax_ok` overlap tests.
- **Post-fix `final2`:** **`GPU_MUSE_2J PASS checks=2347 failures=0`**, `audit.py {'kernels': 512, 'bad': 0}`, `syn.sh bmg rc=0 errors=0 warnings=0`, `lpg rc=0 errors=0`, `NEW_GPU_FAULTS=0`.

## Live Card-0 Results (`UD-Q5_K_XL` + `dflash-Q4_K_M`, `effort=low`, `gen=256`, `TOTAL_NEW_GPU_FAULTS=0`)
| Arm | Mean tok/s | Code | Math | Prose | P2048 | P4096 | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| `plain_ll` | `25.248` | `25.257` | `25.249` | `25.238` | `464.2` | `451.0` | 3/3 golden SHAs + P2048/P4096 exact (`20.81 GiB`) |
| `df2_ll` (`spec=3`) | `49.698` | `49.663` | `59.834` | `39.597` | — | — | 3/3 golden SHAs (`22.63 GiB`) |
| `df2_bal` (auto) | `98.744` | `97.337` | `138.293` | `60.603` | `2,071.2` | `2,010.7` | Trajectory shifted due to `WK` sum order |
| `df2_spd` (auto) | `120.421` | `103.864` | `189.529` | **`67.870`** | **`2,092.6`** | `2,019.6` | `math` hit golden `6b8fa94bc693`; **`P2048` ATH** |

### `B70_PROF` Ablations (`df2_spd math 256`)
| Arm | `wall` (ms/step) | `gate_up` | `down` | `qkv_gate` | `df2_draft` | `head` | SHA |
|---|---:|---:|---:|---:|---:|---:|---|
| `prof_all_off` | `47.814` | `18.120` | `10.675` | `5.852` | `5.513` | `1.799` | `137ea453dd44` |
| `prof_w2i_equiv` | `47.668` | `17.774` | `10.964` | `5.891` | `5.423` | `1.774` | `137ea453dd44` |
| `prof_w2j_gu_off` | `47.509` | `18.139` | `10.579` | `5.740` | `5.420` | `1.773` | `6b8fa94bc693` |
| **`prof_w2j_on`** | **`47.402` (ATH)** | **`17.777` (558 GB/s)** | **`10.829` (516 GB/s)** | **`5.760` (467 GB/s)** | **`5.420`** | **`1.774`** | `6b8fa94bc693` |

- **Safety:** `O mode 1→0→2→0` (`14e42e803951` ×5), `mid_seq_err == "@@ERR bad_option"`, `code64 == 874876ba89b7`, CLI `17*23=391` PASS, zero stderr warnings/recomputes, `TOTAL_NEW_GPU_FAULTS=0`.
- **Next (Pivot to Tier 1–4 Step-Function Roadmap!):** Baseline profile `DF2 Bal` / `Wide-DDTree M=32` / `Plain LL P2048` / `DF2 LL spec=3,7,15` / `16K` Hybrid vs FP16, then launch **Wave-2K Step-Function Muse Design Scout**.
