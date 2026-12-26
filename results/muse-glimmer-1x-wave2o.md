# Muse Glimmer 1.5 (`UD-Q5_K_XL` + `dflash-Q4_K_M`, 1× Arc Pro B70) — Wave-2O Receipt

models: opus=df2-wiring+ddtree-graft kimi=k3.1-pro(df2-head-topk)+k3.2-flash(tests+runner+receipts) astra=high-audit carbon=scout+audit

- **Date:** 2026-12-26 (UTC), host `steve-b70s`, `1x Arc Pro B70` card 0
- **Title:** DFlash-2 `df2_head` Top-K Shortlist (`B70_MUSE_DF2_HEAD_TOPK`, opt-in) + DDTree Fixed-Budget Fill (`B70_MUSE_DDTREE_FILL`, opt-in) + CPU N-Gram Graft (`B70_MUSE_DDTREE_GRAFT=1`, default ON)
- **Final binary:** `bc84fc00d7555ab8d58a5d5f471f8a70b411f9f0562fe6e6fc6d9313a038a02f` (`244M`, dual-installed to `arcane/build/b70_engine` and `~/.local/bin/b70_engine`)
- **Live-matrix binary:** intermediate `ad5027988c77ee522d1c10f928b2c1190bc42ff01cf47694bd0107517aed0db3` (full 21-case matrix and full-vocab GRAFT × FILL matrix; `zeinfo` baseline)
- **Scope (`muse_tu.o` ONLY for `b70_engine`):**
  - `arcane/src/models/muse_glimmer_kq_int8.hpp`
  - `arcane/src/models/muse_glimmer_dflash_host.hpp`
  - `arcane/src/models/muse_glimmer_dflash.hpp`
  - `arcane/src/models/muse_glimmer_graph.hpp`
  - `arcane/tests/test_muse_2o_ddtree_graft_cpu.cpp` (new)
  - `arcane/tests/test_muse_2o_df2_head_topk_gpu.cpp` (new)
- **Build & Binary Audits:** incremental build `BUILD_RC=0 SECS=632` (`7/8` TUs reused, `muse_tu.o` only); `syn.sh lpg` `SYN_RC=0`; `arcane_zeinfo.py --baseline` (vs `ad502798…`) `images=62`, `kernels=5780`, `spills=19 (+0)`, `private_kernels=19 (+0)`, `thread_buffer_kernels=44 (+0)`, `new_or_changed=[]`; raw `audit.py` on `b70_engine`: `{'kernels': 638, 'bad': 0}`.

## Shipped Flags & Defaults (in `bc84fc00…`)

| Flag | Default | Status / Effect |
|---|---|---|
| `B70_MUSE_DF2_HEAD_TOPK` | `0` | **Opt-in OFF.** Contiguous BPE-prefix row shortlist + Top-K; `SHORTLIST=0` routes to `kq_head_` + `df2_topk`. Loses E2E due to vocab distribution (below). |
| `B70_MUSE_DF2_HEAD_SHORTLIST` | size env (e.g. `30720`/`49152`) | Shortlist row count when `DF2_HEAD_TOPK=1`; `0` = full `kq_head_` + `df2_topk` path. |
| `B70_MUSE_DDTREE_FILL` | `0` | **Opt-in OFF.** Fixed-budget tree fill; `f1` regressed `math` `-1.5%` on `wide32`. |
| `B70_MUSE_DDTREE_GRAFT` | `1` | **Default ON.** CPU n-gram graft branch; gated on `Lossless` mode off / `graft_on` safety checks, `0-ULP` under target verify. `+15.2%` code on shortlist `wide32`, `+2.3–2.5%` code on full-vocab `wide32` (`110.10→112.61`, default `112.54`), neutral on `m16`/`bal`. |

## Dual Read-Only Audits (`0 P0` on both; all P1/P2/P3 fixes folded)

- **Shared P1 (`priv=33280 tb=True`):** caused by a by-value array copy lambda capturing/copying large tree state into kernel argument storage; **fixed by replacing the by-value array copy lambda with an ordered `q.memcpy` from caller-owned stable host storage**.
- **Carbon Pro (`48674cd8`):** `FIX-FIRST` (`0/1/2` + minor `P3`s).
- **Codex Astra 6.3 `high` (`task-5827`):** `FIX-FIRST` (`0/1/5/3`); independent simulations ran **`177,146` n-gram** cases and **`55,800` randomized graft/tree** cases with **`0` failures**.
- **Folded fixes (all P1/P2/P3):**
  - `kPastL2` via `past_l2(Q::TYPE, a.M, stream_l2_env().head)`
  - `kq_min_m_` and `kq_use_p32` guards
  - `Lossless` `graft_on` gate (Graft disabled in Lossless)
  - deferred `parse_df2_shortlist`
  - `SHORTLIST=0` routes to `kq_head_` + `df2_topk`
  - startup tree-fill log checks `wide_tree_active`

## Standalone Tests (Card 0)

- **`test_muse_2o_ddtree_graft_cpu`:** `PASS checks=841 failures=0` (`66/66` pre-2O reference cases byte-exact).
- **`test_muse_2o_df2_head_topk_gpu`:** `PASS checks=100 failures=0`, `audit.py {'kernels': 394, 'bad': 0}`.
- **`Q5_K` `M=15` head cold-DRAM ABBA vs `SplitFull` (`~1809 us`, `511 GB/s`):**

| Shortlist `V_base` | Delta rows | Top-K head (`us`) | Speedup vs `SplitFull` | Speedup w/ `df2_topk` (`~98 us` at `32768`) | Effective GB/s |
|---|---:|---:|---:|---:|---:|
| `32768` | `+128` | `523.6` | `3.418x` | `3.605x` | `304.3` |
| `49152` | `+128` | `581.5` | `3.113x` | `3.282x` | `402.9` |
| `65536` | `+128` | `817.5` | `2.212x` | `2.332x` | `378.3` |
| `202048` | `+0` | `1957.5` | `0.924x` | — | — |

## Key Empirical Discovery — Why `DF2_HEAD_TOPK` Ships Default `0`

- Muse Glimmer 1.5 uses an **`o200k_base`-style `202K` vocabulary** (not a GPT-2 `50K` vocab): **`9.2–13.1%`** of everyday math/code/prose tokens have IDs **`>= 49152`**, and **`8.3–11.3%`** have IDs **`>= 65536`**.
- Contiguous BPE-prefix shortlists do cut `df2_head` sharply: from `1.73 + 0.10 ms` (`head` + `topk`) down to **`0.34 ms` at wave-aligned `30720`** (`5.38x`, confirming the 2048-thread tail-wave cliff vs `32768` at `0.48 ms`) and **`0.53 ms` at `49152`**.
- Despite the kernel win, excluding tail IDs drops accepted draft tokens: **E2E tok/step fell `-4.1%` to `-18.3%` across all modes**.
- **Decision:** keep `B70_MUSE_DF2_HEAD_TOPK=0` (opt-in) until paired with a **real frequency-ranked row-ID table** rather than a contiguous prefix.

## Live Card-0 Matrix (`ad502798…`, `B70_PROF=1`, `gen=256`, `ctx=8192`, `kv=f16`)

### Shortlist & Fill/Grant Matrix Highlights
- **Wide32 shortlist `49152` (`B70_MUSE_WIDE_TREE=1`):** `TOPK=0,FILL=0,GRAFT=0` mean `111.502` (`code 109.749 / math 166.42 / prose 58.338`); shortlist `TOPK=1,S=49152,FILL=0,GRAFT=0` drops to `91.114` (`code 82.182`); turning `GRAFT=1` on top of shortlist lifts `code` **`82.182 → 94.654` (`+15.2%`)** and mean `91.114 → 94.807`.
- **Full-vocab `wide32` (`TOPK=0,S=0`):** `GRAFT=0→1` mean `111.752 → 112.103` (`code 110.10 → 112.61`, **`+2.28%`**; final default-env binary measured `wide32` mean `112.025` and `code 112.537` — **`+2.3–2.5%` code** across runs). `FILL=1` (`GRAFT=0`) gives mean `110.789` and regresses `math` **`166.722 → 164.220` (`-1.50%`)** vs `FILL=1,GRAFT=1` mean `111.632`.
- **`m16` Speed (`TOPK=0`):** `GRAFT=0→1` neutral (`109.740 → 109.719` mean; `code 94.612 → 94.593`).
- **`bal` (`TOPK=0`):** `GRAFT=0→1` neutral (`114.253 → 114.199` mean; `code 97.635 → 97.547`).
- **Lossless `df2_ll` (`s7` / `s15` on `math_g128`):** `TOPK=1,S=0` is neutral and SHA-identical (`62.82` / `60.633 D`, `tok/step` `5.52` / `9.07`); `S=49152` drops `tok/step` to `5.08` (`59.848 D`) and `7.06` (`49.849 D`) while all Lossless SHAs remain exact (`41873888adcf`).
- **Full matrix result:** `WAVE2O_LIVE_ALL_PASS` (`failures=[]`, `all_pass=true`, `total_new_gpu_faults=0`).

### Safety (`ad502798…` full matrix)
- `O mode` sequence `0/1/0/2/0` ×5: every SHA `14e42e803951`.
- `code64`: SHA `874876ba89b7`.
- CLI `17*23=391`: `cli_391=True` (`rc=0`).
- `TOTAL_NEW_GPU_FAULTS=0`.

### Sampled Baseline (`--temp 0.7 --top-p 0.95`, `seed=42`, 3 prompts, full vocab)
- Measured in `/tmp/wave2o_sampled_only.json`: `code 96.377`, `math 205.215`, `prose 59.333` → **mean `120.308 tok/s` vs greedy `109.740 tok/s`**.
- `pick -> df2_commit` gap: **`0.889 ms/step`** (`888.73 us` avg).
- Note: in `/tmp/wave2o_fullvocab_sampled.json`, the trailing combined-session `spd_sampled_t0_g0` arm hit engine `@@ERR bad_sampling reset sequence before changing sampling` (harness sequence-order error, `0` GPU faults); the clean 3-prompt standalone run above supplied the sampled baseline.

## Final Default-Env Live Verification (`bc84fc00…`, `env={}` unless noted)
- Startup banner: `[Muse] DFlash-2 df2_head_topk: off, shortlist unused, tree fill off, graft on`.
- **`plain_ll` 4/4 Lossless `0-ULP`:** `code/math/prose` decode `22.489 / 22.495 / 22.487 D` (SHAs `dfddca5525e4` / `6b8fa94bc693` / `2876ef1b54c0`); `P2048_prose_check` prefill **`790.651 tok/s`** (`~790.7 tok/s`), exact SHA **`72bbf20b2ce6`** (`p2048_prose_ok=true`); original `P2048` prompt (`toks['code']`) SHA `5d042889ac77`, prefill `808.697 tok/s`.
- **`df2_ll_s3` 3/3 Lossless `0-ULP`:** `code/math/prose` `48.634 / 57.724 / 38.120 D` (mean `48.159 D`, SHAs exact `dfddca5525e4` / `6b8fa94bc693` / `2876ef1b54c0`).
- **Default Speed / Balanced:** `df2_bal` mean `114.283 tok/s` (`97.633 / 185.545 / 59.672`); `df2_spd_m16` mean `109.697` (`94.591 / 172.692 / 61.808`); `df2_spd_wide32` (`B70_MUSE_WIDE_TREE=1`) mean `112.025` (`code 112.537`, `tok/step 6.377`).
- `failures=[]`, `TOTAL_NEW_GPU_FAULTS=0`.

## Next (Wave-2P)
- **Rank #1:** native `s8xs8`/`s8xu8` XMX DPAS + hardware `D8-VNNI` for `Q8_0` global KV (`FA2-128` + `GQA16 Split-K`), targeting **`2.5–4.3x`** in `hyb_64k_p16k` / `256K`.
