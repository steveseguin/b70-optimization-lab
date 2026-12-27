# Muse Glimmer 1.5 (`UD-Q5_K_XL` + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M`, 1× Arc Pro B70 BMG-G31) — Wave-2AC Receipt

models: opus=exact-team-coop-ablation(killed-x0.996)+fa2-q8q-ablation(killed-x1.002) kimi=k3.1-pro(simtxmx-nc2+fa2-v4-ablation-K-none-1.18x)+k3.2-flash(trackC-ood+astra-fixes+receipt) astra=xhigh-cumul(2AA-2AB)+high-audit(2AC) carbon=scout(2AD)+audit(2AC)

- **Date:** 2026-12-26 (UTC), host `steve-b70s`, `1x Arc Pro B70` card 0 (BMG-G31, PCI `0000:43:00.0`)
- **Title:** Audit-hardening wave — all Astra `xhigh` cumulative (Waves 2AA–2AB) + final dual-audit (`Astra high` + `Carbon Pro`) signed-zero / sentinel / NaN / test fixes folded across 3 headers and 3 GPU tests (**0 new kernel features shipped**); **4 high-rigor hypotheses killed cleanly** (`ExactTeamKernel` `0.996x`, `FA2 Q8Q` `1.002x`, `SimtXmxAhead NC=2` `0.69x–0.99x`, `FA2 Q8 S8 V4` `0.861x`) with patches archived in `/tmp/w2ac_*_cand.patch`; Track C 12-prompt OOD matrix keeps `WIDE_TREE=0, TOPK=0` default (`0 B` extra VRAM); `scores32` sub-ablation finds **`K-none 1.180x` (`-1.692 ms`)**, pointing Wave-2AD at **`FA2-128 Q8` Cooperative K-in-SLM (`20 KiB/WG`)**.
- **Base HEAD:** `79821b203d` (`79821b203d3827a050ae67029de819bcc25e1832`, Wave-2AB commit `muse-glimmer(1x): Wave-2AB 0-ULP SimtXmx M=16 Mode1/2 + FA2-128 Q8 S8 V3 kFold`) on `main`. Wave-2AC code/test changes remain **uncommitted** in the working tree.
- **Binary:** final dual-installed binary (`arcane/build/b70_engine` and `/home/steve/.local/bin/b70_engine`) sha256 `d1e52affa6dfb79ef06cbabbdc20f3d5f9643daad88f7f3df527f9975f9bb2d9` (`268,167,160` bytes, both `sha256sum`-verified identical). Baseline Wave-2AB binary sha256 `2ca51c06b67c4e054bdeac9870cf4c50e335ed49727815ed1d214ceed57626ef`.
- **Build:** `B70_REUSE_OBJ=1 bash arcane/scripts/build.sh` (`BUILD_RC=0`, `781s`); rebuilt `muse_tu.o` and `qwen4_tu.o`, reused the other 6 TUs.
- **Scope:** **9 wave files total** — strictly **6 code/test files** (`muse_glimmer_{fa2_128,kq_int8,q8p_int8}.hpp` + `test_muse_{2aa_fa2_bq16,2d_q8p_int8,2r_simtxmx}_gpu.cpp`; `git diff --stat` = `6 files changed, 191 insertions(+), 113 deletions(-)`, all 6 `M`, no untracked code/test files) plus **3 receipt files** (`results/muse-glimmer-1x-wave2ac.{json,md}` and `CURRENT.md`). Production `.hpp` edits are audit fixes and comments only; all killed performance candidates were reverted and are not in the tree.
- **Zeinfo (`/tmp/wave2ac_zeinfo_diff.json`, `arcane_zeinfo.py --baseline`):** `images=64`, `kernels=5974`, `spills=19`, `private_kernels=19`, `thread_buffer_kernels=44`, `new_or_changed=[]` (`0` new spills, `0` new private-memory kernels, `0` new thread-buffer kernels vs Wave-2AB baseline `2ca51c06…`, which had `images=64`, `kernels=5965`, `spills=19`, `private_kernels=19`, `thread_buffer_kernels=44`). **0 new spills.**
- **Structured receipt:** [muse-glimmer-1x-wave2ac.json](muse-glimmer-1x-wave2ac.json) (prior wave: [muse-glimmer-1x-wave2ab.md](muse-glimmer-1x-wave2ab.md) / [muse-glimmer-1x-wave2ab.json](muse-glimmer-1x-wave2ab.json)).

## Audits Folded (Astra `xhigh` Cumulative 2AA–2AB + Final `Astra high` + `Carbon Pro` Dual-Audit)

### Production headers (signed-zero parity & sentinel fixes only; no new kernel features)

- **`muse_glimmer_kq_int8.hpp` (P1.1 signed-zero parity):**
  - `SimtXmxKernel` (`:504`): unconditional `v1 = v1 + 0.0f;` after the halving reduction tree (matches `GemvMRKernel` null-bias add, turning negative-underflow `-0.0f` into `+0.0f`).
  - `SimtXmxAheadKernel` (`:781`): unconditional `v1 = v1 + 0.0f;` (removed `if constexpr (Mode != 0)` so `Mode=0` gets it too).
  - IGC `mad` quiet-NaN commutativity documentation notes added at `:446-447` and `:670-671`.
- **`muse_glimmer_q8p_int8.hpp` (Astra final P1.1):** `if constexpr (WG_SG == 16) y = y + 0.0f;` in `SimtQ80PKpar<...,16,...>` (`:566`); `WG_SG == 8` already added `+ 0.0f` above, matching `GemvKParKernel` null bias.
- **`muse_glimmer_fa2_128.hpp` (P2.3):** `q8s8::kNone = std::numeric_limits<float>::lowest();` (`:828`, replacing `-1.0e38f`) so extreme finite negative scores (`-1.7221e38`) remain strictly above the "unseen key" sentinel.

### Test hardening

- **`test_muse_2d_q8p_int8_gpu.cpp`:**
  - **P2.1 wide-family underflow:** `N=528, K=1280`, `M=4,6,7,8,11,16,22,23,24`, `force_cols=0,1,2`, exact `+0.0f` bits check.
  - **Astra final P1.1 narrow `SimtQ80PKpar<16>` underflow:** `N=128, K=6656`, `M=1,2,4,8,16`, FP16 scale `0x0001`, 16×`-1` + 16×`0` codes, `X=2^-126` (genuine `-0.0f` → `+0.0f` stimulus).
- **`test_muse_2aa_fa2_bq16_gpu.cpp`:**
  - P2.4 tolerance `1e-8 * den`; extreme `-1.7221e38` score eligibility test; `ROW=0` interior sentinel check.
  - Fixed P2.1 genuine `see[r]==0` tile test: `M=16, pos=64, swa=26`, distinguishable `V=3` on key 71 and `V=5` on key 79 with exact per-row expectation (so an accidentally-visible blind row produces wrong output rather than passing by uniform-`V` coincidence).
- **`test_muse_2r_simtxmx_gpu.cpp`:**
  - P2.2 full-lane Q5_K/Q6_K negative-underflow fixtures (`N=16384,256`, `M in {1,5,7,8,9,12,16,17}`, all 4 tunes `2Q/2S/2W/2AB`).
  - Strict unconditional `memcmp==0` on `edge in {0,1,2,3,6}`; element-wise finite/Inf/signed-zero/NaN-class parity on `edge in {4,5}` with tightened quiet-NaN predicate `(bits & 0x7fc00000u) == 0x7fc00000u`.
  - IGC `mad` quiet-NaN commutativity documented empirically on synthetic FP16 NaN-weight collisions: `fma(s,p,v)` gave `770` diffs and `fma(p,s,v)` gave `867` diffs on `Q6_K edge=4/5` (affects only quiet-NaN sign/payload, never finite, Inf, or signed-zero results). Updated stale comments at lines `5` and `282`.

## Standalone Card-0 Verification (`0` new spills, `0` failures)

| Test & binary args | `.ze_info` / spills | Verdict |
|---|---|---|
| `test_muse_2aa_fa2_bq16_gpu.cpp` (`/tmp/w2ac_2aa_final_ze.txt`, `sha256 5b57722f…`) | **0/0/0** spills / private / thread buffers (10 kernels) | **`PASS checks=3644 failures=0`** (`/tmp/w2ac_2aa_final_verify.log`) |
| `test_muse_2d_q8p_int8_gpu.cpp` (`-DQ8P_PART=1 --only exact`; `/tmp/w2ac_2d_final_ze.json`, 2,483 kernels) | **`0` Muse/Q8P/SimtXmx spills** (3 pre-existing non-Muse spills: `MoeGroupedIQuantXmxFastKernel<22,6,8,true>` 192 B, `GemvMRKernel<1014,8,2>` 2880 B, `GemvMRKernel<1014,7,2>` 896 B) | **`GPU_MUSE_2D_PARTIAL PASS checks=2071 failures=0`** (`/tmp/w2ac_2d_final_run.log`; all 5 `AHEAD/FAST` child combos `143/143` `neg_zero_inputs=445026`; exact phase `1,077,798` `neg_zero_inputs`, `0-ULP: yes`) |
| `test_muse_2r_simtxmx_gpu.cpp` Q6_K (`-DMUSE_2R_ONLY=GGML_Q6_K`; `/tmp/w2ac_2r_q6_final_ze.json`, 1,691 kernels) | **`0` Muse/SimtXmx spills** (same 3 pre-existing non-Muse spills) | **`GPU_MUSE_2R PASS checks=4167 failures=0`** (`/tmp/w2ac_2r_q6_final_verify.log`; `rows=62560`, `nan_payload_diffs=3827124`; ref `NaN +1979094 -3280409, Inf 1726530, zero +88416 -0`) |
| `test_muse_2r_simtxmx_gpu.cpp` Q5_K (`-DMUSE_2R_ONLY=GGML_Q5_K`; `/tmp/w2ac_2r_q5_final_ze.json`, 1,691 kernels) | **`0` Muse/SimtXmx spills** (same 3 pre-existing non-Muse spills) | **`GPU_MUSE_2R PASS checks=4167 failures=0`** (`/tmp/w2ac_2r_q5_final_verify.log`; `rows=62560`, `nan_payload_diffs=6560430`; ref `NaN +1696742 -3976038, Inf 673226, zero +5344 -0`) |

*Note on `nan_payload_diffs`:* expected and permitted **only** on `edge in {4,5}` synthetic FP16 NaN-weight collisions due to IGC `mad` operand commutation of quiet-NaN sign/payload; finite, Inf, signed-zero, and non-NaN-edge outputs are bit-exact (`memcmp==0`).

## Live Card-0 Smoke & Parity (`/tmp/wave2ac_live_smoke.json`, `/tmp/w2ac_live_smoke.log`)

Verdict **`WAVE2AC_LIVE_SMOKE_PASS`** (`all_pass=True`, `failures=[]`), **`TOTAL_NEW_GPU_FAULTS=0`** (`total_new_gpu_faults=0`, `fault_hits=[]` in every case and in safety), **`DMESG_NEW_FAULTS=0`**. Engine `/home/steve/llm-optimizations/arcane/build/b70_engine`; 5 server sections + safety + CLI; `load_s` `7.21–8.42 s`.

- **`plain_ll`** (`lossless`, `kv=f16`, `ctx=8192`): **5/5 golden SHAs exact** — `code=dfddca5525e4` (`22.457 tok/s`), `math=6b8fa94bc693` (`22.462 tok/s`), `prose=2876ef1b54c0` (`22.46 tok/s`), `P2048_prose=72bbf20b2ce6`, `P4096_prose=e3e04cea2f5e`. `load_s=7.21`.
- **`df2_ll_s15` `V2=1` vs `V2=0` parity** (`lossless`, `kv=f16`, `ctx=8192`, draft on, `spec=15`, `B70_MUSE_DDTREE=1`, `B70_MUSE_KQ_SIMTXMX_V2=1` vs `0`, `math_g128` `n=128`): **`bit_identical=True`**, both arms `sha12=41873888adcf` (full sha256 `41873888adcfbea304108995a6f51a2eedab0e57c7a5ffa269595b52fd409193`); decode `V2=1` `86.81 tok/s` (`86.808`, `load_s=8.17`) vs `V2=0` `84.7 tok/s` (`84.704`, `load_s=8.18`) — confirming Wave-2AC `+0.0f` and header edits preserve Wave-2AB `2AB` bit-exact output.
- **`df2_spd_m16`** (`speed`, `kv=f16`, `WIDE_TREE=0`, `m16_base` default): **`df2_spd_m16_meanD=109.727 tok/s`** (`code 94.559`, `math 172.78`, `prose 61.842`). `load_s=8.24`.
- **`q8_p32k`** (`speed`, `--kv q8_0`, `ctx=131072`, `P32768`, `B70_MUSE_HYBRID_KV=1, B70_MUSE_HOST_EMBED=1`): **`sha12=495989c4e978`** (`exact_match=true`), **`prefill_tok_s=1772.35`** (`1772.354` raw; `prefill_ms=18488.41`), decode `26.501 tok/s`. `load_s=8.42`.
- **Safety:** `O mode` sequence `0/1/0/2/0` ×5 runs all `14e42e803951` (`mode0_a/mode0_b/mode0_c`, `mode1`, `mode2` all identical), `code64=874876ba89b7`, `cli_391=true` (`cli_rc=0`), `fault_hits=[]`.

## Track C — 12-Prompt OOD Matrix (`/tmp/w2ac_trackC_ood.json`)

Config: `ctx=8192`, `kv=f16`, `mode=speed`, `effort=low`, `gen=256`, `card=0`, base env `B70_PROF=1, B70_MUSE_FAST_LOAD=1`; 12 prompts spanning standard (`code`/`math`/`prose`) and OOD groups. `all_pass=true`, `failures=[]`, `TOTAL_NEW_GPU_FAULTS=0`.

| Arm | Key env overrides | Overall mean (tok/s) | `std` mean | `ood` mean | `code` / `math` / `prose` mean |
|---|---|---:|---:|---:|---|
| **`m16_base` (KEEP)** | `WIDE_TREE=0`, `TOPK=0` | **`115.44`** (`115.4373`) | `109.83` (`109.8343`) | **`117.30`** (`117.305`) | `100.2027` / `169.6333` / `76.476` |
| `wide32_topk0` | `WIDE_TREE=1`, `WIDE_ADAPT=0`, `TOPK=0` | `111.91` (`111.9109`) | `117.66` (`117.6567`) | `110.00` (`109.9957`) | `99.6328` / `165.3547` / `70.7452` |
| `wide32_topk1_30k` | `WIDE_TREE=1`, `WIDE_ADAPT=0`, `TOPK=1`, `SHORTLIST=30720` | `109.78` (`109.7832`) | `108.32` (`108.3197`) | `110.27` (`110.271`) | `95.4742` / `166.3907` / `67.4845` |
| `wide32_topk1_49k` | `WIDE_TREE=1`, `WIDE_ADAPT=0`, `TOPK=1`, `SHORTLIST=49152` | `111.99` (`111.9857`) | `115.56` (`115.5647`) | `110.79` (`110.7928`) | `98.6347` / `165.4607` / `71.8618` |

**Decision:** **Keep `WIDE_TREE=0, TOPK=0` default (`m16_base`).** It wins overall (`115.44` vs `111.91 / 109.78 / 111.99`) and OOD (`117.30` vs `110.00 / 110.27 / 110.79`), with **`0 B` extra default VRAM** (no wide tree and no extra shortlist weights). Track C hypothesis is closed.

## 4 Killed High-Rigor Hypothesis Ablations (patches archived in `/tmp/w2ac_*_cand.patch`)

All 4 candidates failed their performance/accuracy gates and were **not adopted** (reverted cleanly; production headers carry audit fixes only).

1. **Track A — `SimtXmxAheadKernel NC=2` column-tile `x`-reuse (Kimi K3.1 Pro):** **KILLED** — **`0.69x–0.99x` across 19/19 Q5_K/Q6_K cells** despite **`0` spills**. Patch: `/tmp/w2ac_trackA_cand.patch`.
   - **Bonus note (retained as optional small Wave-2AD candidate, not shipped):** finite-header 12-round ABBA showed `Q5_K Mode=1 (NC=1, M=11..15)` gives **`+2.9%–4.8%`** (`down M=12 +6.9%`, `head M=12 +3.1%`, `0` spills, `0-ULP` OK).
2. **Track B — `FA2-128 Q8Q` single-byte `int8_t Q` (Claude Opus 5.6 `--effort high`):** **KILLED** — **`1.002x` guarded / `1.043x` unguarded @ 64K vs V3**, with `relL2` **`2.0x–2.3x` of V3**, `0/0/0` spills. Patch: `/tmp/w2ac_trackB_cand.patch`.
3. **Track 1 — `ExactTeamKernel` 16-thread cooperative staging + `KC=128/256/32` (Claude Opus 5.6 `--effort high`):** **KILLED** — **`0.996x` best** (`KC=64 NB=3 2-piece`), `KC=128` `0.911x–0.927x`, `KC=256` `0.676x`, `0/0/0` spills, `1394/1394` bit-exact. Patch: `/tmp/w2ac_exact_team_cand.patch`. **Finding:** bottleneck is the **consumer loop (`~123/183 TF/s`)**, not staging.
4. **Track 2 — `FA2-128 Q8 S8 V4` `h`-outer double-buffer (Kimi K3.1 Pro `--thinking max`):** **KILLED** — **`0.861x`** (`12.709 ms` vs V3 `10.944 ms`), `thread_buffer_kernels=2`. Patches: `/tmp/w2ac_fa2_v4_cand.patch` and `/tmp/w2ac_2aa_v4_cand.patch`.

### `scores32` Sub-Ablation Key Discovery (`/tmp/w2ac_abl_bench.log`, `M=512, pos=65536`)

Clean `0` spill / `0` private / `1` thread-buffer ablation binary (`/tmp/w2ac_abl_ze.txt`, 20 kernels; thread buffer from `load1-early`):

| Variant (removed / changed piece; output wrong by design where removed) | Latency (ms) | Min (ms) | vs `V3` |
|---|---:|---:|---:|
| `V3` (baseline) | `11.079` | `10.955` | `1.000x` |
| **`K-none` (K loads removed)** | **`9.387`** | `9.297` | **`1.180x` (`-1.692 ms`)** |
| `SLM-hi-none` | `11.840` | `11.756` | `0.936x` |
| `SLM-lo-none` | `11.230` | `11.092` | `0.987x` |
| `DPAS-hi-none` | `10.470` | `10.415` | `1.058x` |
| `DPAS-lo-none` | `11.146` | `11.072` | `0.994x` |
| `scales-none` | `11.076` | `10.915` | `1.000x` |
| `load1-early` | `18.417` | `17.636` | `0.602x` |
| `K-cached` | `10.971` | `10.536` | `1.010x` |
| `K-stream` | `11.083` | `10.640` | `1.000x` |
| `K-uncached` | `15.830` | `15.493` | `0.700x` |
| `fp16` | `13.476` | `12.985` | `0.822x` |

**Takeaway:** Removing K loads is worth **`1.180x` (`-1.692 ms`)**, whereas cache hints (`K-cached` `1.010x`, `K-stream` `1.000x`) or uncached K (`0.700x`) do not capture it. This points directly to **Wave-2AD `FA2-128 Q8` Cooperative K-in-SLM (`20 KiB/WG`)**.

## Wave-2AD Queue

1. **Primary — `FA2-128 Q8` Cooperative K-in-SLM (`20 KiB/WG`):** stage K cooperatively in SLM once per WG, eliminating **`8x` redundant K loads across 8 threads/WG**. Backed directly by `K-none 1.180x` / **`-1.692 ms`** at `M=512, pos=65536` (`20 KiB/WG` SLM budget; must hold `0` spills and `0` thread buffers).
2. **Secondary:**
   - `ExactTeamKernel` consumer-loop activation-load / L1 profiling to close the **`123 → 183 TF/s`** compute gap (staging is already not the bottleneck).
   - Optional small **`0-ULP`** bonus: `Q5_K Mode=1 (NC=1, M=11..15)` (`+2.9%–4.8%` in finite-header 12-round ABBA, `down M=12 +6.9%`, `head M=12 +3.1%`, `0` spills, `0-ULP` OK) — screen on microbenchmarks and exactness checks before any wider gate.

*Receipts pass was strictly CPU-only: it edited only `results/muse-glimmer-1x-wave2ac.{json,md}` and prepended this wave's entry to `CURRENT.md` (Wave-2AB and all older entries untouched). It ran no `icpx`/`ocloc`, `b70_engine`, or GPU tests and no git `commit`/`push`/`checkout`/`reset` commands (only read-only `git diff`/`log`/`status`/`rev-parse` and `sha256sum`/`stat`).*
