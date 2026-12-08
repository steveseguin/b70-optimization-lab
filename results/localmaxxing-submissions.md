# LocalMaxxing Submissions

## Current Public Reference By Model Or Lane

This hand-maintained index is navigation for actual public submissions. The
chronology below is the immutable audit history; model packets remain the source
for verified results that have not been submitted.

Historical fixed-first-100-token rows used the repository's legacy
100-event/99-interval calculation unless explicitly qualified otherwise.
Those approved receipts remain immutable. New submissions are required to use
the conventional 99-interval field.

> **User disposition recorded 2026-08-23:** preserve the Qwen3.8 MTP5
> `101.922` and MTP4 `100.497` throughputs as measured observations of their
> exact margin-on configurations. The audit below still controls their evidence
> boundary: the output-changing margin invalidates the published exactness and
> quality interpretation, and the copied command has the wrong scratch flag.
> No upstream amendment or withdrawal is authorized. Their ultimate public
> disposition remains a human decision; do not erase the speeds or silently
> treat them as margin-free promotion-grade records.

> **🛑 WITHDRAWAL RECOMMENDED, 2026-08-20 — the two Qwen3.8 INT4 records were
> measured with a setting that changes model output.**
>
> Records `cmszbkxco0e11ms01l2rixxbt` (MTP5, 101.922) and
> `cmszarna10e0nms0103hv0tve` (MTP4, 100.497) both ran with
> `VALIDATION_DETERMINISTIC_GREEDY_MARGIN=0.03125`.
>
> That setting does **not** break ties — it emits the **lower token ID** whenever
> the top-1/top-2 logit gap is anywhere in `(0, 0.03125]`, regardless of whether
> the values are equal (`vllm/v1/sample/sampler.py:44-66`). It also governs the
> MTP verifier, so it applies at every verified position.
>
> **Measured, single-variable, on arms whose `identity.env` differ only in this
> field:**
>
> | comparison | prompts byte-identical |
> | --- | ---: |
> | margin ON vs ON (control) | **25/25** |
> | margin OFF vs ON | **7/25** |
> | margin OFF vs ON (2nd control arm) | **7/25** |
>
> Turning it off changes generated text on **18 of 25 prompts**. The control
> proves the harness is reproducible at 25/25, so those divergences are the
> margin's.
>
> **The quality gate could never have caught this.** The Qwen3.8 quality baseline
> was itself generated with the margin on
> (`qwen38-qualitybaseline-clean-mtp3-fast-25-spec-e-20260818/run/identity.env:189`),
> so it compared margin-on against margin-on. The suite also generates only ~45
> tokens, far too few to detect the measured flip rate.
>
> At real fp16 logit magnitudes (median |top-1| ≈ 22.75) the margin is **2–4 ULP**
> wide, not 1, and the INT8 LM head's own quantization noise (~0.11 on a gap) is
> ~3× **wider** than the margin — so it is not a numerical-noise device either.
> Default is `0`; enabling it was an active opt-in that was never derived or
> validated.
>
> **These two results should be withdrawn or re-measured** with the margin unset
> and against a margin-free baseline. Full evidence:
> `MARGIN_INVALIDATES_PUBLISHED_RECORDS_20260820` in
> [`../data/qwen38-27b-autoround-int4-baseline-20260818.json`](../data/qwen38-27b-autoround-int4-baseline-20260818.json).
> **Needs a human decision — nothing has been submitted or retracted upstream.**

> **⚠ Published-record correction, 2026-08-20 — the same two records also carry a
> wrong flag in their `commandSnippet`.**
>
> Records `cmszbkxco0e11ms01l2rixxbt` (MTP5, 101.922) and
> `cmszarna10e0nms0103hv0tve` (MTP4, 100.497) both publish
> `VLLM_XPU_GDN_SPEC_PERSISTENT_SCRATCH=0`. **The correct value is `1`.** The
> validation harness hard-exported the variable to `1` and discarded the `0` the
> arms requested, so both records ran on the cached-scratch path. Proof: 96
> `PERSISTENT_SCRATCH allocated` kernel warnings in each record arm's
> `run/server.stdout.log`, against 0 for a run on the since-fixed harness.
>
> The scratch correction alone does not alter the recorded timings, but the
> separate greedy-margin defect above invalidates the overall promotion,
> self-determinism, and quality claims. A third party copying the published
> snippet would also configure a *different* run than the one measured.
>
> **Not amended upstream.** The LocalMaxxing API exposes only
> `POST /api/speed-tests` and `POST /api/speed-tests/dry-run`; there is no
> PATCH/PUT/DELETE surface. Re-submitting to fix a snippet would create a
> duplicate leaderboard entry, which is worse than the inaccuracy, so no
> submission was made. **This needs a human to raise with LocalMaxxing.**
> Per-record detail:
> [`../experiments/qwen38-27b-b70/localmaxxing/`](../experiments/qwen38-27b-b70/localmaxxing/)
> `*.CORRECTION-20260820.json`.

> **🛑 WITHDRAWAL RECOMMENDED, 2026-08-27 — Qwen3.8 official-FP8 dynamic-MTP8
> record `cmtb5n45n0021qq01n13vly2h` was submitted from an incomplete gate.**
>
> The run used the complete varied prompt suite and `cached_tokens=0`, but its
> response cap was 128 tokens. The policy required the 512-token natural-
> completion cap for Gemma/Qwen speculative promotion. The benchmark harness
> incorrectly treated “covers the first 100 events” as “final gate passed,” and
> the payload builder trusted that boolean. The public `58.537756 tok/s` row is
> therefore screening evidence, not a valid submission. The repository package
> headline has been removed, the harness and builders now fail closed, and the
> raw receipt remains preserved for audit. No LocalMaxxing delete/update API is
> available; human withdrawal is required.
>
> **Re-checked 2026-09-08.** The API still exposes no way to do this: `OPTIONS
> /api/speed-tests` returns `Allow: GET, HEAD, OPTIONS, POST`, and there is no
> per-record endpoint (`GET /api/speed-tests/<id>` returns 404). So the four flagged
> rows below, and this one, remain withdrawable only by a human through the site.
> No withdrawal was attempted from here. Checked read-only; nothing was posted.

> **🛑 WITHDRAWAL REVIEW RECOMMENDED, 2026-08-27 — four 2026-08-26 package
> submissions no longer meet the repository's closed-evidence standard.**
>
> LFM2.5 (`cmt9m8h6i00ymli018jvpod9i`), Nemotron
> (`cmt9m8hgp00ysli017rhfj46x`), and Ornith 9B
> (`cmt9m8ht100yxli01gdop0ol4`) cite raw operating-point/canary files that are
> not present in this repository. Ornith 35B
> (`cmt9m8gvg00yeli01ylok5hfn`) has extensive measured patch evidence but
> explicitly matched 0/12 complete natural-response hashes across fresh stock
> servers. Their observations remain preserved, but the repository has removed
> them as strict package headlines pending imported/hash-bound evidence or a
> stable cross-server oracle. Qwen Q4 TP1 from the same batch remains eligible.

| Model / lane | Hardware | Representative submitted result | LocalMaxxing ID | Evidence |
| --- | --- | ---: | --- | --- |
| LFM2.5 2.6B Q8_0 | 1x Arc Pro B70 | **Withdrawal review recommended.** `132.351606 tok/s` observation; raw performance/canary files are not closed in-repo. | [`cmt9m8h6i00ymli018jvpod9i`](https://www.localmaxxing.com/runs/cmt9m8h6i00ymli018jvpod9i) | [repro](../repro/lfm25-26b-q8-b70/README.md) |
| Ornith 1.5 35B-A3B Q4_K_M | 1x Arc Pro B70 | **Withdrawal review recommended.** `131.460231 tok/s` observation; fresh-server natural-response determinism unresolved. | [`cmt9m8gvg00yeli01ylok5hfn`](https://www.localmaxxing.com/runs/cmt9m8gvg00yeli01ylok5hfn) | [repro](../repro/ornith-15-35b-a3b-q4km-b70/README.md) |
| Muse-Glimmer-30B UD-Q8_K_XL, TP4 pretrained DFlash | 4x Arc Pro B70 | **161.900 conventional interval median**, frozen 15-prompt cold suite, target-verified | `cmss8515c00n0ms01n3begqgg` | [packet](muse-glimmer-30b-q8-woq-b70/README.md); [repro](../repro/muse-glimmer-30b-q8-woq-b70-100tps-20260813/README.md) |
| Poolside Laguna S 2.1 INT4, TP4+EP4 DFlash11 | 4x Arc Pro B70 | **125.462 conventional interval median; 126.729 historical compatibility formula**; exact cold width-12 suite with Q/K RMSNorm+RoPE and M12 shared-elementwise fusions | `cms9wuuf300cqpm01t5i285tq` | [qualified packet](laguna-s-2.1-int4-b70/README.md); [record evidence](../experiments/laguna-s-2.1-xpu-b70/notes/2026-07-31-shared-elementwise-m12-record.md) |
| Qwen3.6 27B AutoRound INT4, TP2 | 2x Arc Pro B70 | 95.385 historical median under the July bar; newer strict review failed parity/determinism | `cmrh35ct50092mj01h7jgydqj` | [historical packet](qwen36-27b-autoround-int4-b70/tp2-fp16-fullgraph-transaction-20260711.json); [current validation](../experiments/qwen36-27b-autoround-int4-b70/validation-20260815/README.md) |
| Qwen3.8 27B GGUF Q4_K_M, target-only TP2 | 2x Arc Pro B70 | **49.717503 conventional interval median**, fixed cold realistic gate | `cmsy530c70cpwms01bl1sjk6g` | [repro](../repro/qwen38-27b-q4km-tp2-asrock-b70/README.md); [receipt](../data/localmaxxing-responses/qwen38-27b-q4km-tp2-target-only-20260818.json) |
| Qwen3.8 27B AutoRound INT4, TP2 MTP5 | 2x Arc Pro B70 | Historical `101.922` is preserved as a measured margin-on speed observation; its published 25/25 determinism/quality interpretation does not survive margin-free review, and upstream disposition remains a human decision | `cmszbkxco0e11ms01l2rixxbt` | [corrected evidence](../data/qwen38-27b-autoround-int4-baseline-20260818.json); [receipt](../data/localmaxxing-responses/qwen38-27b-int4-autoround-tp2-mtp5-20260818.json); [position](../experiments/qwen38-27b-b70/notes/2026-08-23-lmx-position-and-candidates.md) |
| Qwen3.8 27B AutoRound INT4, TP2 MTP4 | 2x Arc Pro B70 | Historical `100.497083` is preserved as a measured margin-on speed observation; it used the same output-changing margin and margin-on baseline, and upstream disposition remains a human decision | `cmszarna10e0nms0103hv0tve` | [corrected evidence](../data/qwen38-27b-autoround-int4-baseline-20260818.json); [receipt](../data/localmaxxing-responses/qwen38-27b-int4-autoround-tp2-mtp4-20260818.json); [position](../experiments/qwen38-27b-b70/notes/2026-08-23-lmx-position-and-candidates.md) |
| Qwen3.5 4B W4A16, MTP3 + draft INT4 head | 1-2x Arc Pro B70 | **236.916 median tok/s on two cards** (mean of all four two-card servers; one-card lane `191.728` with the R294 shortlisted draft head, `cmtyqbecv0aq9ps01ms6eum7z`, 2026-09-12; `177.287` with the full head), fixed cold realistic gate, lossless against a same-configuration MTP0 oracle | [`cmtrycz0y002pps011142ifrk`](https://www.localmaxxing.com/runs/cmtrycz0y002pps011142ifrk), [`cmtrj2tp3000hps01n3fadg9d`](https://www.localmaxxing.com/runs/cmtrj2tp3000hps01n3fadg9d) | [packet](../packages/qwen35-4b-w4a16-b70/README.md); [repro](../repro/qwen35-4b-w4a16-b70/README.md) |
| Qwen3.5 9B W4A16, MTP3 + draft INT4 head | 1-2x Arc Pro B70 | **172.296 median tok/s on two cards** (one-card lane `124.084` with the R294 shortlisted draft head, `cmtyqbel70aqcps01zrvj4kjp`, 2026-09-12; `113.265` with the full head), fixed cold realistic gate, lossless; the one-card route is byte-exact at every concurrency through 64 users where the FP8 build is not | [`cmtrn9hoy001ops01qzd4axry`](https://www.localmaxxing.com/runs/cmtrn9hoy001ops01qzd4axry), [`cmtrhoyl1000cps01o43bhl72`](https://www.localmaxxing.com/runs/cmtrhoyl1000cps01o43bhl72) | [packet](../packages/qwen35-9b-w4a16-b70/README.md); [repro](../repro/qwen35-9b-w4a16-b70/README.md) |
| Qwen3.5 9B FP8-dynamic, MTP3 + draft INT4 head | 1-2x Arc Pro B70 | `147.801` median tok/s on two cards (one-card lane `98.139`), fixed cold realistic gate. Slower than the W4A16 build of the same model at every depth, and it flips a near-tie token from 16 concurrent users up, so W4A16 is the packaged route | [`cmtqzhlvn00c0pa0109xxfb2f`](https://www.localmaxxing.com/runs/cmtqzhlvn00c0pa0109xxfb2f), [`cmtqyanxc00bjpa01nojy87wp`](https://www.localmaxxing.com/runs/cmtqyanxc00bjpa01nojy87wp) | [packet](../packages/qwen35-9b-fp8-b70/README.md); [repro](../repro/qwen35-9b-fp8-b70/README.md) |
| Gemma 4 26B A4B Q8 | 1x Arc Pro B70 | 124.977 median tok/s, fixed cold realistic gate | `cmr1u77na01k2ld01kalwzs1e` | [packet](gemma4-26b-a4b-q8-b70/README.md) |
| Qwen3.8 Flash-Next 125B-A6B official FP8, TP4+EP4 deterministic full-decode graph, MTP0 | 4x Arc Pro B70 | **14.433684 conventional interval median (class-balanced; 14.757123 all-prompt median)**, fixed cold realistic gate, no speculation, outputs bit-identical across five servers | [`cmtn32b2w000tmm01t7j2wlpn`](https://www.localmaxxing.com/runs/cmtn32b2w000tmm01t7j2wlpn) | [packet](qwen38-flash-next-fp8-b70/README.md); [suite result](../experiments/qwen38-flash-next-fp8-b70/data/20260904-tp4-mtp0-a134-realistic-suite-v1-result.json); [attestation](../experiments/qwen38-flash-next-fp8-b70/data/20260904-tp4-mtp0-a134-promotion-attestation.json) |
| Qwen3.8 Flash-Next 125B-A6B official FP8, TP4+EP4 deterministic full-decode graph, MTP0, VRAM headroom | 4x Arc Pro B70 | **25.617613 conventional interval median (class-balanced; 25.880608 all-prompt median)**, fixed cold realistic gate, no speculation, outputs identical to the approved 14.43 line on every row (1.6 GiB of expert weights host-offloaded ends the xe driver's whole-buffer VRAM paging) | [`cmtp3g14502cun701y5ey93rh`](https://www.localmaxxing.com/runs/cmtp3g14502cun701y5ey93rh) | [packet](qwen38-flash-next-fp8-b70/README.md); [suite result](../experiments/qwen38-flash-next-fp8-b70/data/20260905-tp4-mtp0-a188-realistic-suite-v1-result.json); [attestation](../experiments/qwen38-flash-next-fp8-b70/data/20260905-tp4-mtp0-a188-promotion-attestation.json) |
| Qwen3.8 Flash-Next 125B-A6B official FP8, TP4+EP4 deterministic full-decode graph, lossless MTP1, VRAM headroom | 4x Arc Pro B70 | **27.048435 conventional interval median (class-balanced; 27.526174 all-prompt median)**, fixed cold realistic gate, one speculative token with every output pin equal to the MTP0 rows (twelve suite rows, exact-2K and exact-4K authorities) | [`cmtp5u0ip02eln701lntsl2ns`](https://www.localmaxxing.com/runs/cmtp5u0ip02eln701lntsl2ns) | [packet](qwen38-flash-next-fp8-b70/README.md); [suite result](../experiments/qwen38-flash-next-fp8-b70/data/20260905-tp4-mtp1-a189-realistic-suite-v1-result.json); [battery](../experiments/qwen38-flash-next-fp8-b70/data/20260905-tp4-mtp1-a190-fresh-repeat-deterministic-summary.json) |
| Qwen3.8 Flash-Next 125B-A6B official FP8, TP4+EP4 deterministic full-decode graph, MTP0, both reference Triton kernels + W13-N64 map | 4x Arc Pro B70 | **34.495292 conventional interval median (class-balanced)**, fixed cold realistic gate, no speculation; two cold suites (34.510128, 34.495292), every row above every row of the record it supersedes; outputs bit-identical across three servers | [`cmts8zca50032ps01e0ddqm18`](https://www.localmaxxing.com/runs/cmts8zca50032ps01e0ddqm18) | [guide](../repro/qwen38-flash-next-fp8-tp4-mtp0-w13n64-b70-34tps-20260908/), [attestation](../experiments/qwen38-flash-next-fp8-b70/data/20260908-tp4-mtp0-a326-w13n64-promotion-attestation.json) |
| Qwen3.8 Flash-Next 125B-A6B official FP8, TP4+EP4 deterministic full-decode graph, lossless MTP1, exact serial GDN rows in the kernel extension | 4x Arc Pro B70 | **46.854250 conventional interval median (class-balanced)**, fixed cold realistic gate, one speculative token with every output pin equal to the 37.83 line (12/12 suite outputs bit-identical) | [`cmtzask41000nlq011f16bpbc`](https://www.localmaxxing.com/runs/cmtzask41000nlq011f16bpbc) | [packet](qwen38-flash-next-fp8-b70/README.md) |
| Qwen3.8 Flash-Next 125B-A6B Unsloth UD-IQ3_XXS (GGUF), lab's own Xe runtime, **TP1 (one card)**, target-only (no draft), packet58g: 48-layer target on card 0, 48.6 GB packed experts host-pinned + 18 GB device expert cache (copy-on-miss, zero-copy fallback) | 1x Arc Pro B70 | **24.338653 conventional interval median (class-balanced)**, fixed cold realistic suite at 4,096-position context, 128 tokens per prompt (owner-authorized 128-token scope; strict 512-cap gate false and declared), 12/12 requests exact vs the `iq3-p49-split32-v1` CPU oracle. Single timed WS128; WS128x exactness 24.01. First 1x Arc Pro B70 entry for this model on the public list | [`cmvd8bhou000duj01hxaihg15`](https://www.localmaxxing.com/runs/cmvd8bhou000duj01hxaihg15) | [packet](../experiments/own-xpu-runtime/stage2/packet58s-onecard-submission/submission/card0-58g-a-v3/result-packet.md) |
| Qwen3.8 Flash-Next 125B-A6B Unsloth UD-IQ3_XXS (GGUF), lab's own Xe runtime, **TP1 (one card)**, target-only plain greedy (no draft), all 48 layers on XPU, 48.6 GB host-pinned experts + 18 GB device expert cache, packet58p (packet58g engine + lossless down-weight tile16 layout) | 1x Arc Pro B70 | **26.228599 conventional interval median (class-balanced)**, fixed cold realistic suite at 4,096-position context, 128 tokens per prompt (owner-authorized 128-token scope; strict 512-cap gate false and declared), 12/12 requests exact vs the `iq3-p49-split32-v1` CPU oracle. Single timed WS128 (0 major page faults per token, median host preparation 0.53 ms). Supersedes `cmvd8bhou000duj01hxaihg15` (24.338653) | [`cmvdukc200064rf01lqsql9x8`](https://www.localmaxxing.com/runs/cmvdukc200064rf01lqsql9x8) | [packet](../experiments/own-xpu-runtime/stage2/packet58p-onecard-record/submission/prepared-a/result-packet.md) |
| Qwen3.8 Flash-Next 125B-A6B Unsloth UD-IQ3_XXS (GGUF), lab's own Xe runtime, **TP1 (one card)**, target-only plain greedy (no draft), all 48 layers on XPU, 48.6 GB host-pinned experts + 18 GB device expert cache, packet58w (packet58p tile16 line + packet58v overlapped expert-cache maintenance: fills on the copy engine during the next position, two-phase pointer publication) | 1x Arc Pro B70 | **28.042989 conventional interval median (class-balanced)**, fixed cold realistic suite at 4,096-position context, 128 tokens per prompt (owner-authorized 128-token scope; strict 512-cap gate false and declared), 12/12 requests exact vs the `iq3-p49-split32-v1` CPU oracle. Single timed WS128 of chain b (the one preregistered quiet-host rerun; chain a WS128 25.773 was not submitted). Supersedes `cmvdukc200064rf01lqsql9x8` (26.228599, +6.92%) | [`cmve789qr008vrf01pm678ee8`](https://www.localmaxxing.com/runs/cmve789qr008vrf01pm678ee8) | [result](../experiments/own-xpu-runtime/stage2/packet58w-onecard-record/submission/prepared-b/result.json), [chain-a note](../notes/2026-10-18-own-runtime-packet58w-chain-a-result.md) |
| Qwen3.8 Flash-Next 125B-A6B Unsloth UD-IQ3_XXS (GGUF), lab's own Xe runtime, **TP1 (one card)**, target-only plain greedy (no draft), all 48 layers on XPU, 48.6 GB host-pinned experts + **21.55 GB** device expert cache, packet58z (packet58w line: tile16 + overlapped cache maintenance, plus packet58x larger admitted cache) | 1x Arc Pro B70 | **29.259764 conventional interval median (class-balanced)**, fixed cold realistic suite at 4,096-position context, 128 tokens per prompt (owner-authorized 128-token scope; strict 512-cap gate false and declared), 12/12 requests exact vs the `iq3-p49-split32-v1` CPU oracle. Single timed WS128 (WS128x 29.505). Supersedes `cmve789qr008vrf01pm678ee8` (28.042989, +4.34%) | [`cmvebtu5f009frf01gsnfi2eh`](https://www.localmaxxing.com/runs/cmvebtu5f009frf01gsnfi2eh) | [result](../experiments/own-xpu-runtime/stage2/packet58z-onecard-record/submission/prepared-a/result.json), [submission wrapper](../experiments/own-xpu-runtime/ops/packet58zs-submission/submit58z.py) |
| Qwen3.8 Flash-Next 125B-A6B Unsloth UD-IQ3_XXS (GGUF), lab's own Xe runtime, **TP1 (one card)**, target-only plain greedy (no draft), all 48 layers on XPU, 48.6 GB host-pinned experts + 21.55 GB device expert cache, packet58ad (packet58z line + packet60 three-stage HC fusion ported to one card by packet58ab) | 1x Arc Pro B70 | **30.395631 conventional interval median (class-balanced)**, fixed cold realistic suite at 4,096-position context, 128 tokens per prompt (owner-authorized 128-token scope; strict 512-cap gate false and declared), 12/12 requests exact vs the `iq3-p49-split32-v1` CPU oracle. Single timed WS128 (WS128x 30.391). Supersedes `cmvebtu5f009frf01gsnfi2eh` (29.259764, +3.88%) | [`cmvefq3ep009orf0186k21lba`](https://www.localmaxxing.com/runs/cmvefq3ep009orf0186k21lba) | [result](../experiments/own-xpu-runtime/stage2/packet58ad-onecard-record/submission/prepared-a/result.json) |
| Qwen3.8 Flash-Next 125B-A6B Unsloth UD-IQ3_XXS (GGUF), lab's own Xe runtime, **TP1 (one card)**, target-only plain greedy (no draft), all 48 layers on XPU, 48.6 GB host-pinned experts + 21.55 GB device expert cache, packet58ah (packet58ad line + packet58ag one-card ports: HC-wide geometry, p109 other-fusion, E1 exact half-scale expert cache) | 1x Arc Pro B70 | **31.662719 conventional interval median (class-balanced)**, fixed cold realistic suite at 4,096-position context, 128 tokens per prompt (owner-authorized 128-token scope; strict 512-cap gate false and declared), 12/12 requests exact vs the `iq3-p49-split32-v1` CPU oracle. Chain b WS128 (WS128x 31.027); chain a WS128 30.050 not submitted, disclosed (preregistered single quiet-host rerun). Supersedes `cmvefq3ep009orf0186k21lba` (30.395631, +4.17%) | [`cmvekebvh00a0rf01q3v2c3cz`](https://www.localmaxxing.com/runs/cmvekebvh00a0rf01q3v2c3cz) | [result](../experiments/own-xpu-runtime/stage2/packet58ah-onecard-record/submission/prepared-b/result.json) |
| Qwen3.8 Flash-Next 125B-A6B Unsloth UD-IQ3_XXS (GGUF), lab's own Xe runtime, **TP1 (one card)**, target-only plain greedy (no draft), all 48 layers on XPU, 48.6 GB host-pinned experts + 21.55 GB device expert cache, packet58aj (packet58ah line + exact resident lookup copies: all rows of token_embd and per_layer_token_embd, 29.3 GB anonymous memory) | 1x Arc Pro B70 | **31.966820 conventional interval median (class-balanced)**, fixed cold realistic suite at 4,096-position context, 128 tokens per prompt (owner-authorized 128-token scope; strict 512-cap gate false and declared), 12/12 requests exact vs the `iq3-p49-split32-v1` CPU oracle. Chain a WS128 (WS128x 31.975; WS128 0 major faults). Supersedes `cmvekebvh00a0rf01q3v2c3cz` (31.662719, +0.96%) | [`cmveqsmsl00ebrf014yvrsosx`](https://www.localmaxxing.com/runs/cmveqsmsl00ebrf014yvrsosx) | [result](../experiments/own-xpu-runtime/stage2/packet58aj-onecard-resident/submission/prepared-a/result.json) |
| Qwen3.8 Flash-Next 125B-A6B Unsloth UD-IQ3_XXS (GGUF), lab's own Xe runtime, **TP1 (one card)**, target-only plain greedy (no draft), all 48 layers on XPU, 48.6 GB host-pinned experts + 21.55 GB device expert cache, packet58as (packet58aj line + bounded spin host wait replacing the 1 ms sleep poll; arithmetic unchanged) | 1x Arc Pro B70 | **34.573038 conventional interval median (class-balanced)**, fixed cold realistic suite at 4,096-position context, 128 tokens per prompt (owner-authorized 128-token scope; strict 512-cap gate false and declared), 12/12 requests exact vs the `iq3-p49-split32-v1` CPU oracle. Chain a WS128 (WS128x 34.308; WS128 0 major faults). Supersedes `cmveqsmsl00ebrf014yvrsosx` (31.966820, +8.15%). | `cmvf31py400furf01tv54rxo7` APPROVED |
| Qwen3.8 Flash-Next 125B-A6B Unsloth UD-IQ3_XXS (GGUF), lab's own Xe runtime, **TP1 (one card)**, target-only plain greedy (no draft), all 48 layers on XPU, 48.6 GB host-pinned experts + **23.05 GB device expert cache**, packet196 (cache23 record line + bit-identical instruction diet of the one-card IQ2_S halfcache expert gate/up kernel; `expert_gateup=diet`, unchanged cache capacity and 30.5 GB DRM guard) | 1x Arc Pro B70 | **37.595605 conventional interval median (class-balanced; 38.436544 all-prompt median, p10 35.685356)**, fixed cold realistic suite at 4,096-position context, BF16 KV, 128 tokens per prompt (owner-authorized scope; strict 512-cap gate false), 12/12 requests exact vs `iq3-p49-split32-v1` (1,536 tokens), `cached_tokens=0`; TTFT median 1.736 s, wall rate 25.315351 tok/s. One timed WS128; independent fresh timing repeat pending | [`cmvl5k4p9004nng01z5xtanw5`](https://www.localmaxxing.com/runs/cmvl5k4p9004nng01z5xtanw5) (APPROVED; supersedes [`cmvkcqznb002lng01fsrhjn7t`](https://www.localmaxxing.com/runs/cmvkcqznb002lng01fsrhjn7t) 36.602512, +2.713183 %) | [result](../experiments/own-xpu-runtime/stage2/packet196-onecard-diet-chain/submission/prepared-a/result.json), [chain receipts](../experiments/own-xpu-runtime/stage2/packet196-onecard-diet-chain/evidence/card0-diet-a/), [independent audit](../experiments/own-xpu-runtime/stage2/packet196-onecard-diet-chain/evidence/device-chain-independent-audit.json), [receipt](../data/localmaxxing-responses/2026-10-23-packet196-onecard-diet-chain-a-onecard-ws128.txt) |
| Qwen3.8 Flash-Next 125B-A6B Unsloth UD-IQ3_XXS (GGUF), lab's own Xe runtime, **TP1 (one card)**, target-only plain greedy (no draft), all 48 layers on XPU, 48.6 GB host-pinned experts + **23.05 GB device expert cache** (packet58-onecard-cache23-chain = the packet182c record line with `cache_cap max23` = 23,049,601,024 B, +1.5 GB admitted from the device plan re-partitioned on packet182c's own lifetime receipts; DRM guard unchanged) | 1x Arc Pro B70 | **36.602512 conventional interval median (class-balanced; 37.433 all-prompt median, p10 34.75)**, fixed cold realistic suite at 4,096-position context, 128 tokens per prompt (owner-authorized 128-token scope; strict 512-cap gate false and declared), 12/12 requests exact vs the `iq3-p49-split32-v1` CPU oracle (1,536 tokens), timing-claim eligible; TTFT median 1.79 s, wall rate 24.6 tok/s | [`cmvkcqznb002lng01fsrhjn7t`](https://www.localmaxxing.com/runs/cmvkcqznb002lng01fsrhjn7t) (APPROVED; supersedes [`cmvjejvoi03qcrf0138emu5a6`](https://www.localmaxxing.com/runs/cmvjejvoi03qcrf0138emu5a6) 35.926720, +1.88 %) | [result](../experiments/own-xpu-runtime/stage2/packet58-onecard-cache23-chain/submission/prepared-a/result.json), [chain receipts](../experiments/own-xpu-runtime/stage2/packet58-onecard-cache23-chain/evidence/card0-cache23-a/), [receipt](../data/localmaxxing-responses/2026-10-23-packet58-onecard-cache23-chain-a-onecard-ws128.txt) |
| Qwen3.8 Flash-Next 125B-A6B Unsloth UD-IQ3_XXS (GGUF), lab's own Xe runtime, **TP1 (one card)**, target-only plain greedy (no draft), all 48 layers on XPU, 48.6 GB host-pinned experts + 21.55 GB device expert cache, packet182c (packet58as line + packet176 copy-engine-free foreground token I/O: one compute-queue tail-store kernel and one head-load kernel, no foreground copy command; arithmetic unchanged) | 1x Arc Pro B70 | **35.926720 conventional interval median (class-balanced)**, fixed cold realistic suite at 4,096-position context, 128 tokens per prompt (owner-authorized 128-token scope; strict 512-cap gate false and declared), 12/12 requests exact vs the `iq3-p49-split32-v1` CPU oracle. Chain a WS128 (WS128x 35.909). Supersedes `cmvf31py400furf01tv54rxo7` (34.573038, +3.92%) | [`cmvjejvoi03qcrf0138emu5a6`](https://www.localmaxxing.com/runs/cmvjejvoi03qcrf0138emu5a6) | [result](../experiments/own-xpu-runtime/stage2/packet182c-chain/submission/chain-a/result.json) |
| Qwen3.8 Flash-Next 125B-A6B Unsloth UD-IQ3_XXS (GGUF), lab's own Xe runtime, TP2, official MTP draft head target-verified, 24/24 split (placement 1) with draft on rank 1, packet97 (packet84 selection with route-fast + rec-both-plus + E1 half-scale expert cache; head production) | 2x Arc Pro B70 | **56.086987 conventional interval median (class-balanced; 56.247777 all-prompt median)**, fixed cold realistic suite at 4,096-position context, 128 tokens per prompt (owner-authorized 128-token scope; strict 512-cap gate false and declared), 12/12 requests exact vs the `iq3-p49-split32-v1` CPU oracle. Single timed WS128 (window rate 56.351), chain folder device-cards01-b after the packet97e KD host-reference fix. Supersedes `cmvd78ela0007uj01k1ojlm8g` (55.686963) | [`cmvdgjqwj000rrf013ay3ew6t`](https://www.localmaxxing.com/runs/cmvdgjqwj000rrf013ay3ew6t) | [packet](../experiments/own-xpu-runtime/stage2/packet97-record-bundle/submission/prepared-b/result-packet.md) |
| Qwen3.8 Flash-Next 125B-A6B Unsloth UD-IQ3_XXS (GGUF), lab's own Xe runtime, TP2, official MTP draft head target-verified, 24/24 split (placement 1) with draft on rank 1, packet103 bundle 5 (packet97 selection + packet100 down-tile16 + packet101 split32 draft attention; head production) | 2x Arc Pro B70 | **57.550573 conventional interval median (class-balanced; 57.739403 all-prompt median)**, fixed cold realistic suite at 4,096-position context, 128 tokens per prompt (owner-authorized 128-token scope; strict 512-cap gate false and declared), 12/12 requests exact vs the `iq3-p49-split32-v1` CPU oracle. Single timed WS128, chain folder device-cards01-b after chain-a died at WS admission on a drain-cooldown race (no device work). Supersedes `cmvdgjqwj000rrf013ay3ew6t` (56.086987) | [`cmvdpmbbo0022rf017ynt8i35`](https://www.localmaxxing.com/runs/cmvdpmbbo0022rf017ynt8i35) | [packet](../experiments/own-xpu-runtime/stage2/packet103-record-bundle/submission/prepared-b/result-packet.md) |
| Qwen3.8 Flash-Next 125B-A6B Unsloth UD-IQ3_XXS (GGUF), lab's own Xe runtime, TP2, official MTP draft head target-verified, 24/24 split (placement 1) with draft on rank 1, bundle 7 = packet124c (packet103 selection + packet109 exact other-fusion + packet105b exact target-head split + packet114 draft prefix 80,128 preregistered on non-benchmark text) | 2x Arc Pro B70 | **58.223834 conventional interval median (class-balanced; 58.205186 all-prompt median)**, fixed cold realistic suite at 4,096-position context, 128 tokens per prompt (owner-authorized 128-token scope; strict 512-cap gate false and declared), 12/12 requests exact vs the `iq3-p49-split32-v1` CPU oracle. Single timed WS128. Supersedes `cmvdpmbbo0022rf017ynt8i35` (57.550573) | [`cmvdx8urg0068rf01vvb32bcs`](https://www.localmaxxing.com/runs/cmvdx8urg0068rf01vvb32bcs) | [packet](../experiments/own-xpu-runtime/stage2/packet124c-record-bundle/submission/prepared-a/result-packet.md) |
| Qwen3.8 Flash-Next 125B-A6B Unsloth UD-IQ3_XXS (GGUF), lab's own Xe runtime, TP2, official MTP draft head target-verified, draft on rank 1, packet195 record bundle diet = packet190 (k3x: V3 head placement + GDN layer 26 on the rank-0 verified-token boundary + kernel token I/O + async rank-0 prepare + copy-engine export + static snapshot) with the exact instruction diet of the IQ2_S expert gate/up kernel (`p193diet::GateUp`, bit-identical: hoisted exceptional test, sign after the scale multiply, hoisted effective scales; 11.8 vs 15.3 dynamic instructions per weight) | 2x Arc Pro B70 | **63.611824 conventional interval median (class-balanced; 63.611824 all-prompt median, p10 61.44)**, fixed cold realistic suite at 4,096-position context, 128 tokens per prompt (owner-authorized 128-token scope; strict 512-cap gate false and declared), 12/12 requests exact vs the `iq3-p49-split32-v1` CPU oracle (1,536 tokens); TTFT median 892 ms, wall rate 44.10 tok/s, acceptance 0.787, hit/miss cycle 13.25/24.99 ms | [`cmvkniuvp003gng017f0s68rn`](https://www.localmaxxing.com/runs/cmvkniuvp003gng017f0s68rn) (APPROVED; supersedes [`cmvjvabyv040jrf01dricuz8s`](https://www.localmaxxing.com/runs/cmvjvabyv040jrf01dricuz8s) 60.659520, +2.78 %) (APPROVED; supersedes [`cmvk51wfn001gng01fpbfy89q`](https://www.localmaxxing.com/runs/cmvk51wfn001gng01fpbfy89q) 62.345282, +2.03 %) | [result](../experiments/own-xpu-runtime/stage2/packet195-record-bundle-diet/submission/prepared-a/result.json), [chain receipts](../experiments/own-xpu-runtime/stage2/packet195-record-bundle-diet/evidence/device-cards01-p195-a/queue-all-complete.json), [orchestration](../experiments/own-xpu-runtime/ops/packet195-orchestration/README.md) |
| Qwen3.8 Flash-Next 125B-A6B Unsloth UD-IQ3_XXS (GGUF), lab's own Xe runtime, TP2, official MTP draft head target-verified, draft on rank 1, packet190 record bundle k3x = packet187 (bundle 8 + full target head on rank 1 + packet153 static snapshot) + a third verified-token boundary layer on rank 0 (GDN layer 26; rank 1 starts at QSA layer 27) + kernel token I/O on both ranks + async rank-0 prepare, with the 20,480-byte handoff export on the copy engine | 2x Arc Pro B70 | **62.345282 conventional interval median (class-balanced; 62.264891 all-prompt median, p10 60.21)**, fixed cold realistic suite at 4,096-position context, 128 tokens per prompt (owner-authorized 128-token scope; strict 512-cap gate false and declared), 12/12 requests exact vs the `iq3-p49-split32-v1` CPU oracle (1,536 tokens), timing-claim eligible; TTFT median 912 ms, wall rate 43.16 tok/s, acceptance 0.787, hit/miss cycle 13.53/25.56 ms | [`cmvk51wfn001gng01fpbfy89q`](https://www.localmaxxing.com/runs/cmvk51wfn001gng01fpbfy89q) (APPROVED; supersedes [`cmvjvabyv040jrf01dricuz8s`](https://www.localmaxxing.com/runs/cmvjvabyv040jrf01dricuz8s) 60.659520, +2.78 %) | [result](../experiments/own-xpu-runtime/stage2/packet190-record-bundle-k3x/submission/prepared-a/result.json), [chain receipts](../experiments/own-xpu-runtime/stage2/packet190-record-bundle-k3x/evidence/device-cards01-p190-a/queue-all-complete.json), [orchestration](../experiments/own-xpu-runtime/ops/packet190-orchestration/README.md) |
| Qwen3.8 Flash-Next 125B-A6B Unsloth UD-IQ3_XXS (GGUF), lab's own Xe runtime, TP2, official MTP draft head target-verified, draft on rank 1, packet187 record bundle V3 = bundle 8 (packet136) + V3 (full 248,320-row target head on rank 1, no merge; layers 24–25 run on rank 0 for the verified token by a guarded boundary command; rank 1 starts at layer 26) + packet153 static snapshot | 2x Arc Pro B70 | **60.659520 conventional interval median (class-balanced; 60.659520 all-prompt median)**, fixed cold realistic suite at 4,096-position context, 128 tokens per prompt (owner-authorized 128-token scope; strict 512-cap gate false and declared), 12/12 requests exact vs the `iq3-p49-split32-v1` CPU oracle. Single timed WS128; TTFT median 892 ms; wall rate 42.56 tok/s; hit/miss cycle 14.07/25.78 ms. Supersedes `cmve4dtir007wrf01k57sdf23` (58.798109, +3.17%) | [`cmvjvabyv040jrf01dricuz8s`](https://www.localmaxxing.com/runs/cmvjvabyv040jrf01dricuz8s) | [result](../experiments/own-xpu-runtime/stage2/packet187-record-bundle-v3/submission/prepared-a/result.json), [chain receipts](../experiments/own-xpu-runtime/stage2/packet187-record-bundle-v3/evidence/device-cards01-p187-a/queue-all-complete.json), [orchestration](../experiments/own-xpu-runtime/ops/packet187-orchestration/README.md) |
| Qwen3.8 Flash-Next 125B-A6B Unsloth UD-IQ3_XXS (GGUF), lab's own Xe runtime, TP2, official MTP draft head target-verified, 24/24 split (placement 1) with draft on rank 1, bundle 8 = packet136 (bundle 7 packet124c + packet131b banked rollback state: rotating snapshot banks remove ~61% of rank 0's per-cycle snapshot copy bytes) | 2x Arc Pro B70 | **58.798109 conventional interval median (class-balanced; 58.761837 all-prompt median)**, fixed cold realistic suite at 4,096-position context, 128 tokens per prompt (owner-authorized 128-token scope; strict 512-cap gate false and declared), 12/12 requests exact vs the `iq3-p49-split32-v1` CPU oracle. Single timed WS128; TTFT median 897 ms; wall rate 41.66 tok/s. Supersedes `cmvdx8urg0068rf01vvb32bcs` (58.223834, +0.99%) | [`cmve4dtir007wrf01k57sdf23`](https://www.localmaxxing.com/runs/cmve4dtir007wrf01k57sdf23) | [result](../experiments/own-xpu-runtime/stage2/packet136-record-bundle/submission/prepared-a/result.json), [submission tool fix](../experiments/own-xpu-runtime/ops/packet136s-submission/) |
| Qwen3.8 Flash-Next 125B-A6B Unsloth UD-IQ3_XXS (GGUF), lab's own Xe runtime, TP2, official MTP draft head target-verified, 24/24 split (placement 1) with draft on rank 1, packet84 (packet80 + packet82 `rec-parallel` GDN recurrence preparation, exact order) | 2x Arc Pro B70 | **55.686963 conventional interval median (class-balanced; 55.812214 all-prompt median)**, fixed cold realistic suite at 4,096-position context, 128 tokens per prompt (owner-authorized 128-token scope as extended 2026-10-17; strict 512-cap gate false and declared), 12/12 requests exact vs the `iq3-p49-split32-v1` CPU oracle (target arithmetic unchanged). Single timed WS128 (window rate 55.956). Supersedes `cmvd48tdv083ale01clv86fbd` (55.189917) | [`cmvd78ela0007uj01k1ojlm8g`](https://www.localmaxxing.com/runs/cmvd78ela0007uj01k1ojlm8g) | [packet](../experiments/own-xpu-runtime/stage2/packet84-record-bundle/submission/prepared/result-packet.md) |
| Qwen3.8 Flash-Next 125B-A6B Unsloth UD-IQ3_XXS (GGUF), lab's own Xe runtime, TP2, official MTP draft head target-verified, 24/24 split (placement 1) with draft on rank 1, packet80 (packet70 + packet73 hc-wide HC-gate loads + packet76 ordered rank-1 event retirement) | 2x Arc Pro B70 | **55.189917 conventional interval median (class-balanced; 55.344345 all-prompt median)**, fixed cold realistic suite at 4,096-position context, 128 tokens per prompt (owner-authorized 128-token scope as extended 2026-10-17; strict 512-cap gate false and declared), 12/12 requests exact vs the `iq3-p49-split32-v1` CPU oracle (target arithmetic unchanged). Single timed WS128; acceptance 0.787; hit/miss 15.79/27.14 ms. Supersedes `cmvcuvh4q080wle01pgjwixvj` (54.162022) | [`cmvd48tdv083ale01clv86fbd`](https://www.localmaxxing.com/runs/cmvd48tdv083ale01clv86fbd) | [packet](../experiments/own-xpu-runtime/stage2/packet80-record-bundle/submission/prepared/result-packet.md) |
| Qwen3.8 Flash-Next 125B-A6B Unsloth UD-IQ3_XXS (GGUF), lab's own Xe runtime, TP2, official MTP draft head target-verified, 24/24 split (placement 1) with draft on rank 1, packet70 (packet64 + packet65 `wide64` routed-expert kernels, exact order) | 2x Arc Pro B70 | **54.162022 conventional interval median (class-balanced; 54.304251 all-prompt median)**, fixed cold realistic suite at 4,096-position context, 128 tokens per prompt (owner-authorized 128-token scope as extended 2026-10-17; strict 512-cap gate false and declared), 12/12 requests exact vs the `iq3-p49-split32-v1` CPU oracle (target arithmetic unchanged). Single timed WS128; acceptance 0.787; hit/miss 16.09/27.57 ms. 90 s chain gaps. Supersedes `cmvcr0nee07wele01ypyng2nz` (52.899081); superseded 2026-10-18 by `cmvd48tdv083ale01clv86fbd`; retained | [`cmvcuvh4q080wle01pgjwixvj`](https://www.localmaxxing.com/runs/cmvcuvh4q080wle01pgjwixvj) | [packet](../experiments/own-xpu-runtime/stage2/packet70-record-bundle/submission/prepared/result-packet.md) |
| Qwen3.8 Flash-Next 125B-A6B Unsloth UD-IQ3_XXS (GGUF), lab's own Xe runtime, TP2, official MTP draft head target-verified, 24/24 split (placement 1) with draft on rank 1, packet64 (packet61x + packet63 draft-HC schedules/fusions + packet62 batched rollback copies + balanced 24/24 placement) | 2x Arc Pro B70 | **52.899081 conventional interval median (class-balanced; 52.960451 all-prompt median)**, fixed cold realistic suite at 4,096-position context, 128 tokens per prompt (owner-authorized 128-token scope as extended 2026-10-17; strict 512-cap gate false and declared), 12/12 requests exact vs the `iq3-p49-split32-v1` CPU oracle (target arithmetic unchanged). Single timed WS128; acceptance 0.787; hit/miss 16.45/28.37 ms. Supersedes `cmvco3d6606u1le01941ek8hq` (51.033041); superseded 2026-10-17 by `cmvcuvh4q080wle01pgjwixvj`; retained | [`cmvcr0nee07wele01ypyng2nz`](https://www.localmaxxing.com/runs/cmvcr0nee07wele01ypyng2nz) | [packet](../experiments/own-xpu-runtime/stage2/packet64-record-bundle/submission/prepared-v2/result-packet.md) |
| Qwen3.8 Flash-Next 125B-A6B Unsloth UD-IQ3_XXS (GGUF), lab's own Xe runtime, TP2, official MTP draft head target-verified, 23/25 split with draft on rank 1, packet61x (packet56 draft-head prefix + controller pure-PAUSE spin waits + packet60 exact-order HC fusion) | 2x Arc Pro B70 | **51.033041 conventional interval median (class-balanced; 51.154559 all-prompt median)**, fixed cold realistic suite at 4,096-position context, 128 tokens per prompt (owner-authorized 128-token scope as extended 2026-10-17; strict 512-cap gate false and declared), 12/12 requests exact vs the `iq3-p49-split32-v1` CPU oracle (target arithmetic unchanged). Single timed WS128; acceptance 0.787; hit/miss 17.24/28.48 ms. Resumed chain (K0–W0p imported hash-pinned; all exactness/headline windows fresh), disclosed. Supersedes `cmvcf84kb06r2le0174bgk16l` (46.962697); superseded 2026-10-17 by `cmvcr0nee07wele01ypyng2nz`; retained | [`cmvco3d6606u1le01941ek8hq`](https://www.localmaxxing.com/runs/cmvco3d6606u1le01941ek8hq) | [packet](../experiments/own-xpu-runtime/stage2/packet61x-spin-hcfusion-wait/submission/prepared/result-packet.md) |
| Qwen3.8 Flash-Next 125B-A6B Unsloth UD-IQ3_XXS (GGUF), lab's own Xe runtime, TP2, official MTP draft head target-verified, 23/25 split with draft on rank 1, packet56 (49d + draft proposal over head rows [0,91392), N preregistered from independent text) | 2x Arc Pro B70 | **46.962697 conventional interval median (class-balanced; 47.206748 all-prompt median)**, fixed cold realistic suite at 4,096-position context, 128 tokens per prompt (owner-authorized 128-token scope as extended 2026-10-17; strict 512-cap gate false and declared), 12/12 requests exact vs the `iq3-p49-split32-v1` CPU oracle (target unchanged; full-head verification). Single timed WS128; acceptance 0.787; hit/miss 18.22/33.04 ms. Supersedes `cmvcconpv06o9le01nnxeuwpi` (46.003849); superseded 2026-10-17 by `cmvco3d6606u1le01941ek8hq`; retained | [`cmvcf84kb06r2le0174bgk16l`](https://www.localmaxxing.com/runs/cmvcf84kb06r2le0174bgk16l) | [packet](../experiments/own-xpu-runtime/stage2/packet56-draft-prefix/submission/prepared/result-packet.md) |
| Qwen3.8 Flash-Next 125B-A6B Unsloth UD-IQ3_XXS (GGUF), lab's own Xe runtime, TP2, official MTP draft head target-verified, 23/25 split with draft on rank 1, packet49d-round3 (49c + exact-order expert virtual-lane, small-FFN, route and recurrence kernels) | 2x Arc Pro B70 | **46.003849 conventional interval median (class-balanced; 46.058122 all-prompt median)**, fixed cold realistic suite at 4,096-position context, 128 tokens per prompt (owner-authorized 128-token scope as extended 2026-10-17; strict 512-cap gate false and declared), 12/12 requests exact vs the `iq3-p49-split32-v1` CPU oracle (same as 49c). Single timed WS128; acceptance 0.791; hit/miss 19.02/32.81 ms. Supersedes `cmvc9xc0f06o0le01x7afsrcw` (45.695513); superseded 2026-10-17 by `cmvcf84kb06r2le0174bgk16l`; retained | [`cmvcconpv06o9le01nnxeuwpi`](https://www.localmaxxing.com/runs/cmvcconpv06o9le01nnxeuwpi) | [packet](../experiments/own-xpu-runtime/stage2/packet49d-round3/submission/prepared/result-packet.md) |
| Qwen3.8 Flash-Next 125B-A6B Unsloth UD-IQ3_XXS (GGUF), lab's own Xe runtime, TP2, official MTP draft head target-verified, 23/25 split with draft on rank 1, packet49c-round2 (split32 QSA + exact-order expert/route/HC/attention kernels) | 2x Arc Pro B70 | **45.695513 conventional interval median (class-balanced; 45.622004 all-prompt median)**, fixed cold realistic suite at 4,096-position context, 128 tokens per prompt (owner-authorized 128-token scope extended to this pinned packet by the coordinator's 2026-10-17 decision; strict 512-cap gate false and declared), 12/12 requests exact vs the new `iq3-p49-split32-v1` CPU oracle (arithmetic changed from SPEED6; 9/12 greedy outputs differ from the arithmetic-v2 outputs, informational). Single timed WS128 run; acceptance 0.791 median (unchanged). Supersedes `cmv9wjmtj013gle01v8k1yg4v` (39.422009); superseded 2026-10-17 by `cmvcconpv06o9le01nnxeuwpi`; retained | [`cmvc9xc0f06o0le01x7afsrcw`](https://www.localmaxxing.com/runs/cmvc9xc0f06o0le01x7afsrcw) | [packet](../experiments/own-xpu-runtime/stage2/packet49c-round2/submission/prepared/result-packet.md) |
| Qwen3.8 Flash-Next 125B-A6B Unsloth UD-IQ3_XXS (GGUF), lab's own Xe runtime, TP2, official MTP draft head target-verified, 23/25 split with draft on rank 1 | 2x Arc Pro B70 | **39.422009 conventional interval median (class-balanced; 39.269034 all-prompt median)**, fixed cold realistic suite at 4,096-position context, 128 tokens per prompt (owner-authorized same scope as 2026-10-13; strict 512-cap gate false and declared), 12/12 requests bit-exact vs arithmetic-v2 oracles; confirmation 39.386 (cards 0-1, run 2) and 39.378 (cards 2-3). Supersedes `cmv9j70v100v1le01q9jxyx2r` (38.157157); superseded 2026-10-17 by `cmvc9xc0f06o0le01x7afsrcw`; retained | [`cmv9wjmtj013gle01v8k1yg4v`](https://www.localmaxxing.com/runs/cmv9wjmtj013gle01v8k1yg4v) | [packet](../experiments/qwen38-flash-next-ud-iq3xxs-b70/data/20261015-own-rt-iq3-tp2-c4096-s23dr1-result-packet.md) |
| Qwen3.8 Flash-Next 125B-A6B Unsloth UD-IQ3_XXS (GGUF), lab's own Xe runtime, TP2, official MTP draft head target-verified, 24/24 split with draft on rank 0 | 2x Arc Pro B70 | **38.157157 conventional interval median (class-balanced; 38.004151 all-prompt median)**, fixed cold realistic suite at 4,096-position context, 128 tokens per prompt (owner-authorized same scope as 2026-10-13; strict 512-cap gate false and declared), 12/12 requests bit-exact vs arithmetic-v2 oracles; A-B-A confirmation 38.217/38.214 vs interleaved packet-44 control 37.794 all-prompt. Supersedes `cmv6pugme0020oa01fjrho6nx` (37.856264); superseded 2026-10-15 by `cmv9wjmtj013gle01v8k1yg4v`; retained | [`cmv9j70v100v1le01q9jxyx2r`](https://www.localmaxxing.com/runs/cmv9j70v100v1le01q9jxyx2r) | [packet](../experiments/qwen38-flash-next-ud-iq3xxs-b70/data/20261015-own-rt-iq3-tp2-c4096-s24dr0-result-packet.md) |
| Qwen3.8 Flash-Next 125B-A6B Unsloth UD-IQ3_XXS (GGUF), lab's own Xe runtime, TP2, official MTP draft head target-verified | 2x Arc Pro B70 | **37.856264 conventional interval median (class-balanced; 37.766554 all-prompt median)**, fixed cold realistic gate at 4,096-position context, 128 tokens per prompt, 12/12 requests bit-exact vs arithmetic-v2 CPU oracles. Superseded 2026-10-15 by `cmv9j70v100v1le01q9jxyx2r`; retained | [`cmv6pugme0020oa01fjrho6nx`](https://www.localmaxxing.com/runs/cmv6pugme0020oa01fjrho6nx) | [packet](../experiments/own-xpu-runtime/stage2/packet44-context/receipts-cards01-20261013-c4096/README.md); [suite result](../experiments/qwen38-flash-next-ud-iq3xxs-b70/data/20261013-own-rt-iq3-tp2-c4096-realistic-suite-v1-result.json); [attestation](../experiments/qwen38-flash-next-ud-iq3xxs-b70/data/20261013-own-rt-iq3-tp2-c4096-promotion-attestation.json) |
| Qwen3.8 Flash-Next 125B-A6B official FP8, TP4+EP4 deterministic full-decode graph, lossless MTP1, both reference Triton kernels | 4x Arc Pro B70 | **37.825654 conventional interval median (class-balanced)**, fixed cold realistic gate, one speculative token with every output pin equal to the MTP0 rows | [`cmtrmp3mj001fps01thcathd0`](https://www.localmaxxing.com/runs/cmtrmp3mj001fps01thcathd0) | [guide](../repro/qwen38-flash-next-fp8-tp4-mtp1-qsafused-b70-38tps-20260907/) |
| Qwen3.8 Flash-Next 125B-A6B official FP8, TP4+EP4 deterministic full-decode graph, MTP0, both reference Triton kernels | 4x Arc Pro B70 | **33.797067 conventional interval median (class-balanced)**, fixed cold realistic gate, no speculation. Superseded 2026-09-08 by `cmts8zca50032ps01e0ddqm18`; retained | [`cmtrmp37v001bps01a7fi46nf`](https://www.localmaxxing.com/runs/cmtrmp37v001bps01a7fi46nf) | [attestation](../experiments/qwen38-flash-next-fp8-b70/data/20260907-tp4-mtp0-a301-promotion-attestation.json) |
| Qwen3.6 35B Quark INT8, TP4 | 4x Arc Pro B70 | 93.551 output tok/s, strict deep gate | `cmqq4mw4c00yfqo01gb2ucgxj` | [packet](qwen36-35b-quark-int8-b70/README.md) |
| Qwen3.6 27B GGUF Q4_0, native DFlash5 + Xe2 M6 | 1x Arc Pro B70 | 47.819 median tok/s, fixed cold realistic gate | `cmrjbx8bc02g8mj01yzz2v701` | [evidence](../data/qwen36-27b-mtp-gguf-q4-b70-baselines/q6top1-aot-realistic128-r2-20260713.json) |
| MiniMax M2.7 AutoRound INT4 | 4x Arc Pro B70 | 65.752 output tok/s, quality-gated public row | `cmp6a5c1o00mpo3011hg8ncyp` | [packet](minimax-m27-int4-autoround-b70/README.md) |
| DeepSeek V4 Flash uniform-K160, TP4+EP | 4x Arc Pro B70 | **80.820 strict-suite high**, 78.287 three-suite median-of-medians, target-verified DSpark7 sharded target argmax | `cmrquta9905w3lg013m5vxoqx` | [packet](deepseek-v4-flash-k160-b70/README.md); [evidence](../experiments/deepseek-v4-flash-reap-xpu-b70/data/dspark-sharded-target-argmax-record-20260718.json); [raw receipt](../experiments/deepseek-v4-flash-reap-xpu-b70/data/dspark-sharded-target-argmax-record-20260718-raw-receipt.json); [repro](../repro/deepseek-v4-flash-k160-b70-80tps-20260718/README.md) |
| DeepSeek V4 Flash uniform-K160, TP4+EP nonspec | 4x Arc Pro B70 | 43.767 median tok/s, direct routed-MoE + wide-epoch oneCCL | `cmrmnp7h81nntmj01lfenydgj` | [ledger](../experiments/deepseek-v4-flash-reap-xpu-b70/results/experiment-ledger.md) |
| Nemotron 3.5 Lightning 30B-A3B UD-Q4_K_M | 1x Arc Pro B70 | **Withdrawal review recommended.** `72.169452 tok/s` observation; raw performance/canary files are not closed in-repo. | [`cmt9m8hgp00ysli017rhfj46x`](https://www.localmaxxing.com/runs/cmt9m8hgp00ysli017rhfj46x) | [repro](../repro/nemotron-35-lightning-30b-a3b-b70/README.md) |
| Ornith 1.5 9B Q8_0 | 1x Arc Pro B70 | **Withdrawal review recommended.** `49.588381 tok/s` observation; raw performance/canary files are not closed in-repo. | [`cmt9m8ht100yxli01gdop0ol4`](https://www.localmaxxing.com/runs/cmt9m8ht100yxli01gdop0ol4) | [repro](../repro/ornith-15-9b-q8-b70/README.md) |
| Qwen3.8 27B GGUF Q4_K_M, target-only TP1 | 1x Arc Pro B70 | **27.824790 tok/s**, historical all-prompt median; current class-balanced aggregation is **27.825726 tok/s** | [`cmt9m8i0b00z3li01o1ragvte`](https://www.localmaxxing.com/runs/cmt9m8i0b00z3li01o1ragvte) | [repro](../repro/qwen38-27b-q4km-tp1-b70/README.md) |
| Qwen3.8 27B official FP8/W8A16, dynamic MTP8, TP2 | 2x Arc Pro B70 | **Withdrawal recommended; no representative result.** Published 58.537756 used a 128-token cap and is diagnostic only. | [`cmtb5n45n0021qq01n13vly2h`](https://www.localmaxxing.com/runs/cmtb5n45n0021qq01n13vly2h) | [audit correction](../experiments/qwen38-27b-b70/notes/2026-08-27-qwen38-fp8-w8a16-mtp8-realistic-cold-result.md) |
| Qwen3.8 27B official FP8, MTP depth 5 + INT4 shortlist draft head, TP1 | 1x Arc Pro B70 | **54.223912 median tok/s on one card** (R312d-c one-pass verifier attention, 32,768-token context, host-memory input embedding), fixed cold realistic gate, lossless against a same-image no-MTP oracle; supersedes `cmu5wc2e50804lq01r0br2i5p` (54.325, R311b) and `cmu53h4l407o3lq01od0vwjrr` (53.430, R310, 24,576 tokens). The same payload was posted a second time in error and approved as `cmu6ytvxr082alq015dpjgiz4`; that duplicate is withheld in the chronology below and awaits upstream withdrawal | [`cmu6ytqyr0827lq01b76whp6d`](https://www.localmaxxing.com/runs/cmu6ytqyr0827lq01b76whp6d) | [packet](../packages/qwen38-27b-fp8-tp1-b70/README.md); [repro](../repro/qwen38-27b-fp8-vllm-tp1-b70/README.md) |
| Rapid model snapshots | 1x Arc Pro B70 | Multiple fixed cold realistic references | see [packet](rapid-model-snapshots-b70/README.md) | [performance index](scoreboard.md) |

Current measured-but-unsubmitted work belongs in its model packet, not this
public-submission index.

Date: 2026-08-27

**Audit correction:** the Qwen3.8 27B official-FP8/W8A16 TP2 dynamic-MTP8
attempts measured `58.537756` and `58.244309 tok/s` conventional but used a
128-token output cap, below the required 512-token promotion cap. The first
chronological run was prematurely submitted and approved as
[`cmtb5n45n0021qq01n13vly2h`](https://www.localmaxxing.com/runs/cmtb5n45n0021qq01n13vly2h).
It contains 12 unique requests, 128 output tokens each, streamed token-ID
timing, `cached_tokens=0` throughout, and target-verified MTP8 accepted tokens;
those properties make it useful screening evidence but do not close the final
performance gate. Withdrawal is recommended.

The earlier `146.814 tok/s` singleton is a selected high-acceptance diagnostic
fixture and is excluded from public headline graphs. The
`1,094 tok/s` c64 observation remains neural.download aggregate evidence
because the LocalMaxxing speed-test schema has no aggregate-throughput field;
publishing it as scalar `tokSOut` would mislabel it as single-stream decode.
MTP9 remains a measured negative and was not submitted.

Queue:
[`../data/localmaxxing-qwen38-27b-official-fp8-w8a16-tp2-dynamic-mtp8-realistic-58tok-20260827.queue.json`](../data/localmaxxing-qwen38-27b-official-fp8-w8a16-tp2-dynamic-mtp8-realistic-58tok-20260827.queue.json).
Receipt:
[`../data/localmaxxing-responses/qwen38-27b-official-fp8-w8a16-tp2-dynamic-mtp8-realistic-20260827.response.json`](../data/localmaxxing-responses/qwen38-27b-official-fp8-w8a16-tp2-dynamic-mtp8-realistic-20260827.response.json).

Date: 2026-08-26

Five new 1x Intel Arc Pro B70 package records were server-dry-run validated,
submitted, read back through the authenticated API, and immediately approved.
The 2026-08-27 integrity audit later retained only Qwen Q4 TP1 as a strict
headline; the other four require withdrawal review for the reasons above.
Each public record links both its neural.download model page and its repository
reproduction packet. LocalMaxxing accepts one context length and one scalar
output-throughput value per speed-test record, so context curves were not
collapsed into a headline value. Raw aggregate-throughput observations were
also withheld because the schema has no dedicated aggregate field; publishing
them as `tokSOut` would conflate multi-user aggregate and single-stream decode.

| Label | LocalMaxxing ID | Model | GPUs | Context | tok/s out | TTFT (ms) | tok/s total |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `ornith-15-35b-a3b-q4km-b70-twelve-feature-realistic-131tok-20260826` | [`cmt9m8gvg00yeli01ylok5hfn`](https://www.localmaxxing.com/runs/cmt9m8gvg00yeli01ylok5hfn) | Ornith 1.5 35B-A3B Q4_K_M | 1 | 8192 | **131.460231** | 153.244 | 126.681261 |
| `lfm25-26b-q8-b70-realistic-132tok-20260826` | [`cmt9m8h6i00ymli018jvpod9i`](https://www.localmaxxing.com/runs/cmt9m8h6i00ymli018jvpod9i) | LFM2.5 2.6B Q8_0 | 1 | 8192 | **132.351606** | — | — |
| `nemotron35-lightning-30b-a3b-udq4km-b70-realistic-72tok-20260826` | [`cmt9m8hgp00ysli017rhfj46x`](https://www.localmaxxing.com/runs/cmt9m8hgp00ysli017rhfj46x) | Nemotron 3.5 Lightning 30B-A3B UD-Q4_K_M | 1 | 8192 | **72.169452** | — | — |
| `ornith-15-9b-q8-b70-realistic-49tok-20260826` | [`cmt9m8ht100yxli01gdop0ol4`](https://www.localmaxxing.com/runs/cmt9m8ht100yxli01gdop0ol4) | Ornith 1.5 9B Q8_0 | 1 | 8192 | **49.588381** | — | — |
| `qwen38-27b-q4km-b70-tp1-target-only-realistic-27tok-20260826` | [`cmt9m8i0b00z3li01o1ragvte`](https://www.localmaxxing.com/runs/cmt9m8i0b00z3li01o1ragvte) | Qwen3.8 27B Q4_K_M, target-only TP1 | 1 | 8192 | **27.824790** (submitted all-prompt; current class-balanced `27.825726`) | 255.418 | 27.455580 |

Queue: [`../data/localmaxxing-neural-download-top-results-20260826.queue.json`](../data/localmaxxing-neural-download-top-results-20260826.queue.json).
Receipt: [`../data/localmaxxing-responses/neural-download-top-results-20260826.response.json`](../data/localmaxxing-responses/neural-download-top-results-20260826.response.json).

Date: 2026-08-18

Model: `ggml-org/Qwen3.8-27B-GGUF`, Q4_K_M target-only llama.cpp/SYCL TP2 on
two ASRock Intel Arc Pro B70 GPUs.

| Label | LocalMaxxing ID | GPUs | Input | Output | tok/s out | tok/s total | Validation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `qwen38-27b-q4km-b70-tp2-target-only-49.718tok-20260815` | [`cmsy530c70cpwms01bl1sjk6g`](https://www.localmaxxing.com/en/runs/cmsy530c70cpwms01bl1sjk6g) | 2 | suite median 56 | suite median 512 | **49.717503 conventional median over 99 intervals** | 48.802352 median wall full-natural output | **approved target-only Q4_K_M record**: fixed 12-prompt suite, each prompt exactly once cold, 12/12 `cached_tokens=0`, no prompt/KV/context/response/ngram/history reuse and no speculation. The device-local Q4_K gate/up/SwiGLU fusion retained 12/12 exact complete-output hashes against the accepted target-only oracle. [Queue](../experiments/qwen38-27b-b70/localmaxxing/qwen38-27b-q4km-tp2-target-only-49.718tok-20260815.queue.json); [receipt](../data/localmaxxing-responses/qwen38-27b-q4km-tp2-target-only-20260818.json). |

Date: 2026-08-13

Model: `unsloth/Muse-Glimmer-30B-GGUF`, UD-Q8_K_XL target with a pretrained
BF16 DFlash assistant, llama.cpp/SYCL TP4 on four Intel Arc Pro B70 GPUs.

| Label | LocalMaxxing ID | GPUs | Input | Output | tok/s out | tok/s total | Validation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `muse-glimmer-30b-udq8-b70-tp4-llamacpp-woq-dflash-realistic-161tok-20260813` | [`cmss8515c00n0ms01n3begqgg`](https://www.localmaxxing.com/en/runs/cmss8515c00n0ms01n3begqgg) | 4 | suite median 88 | suite median 512 | **161.899580 conventional median over 99 intervals** | 49.335108 median wall full-natural output | **approved target-verified Q8 record**: frozen 15-prompt suite, each prompt exactly once cold, 15/15 `cached_tokens=0`, no prompt/KV/context/response/ngram/history reuse, one active generation. Pretrained BF16 DFlash proposals are verified by the UD-Q8_K_XL target. Fixed-N16 oneDNN WOQ uses BF16-rounded activations, direct S8 group32/F16-scale weights, F32 accumulation/output, and distributed ARGMAX. p10 `108.573501`, mean `175.812769`, bootstrap lower `127.081911`; full-natural after-TTFT median `68.585537`. The record is Q8/target-verified, not BF16/lossless or universally token-exact. [Queue](../data/localmaxxing-muse-glimmer-30b-ud-q8-k-xl-b70-tp4-woq-dflash-161tok-20260813.queue.json); [receipt](../data/localmaxxing-responses/muse-glimmer-30b-udq8-b70-tp4-woq-dflash-20260813.json). |

Date: 2026-07-18

Model: `0xSero/DeepSeek-V4-Flash-180B`, experimental uniform-K160 checkpoint,
vLLM/XPU TP4+EP on four Intel Arc Pro B70 GPUs.

| Label | LocalMaxxing ID | GPUs | Input | Output | tok/s out | tok/s total | Validation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `deepseek-v4-flash-k160-b70-tp4-dspark7-sharded-target-argmax-realistic-80.820tok-20260718` | `cmrquta9905w3lg013m5vxoqx` | 4 | suite median 62 | 128 | **80.820 high strict-suite median 1-100 after TTFT**; 78.287 three-suite median-of-medians | 67.763 median wall full128 | **current target-verified record**: guarded greedy-only target verification projects local 32,320-token vocabulary shards, gathers tiny top-1 pairs, and commits target IDs through native SYCL without full 129,280-token logits all-gather or FP32 sampler materialization. Independent strict medians are 80.820 / 76.900 / 78.287 tok/s; all 36 realistic requests are cache-zero, and four ordered canary suites pass 24/24. One active generation; unchanged K160 target verifies accepted tokens at M=8. [Structured evidence](../experiments/deepseek-v4-flash-reap-xpu-b70/data/dspark-sharded-target-argmax-record-20260718.json); [raw receipt](../experiments/deepseek-v4-flash-reap-xpu-b70/data/dspark-sharded-target-argmax-record-20260718-raw-receipt.json). |
| `deepseek-v4-flash-k160-b70-tp4-dspark7-m8-router-realistic-80.164tok-20260718` | `cmrqp2uoa05ublg01lh6yluj8` | 4 | suite median 62 | 128 | **80.164 median 1-100 after TTFT** | 62.997 median wall full128 | **superseded target-verified record**: one native M=8 submission fuses biased top-k, gather, normalization, and routed scaling with bit-exact IDs and FP32 weights. Independent strict medians are 75.846 / 77.573 / 80.164 tok/s; all 36 realistic requests are cache-zero, and four ordered canary suites pass 24/24. One active generation; unchanged K160 target verifies accepted tokens at M=8. Evidence `/mnt/fast-ai/bench-results/deepseek-v4-flash-xpu/dspark7-m8-router-fused-candidate-20260718T1815Z`. |
| `deepseek-v4-flash-k160-b70-tp4-dspark7-m8-w8a16-n128-realistic-78.288tok-20260718` | `cmrqlp9je05thlg01q4igkk0x` | 4 | suite median 62 | 128 | **78.288 median 1-100 after TTFT** | 63.060 median wall full128 | **superseded target-verified record**: selective oneDNN W8A16 removes activation quantization for four M=8 dense families and N128 improves the Xe2 routed-MXFP4 tile. Independent strict medians are 78.288 / 74.410 / 76.938 tok/s; all 36 realistic requests are unique and cache-zero, and four ordered canary suites pass 24/24. W8A16 is quality-gated rather than claimed bitwise row-invariant (maximum observed BF16 difference 0.0078125). One active generation; unchanged K160 target verifies accepted tokens at M=8. Evidence `/mnt/fast-ai/bench-results/deepseek-v4-flash-xpu/dspark7-m8-w8a16-n128-candidate-20260718T2130Z`. |
| `deepseek-v4-flash-k160-b70-tp4-dspark7-m8-compressor-realistic-71.507tok-20260718` | `cmrql07qs05t4lg01p86jjybx` | 4 | suite median 62 | 128 | **71.507 median 1-100 after TTFT** | 57.567 median wall full128 | **current target-verified record**: exact M=8 strided-batch compressor projections preserve independent-row accumulation while deleting seven GEMM submissions per compressor. Independent strict medians are 69.344 / 71.507 / 70.249 tok/s; all 36 realistic requests are fresh and cache-zero, and four exact suites pass 24/24. One active generation; unchanged K160 target verifies accepted tokens at M=8. Evidence `/mnt/fast-ai/bench-results/deepseek-v4-flash-xpu/dspark7-xpu-compressor-m8-candidate-20260718T2030Z`. |
| `deepseek-v4-flash-k160-b70-tp4-dspark7-replicated-w1-realistic-67.501tok-20260718` | `cmrqjhpmz05snlg01ujiehc0u` | 4 | suite median 62 | 128 | **67.501 median 1-100 after TTFT** | 54.563 median wall full128 | **current target-verified record**: only the small Markov W1 embedding is replicated, removing seven all-reduces while expensive W2 remains sharded and persistent. Independent strict medians are 65.657 / 67.501 / 67.182 tok/s, all 36 realistic requests are fresh and cache-zero, and four six-case exact suites pass. One active generation; unchanged K160 target verifies accepted tokens at M=8. Evidence `/mnt/fast-ai/bench-results/deepseek-v4-flash-xpu/dspark7-xpu-replicated-w1-candidate-20260718T1800Z`. |
| `deepseek-v4-flash-k160-b70-tp4-dspark7-persistent-markov-realistic-66.479tok-20260718` | `cmrqiovsv05s6lg012d8v5nz8` | 4 | suite median 62 | 128 | **66.479 median 1-100 after TTFT** | 54.806 median wall full128 | **current target-verified record**: fixed device buffers and direct-output operations remove allocation/cat/copy overhead from the seven-step Markov transaction while keeping W1/W2 sharded. The exact four-card component saves 0.786613 ms/cycle at the slowest rank. Independent strict medians are 65.674 / 66.479 / 63.559 tok/s, all 36 realistic requests are fresh and cache-zero, and four six-case exact suites pass. One active generation; unchanged K160 target verifies accepted tokens at M=8. Evidence `/mnt/fast-ai/bench-results/deepseek-v4-flash-xpu/dspark7-xpu-persistent-markov-bundle-20260718T1640Z`. |
| `deepseek-v4-flash-k160-b70-tp4-dspark7-piecewise-exactm7-realistic-64.661tok-20260718` | `cmrpymqh505mxlg01tzg3e0yl` | 4 | suite median 62 | 128 | **64.661 median 1-100 after TTFT** | 51.581 median wall full128 | **current target-verified record**: one active generation uses the official three-stage DSpark7 draft in a private breakable PIECEWISE graph captured at exact M=7; the unchanged K160 target verifies accepted tokens at M=8. Independent strict medians are 64.661 / 61.725 / 64.275 tok/s, all 36 realistic requests are fresh and cache-zero, and three six-case exact suites pass. Full draft graph was correctness-rejected and fixed DSpark5 regressed. Evidence `/mnt/fast-ai/bench-results/deepseek-v4-flash-xpu/dspark7-xpu-targetpw-draftpw-exactm7-20260718T0556Z`. |

Date: 2026-07-16

Model: `0xSero/DeepSeek-V4-Flash-180B`, experimental uniform-K160 checkpoint,
vLLM/XPU TP4+EP on four Intel Arc Pro B70 GPUs.

| Label | LocalMaxxing ID | GPUs | Input | Output | tok/s out | tok/s total | Validation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `deepseek-v4-flash-k160-b70-tp4-mtp1-qnorm-routeportfolio-realistic-63.851tok-20260716` | `cmrocpuhq029hlg01g3yzglko` | 4 | suite median 62 | 128 | **63.851 median 1-100 after TTFT** | 53.224 median wall full128 | **current target-verified record**: a predeclared portfolio extends fused QNorm/RoPE/FP8-KV insertion to verifier M=2 and selects direct remap plus two fixed 12-slot N64 compact MXFP4 GEMMs with canonical clamp-SwiGLU and generic gather. The standalone route component remains below its unchanged 0.50 ms gate and is not claimed independently. Four physical B70s pass 336/336 changed graph cases bitwise; the guarded production wrapper passes another 84/84. Same-binary B-A-B medians are 62.516 / 61.718 / 63.851 tok/s; 70/70 exact captures pass across positions 28/58 and every qualifying request is cached-zero. Evidence `/mnt/fast-ai/bench-results/deepseek-v4-flash-xpu/qnorm-routeportfolio-candidate-b2-20260716T2255Z`. |
| `deepseek-v4-flash-k160-b70-tp4-mtp1-m2-router-realistic-63.350tok-20260716` | `cmrncv39w003ylg01hogleazo` | 4 | suite median 62 | 128 | **63.350 median 1-100 after TTFT** | 52.972 median wall full128 | **superseded target-verified record**: exact trace arguments identified 40 target-router `[2,160]`, K6 calls per cycle. One native submission selects, normalizes, and scales both verifier rows. Four physical B70s pass 160/160 changed eager and 128/128 graph-replay M=2 cases bitwise, with the generalized M=1 path passing the same counts. A same-build flag-off control reaches 59.108 versus independent candidate suites at 62.883/63.350; 70/70 exact captures pass across positions 28/58 and every request is cached-zero. Evidence `/mnt/fast-ai/bench-results/deepseek-v4-flash-xpu/mtp1-m2-router-norm-candidate-20260716T0605Z`. |
| `deepseek-v4-flash-k160-b70-tp4-mtp1-m2-mhc-realistic-60.264tok-20260716` | `cmrmvjbok1np3mj01p9il8486` | 4 | suite median 62 | 128 | **60.264 median 1-100 after TTFT** | 50.329 median wall full128 | **superseded target-verified record**: one native command launches independent 256-thread workgroups for both M=2 verifier rows while preserving the proven M=1 reduction and BF16 arithmetic boundaries. Four-card changed-input eager/graph gates are bitwise exact and save 0.962-0.971 ms across 85 boundaries. Independent cold suites reach 60.264/59.292 versus 57.412; 70/70 exact captures pass across positions 28/58 and every request is cached-zero. Evidence `/mnt/fast-ai/bench-results/deepseek-v4-flash-xpu/mtp1-m2-mhc-single-kernel-candidate-20260716T0210Z`. |
| `deepseek-v4-flash-k160-b70-tp4-mtp1-m2-fusion-realistic-57.412tok-20260716` | `cmrmrgce51nojmj01bbxoruuu` | 4 | suite median 62 | 128 | **57.412 median 1-100 after TTFT** | 48.498 median wall full128 | **superseded target-verified record**: exact shared clamped-SwiGLU/dynamic-FP8 quantization covers verifier M=2, and generic M=2 routed MoE uses exact fused clamp/SiLU without losing expert grouping or cross-row weight reuse. Independent strict suites reach 57.412/56.952 versus the 55.704 record; 70/70 exact capture suites pass after both suites across former rollover positions 28/58, and all 444 requests are cached-zero. Evidence `/mnt/fast-ai/bench-results/deepseek-v4-flash-xpu/mtp1-m2-fusion-candidate-20260716T000928Z`. |
| `deepseek-v4-flash-k160-b70-tp4-mtp1-direct-wideepoch-realistic-55.704tok-20260715` | `cmrmoyenp1no3mj01fz2gjzo6` | 4 | suite median 62 | 128 | **55.704 median 1-100 after TTFT** | 46.899 median wall full128 | **current target-verified record**: exact direct M=1 routed MoE accelerates the attached draft layer while row-exact batched compressors and selective M=2 W8A16 retain the target verifier; wide-epoch oneCCL removes the readiness rollover. Matching strict suites reach 55.704/55.668, 70/70 exact captures pass including 50 after both suites and former failure positions 28/58, all requests are cached-zero, and all worker maps contain the selected libccl. Evidence `/mnt/fast-ai/bench-results/deepseek-v4-flash-xpu/mtp1-direct-moe-wideepoch-candidate-20260715T2315Z`. |
| `deepseek-v4-flash-k160-b70-tp4-direct-moe-wideepoch-realistic-43.767tok-20260715` | `cmrmnp7h81nntmj01lfenydgj` | 4 | suite median 62 | 128 | **43.767 median 1-100 after TTFT** | 39.281 median wall full128 | **current trustworthy nonspeculative record**: exact router normalization plus direct M=1 routed-MoE gather removes generic intermediates in 40 normal MoE layers. A same-build direct-off control reaches 41.991/42.155; four strict candidate suites reach 43.767/43.699/43.694/43.668 with all 48 rows cached-zero. The oneCCL Arc readiness identity is widened from an 11-bit reused counter to a 24-bit collective epoch plus 7-bit communicator tag; 70/70 exact captures pass across former failures 28 and 58. Evidence `/mnt/fast-ai/bench-results/deepseek-v4-flash-xpu/nospec-direct-moe-wideepoch-candidate-20260715T2220Z`. |
| `deepseek-v4-flash-k160-b70-tp4-native-m1-router-realistic-41.733tok-20260715` | `cmrmjd3io1nn1mj013stqoe4b` | 4 | suite median 62 | 128 | **41.733 median 1-100 after TTFT** | 37.625 median wall full128 | **current trustworthy nonspeculative record**: a SIMD16 Xe2 kernel replaces generic M=1 bias-add/radix-top-k/gather in 40 normal MoE layers while preserving raw weights and existing normalization. Four cards pass 40/40 changed-input epochs; two strict suites reach 41.733/41.514 versus a same-commit flag-off control at 40.068. Twenty exact captures pass, including ten after both suites, and all requests are cached-zero. Evidence `/mnt/fast-ai/bench-results/deepseek-v4-flash-xpu/nospec-m1-router-candidate-20260715T2021Z`. |
| `deepseek-v4-flash-k160-b70-tp4-mtp1-bmm-compressor-realistic-55.524tok-20260715` | `cmrmgacdq1nmimj01i4sfqytp` | 4 | suite median 62 | 128 | **55.524 median 1-100 after TTFT** | 47.475 median wall full128 | **current target-verified record**: a strided-batch FP32 compressor keeps the verifier rows independent while sharing one graph node and weight view. Both real K160 compressor shapes pass 40/40 changing eager and graph replays on all four cards; two strict suites reach 55.524/54.709, 20/20 sustained exact captures pass, all requests are cached-zero, and acceptance is 77.96%. Evidence `/mnt/fast-ai/bench-results/deepseek-v4-flash-xpu/mtp1-rowexact-bmm-w8a16-m2-candidate-20260715T2000Z`. |
| `deepseek-v4-flash-k160-b70-tp4-mtp1-rowexact-w8a16m2-realistic-54.465tok-20260715` | `cmrmfivhg1nmamj012e3138my` | 4 | suite median 62 | 128 | **54.465 median 1-100 after TTFT** | 46.485 median wall full128 | **current target-verified record**: four selective target projection families use one row-exact M=2 W8A16 call instead of the verifier's W8A8 fallback. Four cards × four shapes × 40 changing epochs pass bit-for-bit; two strict suites reach 54.465/54.445, 20/20 sustained exact captures pass, every request is cached-zero, and acceptance is 77.68%. Evidence `/mnt/fast-ai/bench-results/deepseek-v4-flash-xpu/mtp1-rowexact-w8a16-m2-candidate-20260715T1945Z`. |
| `deepseek-v4-flash-k160-b70-tp4-mtp1-rowexact-realistic-50.017tok-20260715` | `cmrmetch81nm3mj01w1pidsyt` | 4 | suite median 62 | 128 | **50.017 median 1-100 after TTFT** | 43.623 median wall full128 | **current target-verified record**: attached MTP drafts one token; exact M=1-per-row FP32 compressor projections repair a sustained M=2 graph-state failure. Twenty ordered exact captures pass, including ten after two strict suites; support is 49.420 tok/s, every request cached-zero, and measured acceptance is 77.42%. Evidence `/mnt/fast-ai/bench-results/deepseek-v4-flash-xpu/mtp1-compressor-rowexact-graph-oneccl1712-20260715T1840Z`. |
| `deepseek-v4-flash-k160-b70-tp4-repeatability-correct-allreduce-route-realistic-40.170tok-20260715` | `cmrmebmzg1nm0mj01k30nv6vw` | 4 | suite median 62 | 128 | **40.170 median 1-100 after TTFT** | 36.390 median wall full128 | **current trustworthy record**: vLLM `93fde4186` makes BF16 KV/RoPE write regions disjoint; exact-version oneCCL 2021.17.2 routes only all-reduces above 128 KiB around the corrupt prefill SYCL path while retaining fast decode collectives. Ten exact captures pass 10/10; strict support is 40.096 tok/s and all 24 rows are cold/cached-zero. Worker maps confirm the selected hashed libccl and matching SYCL/UR runtime. Evidence `/mnt/fast-ai/bench-results/deepseek-v4-flash-xpu/nospec-graph-oneccl1712-bf16-allreduce128k-preload094-cache-fix-20260715T1530Z`. |
| `deepseek-v4-flash-k160-b70-tp4-fused-qnorm-rope-kv-insert-realistic-40.136tok-20260715` | `cmrm601ig1hsmmj017npoivfd` | 4 | suite median 62 | 128 | **40.136 median 1-100 after TTFT** | 37.968 median wall full128 | **historical speed evidence, not repeatability-certified**: exact focused QNorm/RoPE/direct-KV gates passed before submission, but later consecutive changed-prompt testing exposed deterministic wrong arithmetic on the unmodified large-SYCL-allreduce path. Retain the row; use `cmrmebmzg1nm0mj01k30nv6vw` as the current quality authority. Evidence `/mnt/fast-ai/bench-results/deepseek-v4-flash-xpu/fused-qnorm-rope-kv-insert-candidate-20260715T1040Z`. |
| `deepseek-v4-flash-k160-b70-tp4-split-fp8-b4-qk16-realistic-40.021tok-20260715` | `cmrlnp01l12q4mj01p58ynsyd` | 4 | suite median 62 | 128 | **40.021 median 1-100 after TTFT** | 37.843 median wall full128 | **superseded trustworthy record**: 4-head/16-warp QK geometry exposes more Xe2 parallelism while retaining four-warp tiled PV. Focused output is bitwise exact; changed-input graph replay is `1073 -> 437 -> 1073`; all 12 strict rows are cold/cached-zero. p10 39.608. Evidence `/mnt/fast-ai/bench-results/deepseek-v4-flash-xpu/split-fp8-geometry-b4-qk16-recordidentity-20260715T0144Z`. |
| `deepseek-v4-flash-k160-b70-tp4-shared-expert-fused-act-quant-realistic-34.067tok-20260715` | `cmrlf1hn609glmj019rsjdl4r` | 4 | suite median 62 | 128 | **34.067 median 1-100 after TTFT** | 30.653 median wall full128 | **superseded trustworthy record**: exact clamp-at-10 SwiGLU + dynamic E4M3FN quant feeds canonical W8A8 shared-down while retaining selective W8A16 elsewhere. Paired strict runs reached 34.067/34.050, all cold/cached-zero; sequential replay, exact canaries, executable gates, and frozen `101! - 1` pass. Evidence `/mnt/fast-ai/bench-results/deepseek-v4-flash-xpu/shared-expert-fused-act-quant-20260715T0140Z`. |
| `deepseek-v4-flash-k160-b70-tp4-w8a16-high4-realistic-33.434tok-20260714` | `cmrlb675r0705mj01k9psoub0` | 4 | suite median 62 | 128 | **33.434 median 1-100 after TTFT** | 30.218 median wall full128 | **current trustworthy record**: W8A16 only for fused WQA/WKV, Q-B, O-B, and shared gate/up; shared-down stays W8A8. Two strict runs reached 33.434/33.363, all cold/cached-zero. Sequential replay, exact canaries, frozen `101! - 1`, and executable quality gates pass; the known intermittent K160 CJK-corruption floor remains documented. Evidence `/mnt/fast-ai/bench-results/deepseek-v4-flash-xpu/w8a16-high4-no-shared-down-20260714T2346Z`. |
| `deepseek-v4-flash-k160-b70-tp4-mhc-post-pre-m1-single-realistic-30.340tok-20260714` | `cmrl9xiwe06zzmj01cof0k38p` | 4 | suite median 62 | 128 | **30.340 median 1-100 after TTFT** | 27.663 median wall full128 | **current trustworthy record**: one 256-thread Xe2 kernel preserves the BF16 producer boundary while fusing M=1 MHC post/pre; standard oneCCL remains unchanged. Three strict runs reached 30.340/30.214/30.240, combined 36-prompt median 30.271. Forty changing microcases, graph replay, sequential exact canaries, and every cold/cached-zero row pass. Evidence `/mnt/fast-ai/bench-results/deepseek-v4-flash-xpu/mhc-post-pre-m1-single-gmem95-20260714T1921Z`. |
| `deepseek-v4-flash-k160-b70-tp4-w8a8-woa-corrected-realistic-30.239tok-20260714` | `cmrl2619q06hwmj011j5rtnbt` | 4 | suite median 62 | 128 | **30.239 median 1-100 after TTFT** | 28.880 median wall full128 | **superseded trustworthy record**: standard dense scale grids are prepacked once while special `wo_a` BMM scales remain canonical. Two strict serial suites reached 30.230/30.239; sequential exact canaries and all 12 cold/cached-zero rows pass. Evidence `/mnt/fast-ai/bench-results/deepseek-v4-flash-xpu/tp4-w8a8-woa-corrected-n64-20260714T1940Z`. |
| `deepseek-v4-flash-k160-b70-tp4-block-fp8-w8a16-realistic-33.887tok-20260714` | `cmrl12pke06ehmj01i9a1f0gu` | 4 | suite median 62 | 128 | 33.887 median 1-100 after TTFT | 32.187 median wall full128 | **invalid historical submission**: generic prepack transposed special `wo_a` BMM scales. Corrected W8A16 is also quality-rejected by the frozen long-math gate. Do not cite as a record. |
| `deepseek-v4-flash-k160-b70-tp4-fp8-scale-prepack-realistic-30.295tok-20260714` | `cmrl0rf5u06b6mj01y1s9ew2u` | 4 | suite median 62 | 128 | 30.295 median 1-100 after TTFT | 28.904 median wall full128 | **invalid historical submission**: generic prepack transposed special `wo_a` BMM scales. Do not cite as a record. |
| `deepseek-v4-flash-k160-b70-tp4-inplace-allreduce-realistic-29.913tok-20260714` | `cmrkz6vo7061fmj01v09nwz72` | 4 | suite median 62 | 128 | **29.913 median 1-100 after TTFT** | 28.578 median wall full128 | **superseded policy-compliant record**: mutation-declared TP-only in-place reduction for 87 contiguous BF16 `[1,4096]` outputs; changed-input graph replay and exact canaries passed. Two valid strict suites reached 29.913 and 29.911 with all 12 prompts cold/cached-zero and no speculation/reuse. Evidence `/mnt/fast-ai/bench-results/deepseek-v4-flash-xpu/tp4-inplace-ar-candidate-20260714T1920Z`; queue `experiments/deepseek-v4-flash-reap-xpu-b70/localmaxxing/deepseek-v4-flash-k160-tp4-inplace-allreduce-realistic-20260714.queue.json`. |
| `deepseek-v4-flash-k160-b70-tp4-split-fp8-attn-realistic-29.822tok-20260714` | `cmrkxoavs05uimj01p9ix2dtk` | 4 | suite median 69 | 128 | **29.822 median 1-100 after TTFT** | 28.460 median wall full128 | **superseded policy-compliant record**: one active generation, fixed realistic suite, 12 unique cold prompts, `cached_tokens=0` throughout, no speculation/reuse. Split QK/LSE plus 8-by-64 tiled PV reads paged UE8M0 FP8 KV directly and preserves runtime lengths and learned sinks. p10 `29.426`, mean `29.764`, exact arithmetic/copy/Paris/JSON canaries passed. Evidence `/mnt/fast-ai/bench-results/deepseek-v4-flash-xpu/tp4-split-fp8-attn-recordidentity-20260714T1733Z`; queue `experiments/deepseek-v4-flash-reap-xpu-b70/localmaxxing/deepseek-v4-flash-k160-tp4-split-fp8-attn-realistic-20260714.queue.json`. K160 is a hash-pruned performance artifact, not a quality-certified final pack. |
| `deepseek-v4-flash-k160-b70-tp4-direct-fp8-attn-realistic-21.545tok-20260714` | `cmrkw8db205nymj01gl5bbmsc` | 4 | suite median 69 | 128 | **21.545 median 1-100 after TTFT** | see queue | **superseded direct-attention record**: graph-captured Triton reads paged UE8M0 FP8 KV directly, uses device runtime lengths, and applies learned sinks. All cold/cached-zero and exact canary gates passed. Evidence `/mnt/fast-ai/bench-results/deepseek-v4-flash-xpu/tp4-direct-fp8-attn-20260714T1500Z`; queue `experiments/deepseek-v4-flash-reap-xpu-b70/localmaxxing/deepseek-v4-flash-k160-tp4-direct-fp8-attn-realistic-20260714.queue.json`. |

Earlier approved DeepSeek K160 progression is preserved in the experiment
queues and ledger: native mHC `10.0161` (`cmrkt8m9g053umj01vgw9zlyw`), direct
mHC `10.09033` (`cmrkts5bg0578mj018fmka2ue`), no-copy/no-MTP `10.11537`
(`cmrku8z0l05ahmj01raa1794f`), context-bounded sparse `14.03864`
(`cmrkuloel05almj015vfgot4o`), and C4 full-selection bypass `14.37840`
(`cmrkuv0is05dwmj01e6mdztv7`). Consult the queue JSON for exact identities;
do not compare rows whose native-mHC, context, graph, or prompt-detail fields
differ.

Date: 2026-06-27

Model: `unsloth/gemma-4-26B-A4B-it-GGUF`, Gemma 4 26B A4B Q8 lane.

Status: active Gemma 4 Q8 B70 optimization. As of 2026-06-27, Gemma rows in
this ledger that were submitted from synthetic, repeated, or filled-long
benchmarks are classified as **diagnostic / pre-final-gate** unless they link a
passing fixed realistic prompt-suite result. Do not cite them as representative
real-world decode throughput. Keep single-replica records separate from four
independent replica aggregate capacity, and keep natural-stop, short-prompt
sustained, and filled-long sustained shapes separate.

Hardware note for the Gemma 4 26B submissions: these were run on a headless
Supermicro AMD Threadripper PRO 5955WX platform with 128 GB DDR4 and Intel Arc
Pro B70 32 GB GPUs. The `cmqwkedg303jeqr013z753j62` submission used one B70
replica on GPU0, but is now diagnostic/pre-final-gate until revalidated; the
host has four B70s available for parallel single-replica experiments.

Required current submission gate: fixed realistic prompt suite, one cold
response per prompt, `cached_tokens=0` every row, no prompt/KV/context/response
reuse or n-gram/history acceleration, target model/quantization unchanged,
verified speculation only, and primary metric
`median_tok_s_1_100_after_ttft`.

The Gemma table below is a historical submission ledger. Rows that do not link
a passing fixed-suite realistic-gate artifact are **diagnostic / pre-final-gate
only**, even if their original labels used `fresh` or the first measured row had
`cached_tokens=0`. A single synthetic/filled-long row0 is not enough for a
current headline claim or a new LocalMaxxing submission.

Date: 2026-07-13

Model: `Qwen/Qwen3.6-27B`, GGUF `Q4_0` target with native Q8_0 DFlash draft,
llama.cpp/SYCL on one Intel Arc Pro B70.

| Label | LocalMaxxing ID | GPUs | Input | Output | tok/s out | tok/s total | Validation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `qwen36-27b-q4_0-b70-llamacpp-xe2m6-q6top1-dflash5-realistic-47tok-20260713` | `cmrjbx8bc02g8mj01yzz2v701` | 1 | suite median 69 | 128 | **47.819 median 1-100 after TTFT** | 32.923 median wall full128 | **policy-compliant fused draft-head record**: fixed realistic suite, 12 unique cold prompts, `cached_tokens=0` throughout, target-verified native DFlash5. The exact Q6_K x Q8_1 M=6 draft LM-head plus raw-greedy top-1 boundary removes full draft-logit materialization/readback while retaining ordinary-logit rollback on compact-read failure. A matching AOT control reproduced `44.221 tok/s`; the candidate confirmed at `47.819 tok/s`, an `8.14%` end-to-end fusion gain and `8.05%` over the prior public record. Strict p10 `39.870`, mean `46.639`, TTFT `1156.511 ms`; a first independent strict candidate passed at `47.114`. Evidence `data/qwen36-27b-mtp-gguf-q4-b70-baselines/q6top1-aot-realistic128-r2-20260713.json`, queue `experiments/qwen27-dflash-sycl-b70/localmaxxing/qwen36-27b-q4_0-xe2-m6-q6top1-dflash5-realistic-47tok-20260713.queue.json`, approved response `data/localmaxxing-responses/qwen36-27b-q4_0-xe2-m6-q6top1-aot-20260713.submit.log`. |
| `qwen36-27b-q4_0-b70-llamacpp-xe2m6-gateup-down-gdncache-dflash5-realistic-44tok-20260713` | `cmrj8s2sy02a4mj01f18hanvc` | 1 | suite median 69 | 128 | **44.255 median 1-100 after TTFT** | 31.762 median wall full128 | **policy-compliant compositional fusion record**: fixed realistic suite, 12 unique cold prompts, `cached_tokens=0` throughout, target-verified native DFlash5. This BMG-AOT row stacks the exact GDN snapshot-cache commit fusion onto the 187-projection Xe2 M6 path, removing the recurrent-state copy tail while retaining joint gate/up and canonical-metadata down DPAS. It improves the matching `42.641` record by `3.79%`; strict p10 `38.147`, mean `44.348`, TTFT `1155.477 ms`. Evidence `data/qwen36-27b-mtp-gguf-q4-b70-baselines/xe2-m6-full187-joint-gdncache-aot-realistic128-20260713T130908Z.json`, queue `experiments/qwen27-dflash-sycl-b70/localmaxxing/qwen36-27b-q4_0-xe2-m6-gateup-down-gdncache-dflash5-20260713.queue.json`, approved response `data/localmaxxing-responses/qwen36-27b-q4_0-xe2-m6-gateup-down-gdncache-aot-20260713.submit.log`. |
| `qwen36-27b-q4_0-b70-llamacpp-xe2m6-gateup-down-dflash5-realistic-42tok-20260713` | `cmrj8fygq029ymj01e2404psy` | 1 | suite median 69 | 128 | **42.641 median 1-100 after TTFT** | 30.166 median wall full128 | **policy-compliant joint gate/up plus canonical-down Xe2 verifier record**: fixed realistic suite, 12 unique cold prompts, `cached_tokens=0` throughout, target-verified native DFlash5. BMG-AOT llama.cpp `9976 (e3546c794)`, graph off, Q8_0 target KV and F16 draft KV. The guarded pack set contains 130 Q4_0 gate/up plus 57 Q4_0 down tensors; same-layer gate/up shares one quantization and ESIMD submission, while down consumes canonical Q8_1 metadata to remove the earlier sum error. Real down shadow max error `1.01e-7`; strict p10 `37.012`, mean `42.957`, TTFT `1162.638 ms`. The supporting JIT row reached `45.484`. Evidence `data/qwen36-27b-mtp-gguf-q4-b70-baselines/xe2-m6-hybridquant-full187-joint-aot-realistic128-20260713T1305Z.json`, queue `experiments/qwen27-dflash-sycl-b70/localmaxxing/qwen36-27b-q4_0-xe2-m6-gateup-down-dflash5-20260713.queue.json`, approved response `data/localmaxxing-responses/qwen36-27b-q4_0-xe2-m6-gateup-down-aot-20260713.submit.log`. |
| `qwen36-27b-q4_0-b70-llamacpp-xe2m6-dflash5-realistic-39tok-20260713` | `cmriq995z0210mj01fl13xmuc` | 1 | suite median 69 | 128 | **39.249 median 1-100 after TTFT** | 28.697 median wall full128 | **policy-compliant realistic suite and first integrated Xe2 DPAS verifier win**: fixed `qwen36-27b-autoround-int4-b70-realistic-v1`, 12 unique prompts each once cold, `cached_tokens=0` every row, no prompt/KV/context/response/history reuse, native DFlash5 accepted tokens verified by the unchanged Q4_0 target. BMG-AOT llama.cpp `9976 (e3546c794)`, graph off, Q8_0 target KV, F16 draft KV, all 130 Q4_0 gate/up weights offline-packed into the signed-s4 N16/K32 layout, M=6 INT4xINT8 DPAS with one-workgroup SLM reduction. Real AOT shadow oracle max error `0.000363`; strict p10 `33.790`, mean `39.726`, TTFT `1168.469 ms`. A separate JIT support row measured `40.338`; the conservative AOT result is submitted. Evidence `data/qwen36-27b-mtp-gguf-q4-b70-baselines/xe2-m6-full130-aot-native-dflash5-realistic128-20260713T043137Z.json`, queue `experiments/qwen27-dflash-sycl-b70/localmaxxing/qwen36-27b-q4_0-xe2-m6-dflash5-20260713.queue.json`, approved response `data/localmaxxing-responses/qwen36-27b-q4_0-xe2-m6-dflash5-aot-20260713.submit.log`. |

Date: 2026-07-11

Model: `webhie/Qwen3.6-27B-int4-AutoRound`, AutoRound INT4 W4A16 plus runtime
INT8 target LM-head BF16 scales and runtime INT4 draft LM-head BF16 scales,
vLLM/XPU TP2 on two Intel Arc Pro B70 GPUs.

| Label | LocalMaxxing ID | GPUs | Input | Output | tok/s out | tok/s total | Validation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `qwen36-27b-webhie-int4-autoround-b70-vllm-tp2-public-oneccl-mtp3-draftgraph-82tok-20260711` | `cmrgjjw8n004qmj01cp91qxl0` | 2 | suite median 69 | 512 | **82.894 median 1-100 after TTFT** | 73.290 median wall full output | **policy-compliant realistic suite and graph-boundary win**: fixed `qwen36-27b-autoround-int4-b70-realistic-v1`, 12 unique prompts each once cold, `cached_tokens=0` every row, no prompt/KV/context/response/history reuse, target-verified MTP3. Pinned public oneCCL fixes target all-reduce graph replay; a default-off opaque compiled all-gather boundary avoids Inductor's XPU-graph-incompatible functional `wait_tensor` and enables exact intrinsic-MTP draft graph capture. Conservative p10 `72.752`, mean `83.101`, TTFT `748.908 ms`; integrated full-quality high `85.394` passed exact cases, repeat128, baseline parity, and the 1K needle. A swapped four-GPU crossover measured graph `81.580/79.637` versus eager `75.664/77.308`, +`5.39%` on average. Result packet `results/qwen36-27b-autoround-int4-b70/tp2-public-oneccl-draftgraph-20260711.json`, queue `experiments/qwen36-27b-autoround-int4-b70/localmaxxing/qwen36-27b-webhie-int4-tp2-draftgraph-20260711.queue.json`, approved response `data/localmaxxing-responses/qwen36-27b-webhie-int4-tp2-draftgraph-20260711.submit.log`. |
| `qwen36-27b-webhie-int4-autoround-b70-vllm-tp2-public-oneccl-mtp3-cg8-78tok-20260711` | `cmrghhs27004cmj01dijk9r9f` | 2 | suite median 69 | 512 | **78.226 median 1-100 after TTFT** | 69.879 median wall full output | **policy-compliant realistic suite and new mechanism**: fixed `qwen36-27b-autoround-int4-b70-realistic-v1`, 12 unique prompts each once cold, `cached_tokens=0` every row, no prompt/KV/context/response/history reuse, target-verified MTP3. Pinned public oneCCL parent `b52f40c` / libccl `4ceafd1` fixes the installed runtime's packed-verifier XPUGraph collective corruption; direct `256/256` and graph `512/512` oracles passed on both ranks. Conservative isolated p10 `69.963`, mean `78.598`, TTFT `750.031 ms`; separate full-quality high `81.341` passed exact cases, repeat128, baseline parity, and the 1K needle. The `3.98%` run delta is inside the established `4.4%` variance band, so `78.226` is the submitted headline. Result packet `results/qwen36-27b-autoround-int4-b70/tp2-public-oneccl-4ceafd1-20260711.json`, queue `experiments/qwen36-27b-autoround-int4-b70/localmaxxing/qwen36-27b-webhie-int4-tp2-public-oneccl-20260711.queue.json`, approved response `data/localmaxxing-responses/qwen36-27b-webhie-int4-tp2-public-oneccl-20260711.submit.log`. |

Date: 2026-07-03

Model: `Intel/Qwen3.6-27B-int4-AutoRound`, AutoRound INT4 W4A16, vLLM/XPU on
one Intel Arc Pro B70.

| Label | LocalMaxxing ID | GPUs | Input | Output | tok/s out | tok/s total | Validation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `qwen36-27b-webhie-int4-autoround-b70-vllm-realistic-int8lmhead-bf16scale-draftint4-replayssm-mtp3-cg8-68tok-current-confirm-20260706` | `cmr9atqb800msqr01u760xh0t` | 1 | 69 | 512 | **68.236 median 1-100 after TTFT** | 61.551 median wall full output | **policy-compliant realistic suite, current Qwen27 best measured valid row**: fixed `qwen36-27b-autoround-int4-b70-realistic-v1`, each prompt once, `cached_tokens=0` every row, no prompt/KV/context/response reuse, no n-gram/history acceleration, `qwen3_next_mtp` accepted tokens verified by the target model. Same recipe as the approved `67.519` ReplaySSM target-INT8/draft-INT4 row, with repeat64 quality passed and matched baseline. Treat as a small variance-sensitive current confirm, not a new mechanism. Primary p10 `62.317`, mean `67.830`, TTFT median `479.146 ms`. Result packet `results/qwen36-27b-autoround-int4-b70/webhie-int8lmhead-bf16scale-draftint4-replayssm-current-confirm-20260706.json`, queue `experiments/qwen36-27b-autoround-int4-b70/localmaxxing/qwen36-27b-webhie-int4-int8lmhead-bf16scale-draftint4-replayssm-current-confirm-20260706.queue.json`, approved response `data/localmaxxing-responses/qwen36-27b-webhie-int4-int8lmhead-bf16scale-draftint4-replayssm-current-confirm-20260706.submit.log`. |
| `qwen36-27b-webhie-int4-autoround-b70-vllm-realistic-int8lmhead-bf16scale-draftint4-replayssm-mtp3-cg8-67tok-20260706` | `cmr8rg5d900glqr01g4fesy6i` | 1 | 69 | 512 | **67.519 median 1-100 after TTFT** | 61.272 median wall full output | **policy-compliant realistic suite, superseded Qwen27 row**: fixed `qwen36-27b-autoround-int4-b70-realistic-v1`, each prompt once, `cached_tokens=0` every row, no prompt/KV/context/response reuse, no n-gram/history acceleration, `qwen3_next_mtp` accepted tokens verified by the target model. Config builds on the webhie BF16-scale INT8 target LM-head lane with ReplaySSM exact GDN state handling, commit-in-forward, and runtime INT4 draft LM-head BF16 scales. Headline uses the conservative solo confirmation (`67.519`) rather than the one-off `68.481` high; same-window native slot-copy vs PyTorch slot-management controls showed the new native slot-copy op was not the speed source (`66.871` native vs `67.300` fallback). Repeat64 quality passed and matched baseline. Primary p10 `62.663`, mean `68.154`, TTFT median `477.851 ms`. Result packet `results/qwen36-27b-autoround-int4-b70/webhie-int8lmhead-bf16scale-draftint4-replayssm-20260706.json`, queue `experiments/qwen36-27b-autoround-int4-b70/localmaxxing/qwen36-27b-webhie-int4-int8lmhead-bf16scale-draftint4-replayssm-20260706.queue.json`, approved response `data/localmaxxing-responses/qwen36-27b-webhie-int4-int8lmhead-bf16scale-draftint4-replayssm-20260706.submit2.log`. First POST failed only because top-level `quantization` exceeded the API's length limit; queue was shortened while retaining full details in notes/engineFlags. |
| `qwen36-27b-webhie-int4-autoround-b70-vllm-realistic-int8lmhead-bf16scale-mtp3-cg8-65tok-20260703` | `cmr5iu3gk00bfq901nidgcana` | 1 | 69 | 128 | **65.276 median 1-100 after TTFT** | 49.172 median wall full128 | **policy-compliant realistic suite, superseded Qwen27 record**: fixed `qwen36-27b-autoround-int4-b70-realistic-v1`, each prompt once, `cached_tokens=0` every row, no prompt/KV/context/response reuse, no n-gram/history acceleration, `qwen3_next_mtp` accepted tokens verified by the target model. Config matches the promoted webhie MTP3/cg8 runtime INT8 LM-head lane plus BF16 scale storage (`VLLM_XPU_LM_HEAD_INT8_BF16_SCALES=1`), preserving INT8 LM-head weights while reducing scale bandwidth/format cost. Full quality gate passed and matched the prior webhie INT8-LM-head baseline, including 32-repeat stability and 1K long-context needle with cached tokens zero. Strict fresh BF16-scale support rows: `65.005`, `64.864`; same-window FP32-scale controls: `64.234`, `64.090`; baseline reconfirm: `64.431`; primary p10 `59.609`, mean `65.077`, TTFT median `603.580 ms`. Result packet `results/qwen36-27b-autoround-int4-b70/webhie-int8-lmhead-bf16scale-20260703.json`, queue `experiments/qwen36-27b-autoround-int4-b70/localmaxxing/qwen36-27b-webhie-int4-int8lmhead-bf16scale-20260703.queue.json`, approved response `data/localmaxxing-responses/qwen36-27b-webhie-int4-int8lmhead-bf16scale-20260703.submit.log`. |
| `qwen36-27b-webhie-int4-autoround-b70-vllm-realistic-int8lmhead-mtp3-cg8-64tok-20260703` | `cmr576apv0079q901i6dvsh0l` | 1 | 69 | 128 | **64.306 median 1-100 after TTFT** | 48.194 median wall full128 | **policy-compliant realistic suite, webhie AutoRound variant**: fixed `qwen36-27b-autoround-int4-b70-realistic-v1`, each prompt once, `cached_tokens=0` every row, no prompt/KV/context/response reuse, no n-gram/history acceleration, `qwen3_next_mtp` accepted tokens verified by the target model. Config matches the promoted MTP3/cg8 lane plus `VLLM_XPU_LM_HEAD_INT8=1`; label as `webhie/Qwen3.6-27B-int4-AutoRound + runtime INT8 LM-head`, separate from the Intel checkpoint row. Full quality gate passed and matched the prior Intel INT8-LM-head baseline, including 32-repeat stability and 1K long-context needle. Initial webhie support row: `63.336`; same-window Intel INT8-LM-head control: `62.366`; primary p10 `59.496`, mean `63.615`, TTFT median `605.938 ms`. Result packet `results/qwen36-27b-autoround-int4-b70/webhie-int8-lmhead-20260703.json`, queue `experiments/qwen36-27b-autoround-int4-b70/localmaxxing/qwen36-27b-webhie-int4-int8lmhead-20260703.queue.json`, approved response `data/localmaxxing-responses/qwen36-27b-webhie-int4-int8lmhead-20260703.submit.log`. |
| `qwen36-27b-int4-autoround-b70-vllm-realistic-int8lmhead-mtp3-cg8-62tok-20260703` | `cmr4zkcxb003yq9018408i1pn` | 1 | 69 | 128 | **62.628 median 1-100 after TTFT** | 47.656 median wall full128 | **policy-compliant realistic suite, separate runtime-quantized variant**: fixed `qwen36-27b-autoround-int4-b70-realistic-v1`, each prompt once, `cached_tokens=0` every row, no prompt/KV/context/response reuse, no n-gram/history acceleration, target model unchanged, `qwen3_next_mtp` accepted tokens verified by the target model. Config matches the promoted MTP3/cg8 lane plus `VLLM_XPU_LM_HEAD_INT8=1`, which keeps the BF16 `lm_head` resident but uses a default-off transient per-output-channel INT8 LM-head projection; label as `AutoRound INT4 W4A16 + runtime INT8 LM-head`, not the original BF16-LM-head AutoRound identity. Full quality gate passed and matched baseline, including 32-repeat stability and 1K long-context needle. Same-window BF16-LM-head control: `53.332`; INT8 repeat: `62.276`; primary run p10 `58.104`, mean `62.998`, TTFT median `606.575 ms`. Result packet `results/qwen36-27b-autoround-int4-b70/int8-lmhead-20260703.json`, patch `patches/qwen36-27b-autoround-int4-b70/vllm-xpu-lm-head-int8-quality-pass-20260703.patch`, queue `experiments/qwen36-27b-autoround-int4-b70/localmaxxing/qwen36-27b-int4-int8lmhead-20260703.queue.json`, approved response `data/localmaxxing-responses/qwen36-27b-int4-int8lmhead-20260703.submit.log`. |
| `qwen36-27b-int4-autoround-b70-vllm-realistic-promotesource-mtp3-cg8-53tok-20260703` | `cmr4gokx90061nv01lhoe3ft8` | 1 | 69 | 128 | **53.522 median 1-100 after TTFT** | 42.545 median wall full128 | **policy-compliant realistic suite**: fixed `qwen36-27b-autoround-int4-b70-realistic-v1`, each prompt once, `cached_tokens=0` every row, no prompt/KV/context/response reuse, no n-gram/history acceleration, target model/quant unchanged, `qwen3_next_mtp` accepted tokens verified by the target model. Config: TP1, XPU graph on, `num_speculative_tokens=3`, `max_cudagraph_capture_size=8`, `MAX_NUM_BATCHED_TOKENS=1024`, `VLLM_XPU_GDN_PROMOTE_ACCEPTED_SPEC_STATE=1`, `VLLM_XPU_GDN_NONSPEC_POSTPROCESS_ACCEPTED_STATE=0`. Quality suite passed and matched baseline. Support rows: `54.861` and `53.992`; same-window plain-MTP3/cg8 control: `48.345`. Result packet `results/qwen36-27b-autoround-int4-b70/promote-source-noacceptedpost-20260703.md`, queue `experiments/qwen36-27b-autoround-int4-b70/localmaxxing/qwen36-27b-int4-promotesource-20260703.queue.json`, approved response `data/localmaxxing-responses/qwen36-27b-int4-promotesource-20260703.submit2.log`. First POST failed only because top-level `promptTokens` was `68.5`; queue was corrected to integer `69` while preserving per-prompt token counts in `engineFlags`. |

Date: 2026-07-04

Model: `unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF`, GGUF
`UD-Q4_K_XL`, llama.cpp/SYCL on one Intel Arc Pro B70.

| Label | LocalMaxxing ID | GPUs | Input | Output | tok/s out | tok/s total | Validation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `qwen3-30b-a3b-instruct-2507-udq4-llamacpp-realistic128` | `cmr6rr2kv008imn019frg0x3m` | 1 | suite median 65 | 128 | **107.484 median 1-100 after TTFT** | 94.118 median wall full128 | **policy-compliant rapid realistic suite**: fixed `rapid-model-snapshots-b70-realistic-v1`, 12 unique prompts, each prompt once, llama.cpp `cache_prompt=false`, `cached_tokens=0` every row, no prompt/KV/context checkpoint/response reuse, no n-gram/history acceleration, no speculation. Config: `Qwen3-30B-A3B-Instruct-2507-UD-Q4_K_XL.gguf`, HF revision `eea7b2be5805a5f151f8847ede8e5f9a9284bf77`, llama.cpp/SYCL on one B70, `ctx=4096`, `batch=1024`, `ubatch=256`, FlashAttention on, f16 KV. Primary p10 `106.898`, mean `104.993`, full-output after-TTFT median `107.421`, TTFT median `166.953 ms`. Result packet `results/rapid-model-snapshots-b70/qwen3-30b-a3b-instruct-2507-udq4/README.md`, evidence `data/rapid-model-snapshots-b70/qwen3-30b-a3b-instruct-2507-udq4-llamacpp-faon-nocacheprompt-realistic128-20260704T193409Z.json`, queue `experiments/rapid-model-snapshots-b70/localmaxxing/qwen3-30b-a3b-instruct-2507-udq4-llamacpp-realistic128-20260704.queue.json`, approved response `data/localmaxxing-responses/qwen3-30b-a3b-instruct-2507-udq4-llamacpp-realistic128-20260704.submit.log`. A quick four-GPU runtime sweep found no reproducible sub-percent knob win; this is a first-pass rapid snapshot, not a deep per-model optimization lane. |

Date: 2026-07-04

Model: `unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF`, GGUF
`UD-Q4_K_XL`, llama.cpp/SYCL on one Intel Arc Pro B70.

| Label | LocalMaxxing ID | GPUs | Input | Output | tok/s out | tok/s total | Validation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `qwen3-coder-30b-a3b-instruct-udq4-llamacpp-realistic128` | `cmr6w2ekt00gimn01orbith22` | 1 | suite median 65 | 128 | **108.117 median 1-100 after TTFT** | 94.754 median wall full128 | **policy-compliant rapid realistic suite**: fixed `rapid-model-snapshots-b70-realistic-v1`, 12 unique prompts, each prompt once, llama.cpp server prompt cache disabled with `--cache-ram 0`, per-request `cache_prompt=false`, `cached_tokens=0` every row, no prompt/KV/context checkpoint/response reuse, no n-gram/history acceleration, no speculation. Config: `Qwen3-Coder-30B-A3B-Instruct-UD-Q4_K_XL.gguf`, HF revision `b17cb02dd882d5b6ab62fc777ad2995f19668350`, llama.cpp/SYCL on one B70, `ctx=4096`, `batch=1024`, `ubatch=256`, `POLL=100`, FlashAttention on, f16 KV. Primary p10 `106.573`, mean `105.328`, full-output after-TTFT median `107.897`, TTFT median `164.129 ms`. Result packet `results/rapid-model-snapshots-b70/qwen3-coder-30b-a3b-instruct-udq4/README.md`, evidence `data/rapid-model-snapshots-b70/qwen3-coder-30b-a3b-instruct-udq4-llamacpp-faon-cacheoff-poll100-confirm-ctx4096-realistic128-20260704T214053Z.json`, queue `experiments/rapid-model-snapshots-b70/localmaxxing/qwen3-coder-30b-a3b-instruct-udq4-llamacpp-realistic128-20260704.queue.json`, approved response `data/localmaxxing-responses/qwen3-coder-30b-a3b-instruct-udq4-llamacpp-realistic128-20260704.submit.log`. Same-window quick screen found only sub-percent movement, so treat this as a useful first-pass model snapshot, not a deep optimization lane. |

Date: 2026-07-04

Model: `bartowski/DeepSeek-Coder-V2-Lite-Instruct-GGUF`, GGUF `Q4_K_M`,
llama.cpp/SYCL on one Intel Arc Pro B70.

| Label | LocalMaxxing ID | GPUs | Input | Output | tok/s out | tok/s total | Validation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `deepseek-coder-v2-lite-q4km-llamacpp-realistic128` | `cmr6zbkbw00hpmn01nq858vcg` | 1 | suite median 64 | 128 | **57.097 median 1-100 after TTFT** | 53.414 median wall full128 | **policy-compliant rapid realistic suite, coder-model reference**: fixed `rapid-model-snapshots-b70-realistic-v1`, 12 unique prompts, each prompt once, llama.cpp server prompt cache disabled with `--cache-ram 0`, per-request `cache_prompt=false`, `cached_tokens=0` every row, no prompt/KV/context checkpoint/response reuse, no n-gram/history acceleration, no speculation. Config: `DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf`, HF revision `8f248fa2072348f77a8bc37754e470de1f61866e`, llama.cpp/SYCL on one B70, `ctx=2048`, `batch=1024`, `ubatch=256`, FlashAttention on, f16 KV. Primary p10 `56.932`, mean `57.083`, full-output after-TTFT median `56.711`, TTFT median `139.827 ms`; same-recipe support row `57.212 tok/s`; `ctx=4096` baseline `56.033 tok/s`. Result packet `results/rapid-model-snapshots-b70/deepseek-coder-v2-lite-q4km/README.md`, evidence `data/rapid-model-snapshots-b70/deepseek-coder-v2-lite-q4km-llamacpp-faon-cacheoff-ctx2048-confirm-realistic128-20260704T231049Z.json`, queue `experiments/rapid-model-snapshots-b70/localmaxxing/deepseek-coder-v2-lite-q4km-llamacpp-realistic128-20260704.queue.json`, approved response `data/localmaxxing-responses/deepseek-coder-v2-lite-q4km-llamacpp-realistic128-20260704.submit.log`. Concurrent four-GPU screen rows underreported and were not used as headline. |

Date: 2026-07-04

Model: `bartowski/nvidia_Nemotron-Cascade-2-30B-A3B-GGUF`, GGUF `Q4_K_M`,
llama.cpp/SYCL on one Intel Arc Pro B70.

| Label | LocalMaxxing ID | GPUs | Input | Output | tok/s out | tok/s total | Validation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `nemotron-cascade-2-30b-a3b-q4km-llamacpp-realistic128` | `cmr7128uq00jdmn01dn0uttm7` | 1 | suite median 65 | 128 | **50.904 median 1-100 after TTFT** | 43.119 median wall full128 | **policy-compliant rapid realistic suite, Nemotron-family reference**: fixed `rapid-model-snapshots-b70-realistic-v1`, 12 unique prompts, each prompt once, llama.cpp server prompt cache disabled with `--cache-ram 0`, per-request `cache_prompt=false`, `cached_tokens=0` every row, no prompt/KV/context checkpoint/response reuse, no n-gram/history acceleration, no speculation. Config: `nvidia_Nemotron-Cascade-2-30B-A3B-Q4_K_M.gguf`, HF revision `931b595fc71b7ca14fb9d935af011f69f7c0434c`, llama.cpp/SYCL on one B70, `ctx=2048`, `batch=1024`, `ubatch=256`, `poll=50`, FlashAttention on, f16 KV, `--jinja`, `--reasoning off`. Primary p10 `50.877`, mean `50.896`, full-output after-TTFT median `50.789`, TTFT median `449.159 ms`; output preview check showed normal prose, zero reasoning deltas, and no visible `<think>` leakage. Quick ctx/batch/ubatch/poll/thread probes all landed around `50.7-50.9 tok/s`, so this is an expected-performance snapshot, not a frontier optimization lane. Result packet `results/rapid-model-snapshots-b70/nemotron-cascade-2-30b-a3b-q4km/README.md`, evidence `data/rapid-model-snapshots-b70/nemotron-cascade-2-30b-a3b-q4km-llamacpp-faon-cacheoff-ctx2048-confirm-realistic128-20260704T235714Z.json`, queue `experiments/rapid-model-snapshots-b70/localmaxxing/nemotron-cascade-2-30b-a3b-q4km-llamacpp-realistic128-20260704.queue.json`, approved response `data/localmaxxing-responses/nemotron-cascade-2-30b-a3b-q4km-llamacpp-realistic128-20260704.submit2.log`. First POST failed only because the payload used `engineName=llama.cpp-sycl`; the accepted queue uses LocalMaxxing's `llama.cpp` enum and keeps SYCL details in notes/runtime metadata. |

Date: 2026-07-04

Model: `unsloth/GLM-4.7-Flash-GGUF`, GGUF `UD-Q4_K_XL`,
llama.cpp/SYCL on one Intel Arc Pro B70.

| Label | LocalMaxxing ID | GPUs | Input | Output | tok/s out | tok/s total | Validation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `glm-4.7-flash-udq4-llamacpp-realistic128` | `cmr6xkr2f00gomn01k4u2dua8` | 1 | suite median 62 | 128 | **40.769 median 1-100 after TTFT** | 38.165 median wall full128 | **policy-compliant rapid realistic suite, valid/modest GLM-4.7-Flash reference**: fixed `rapid-model-snapshots-b70-realistic-v1`, 12 unique prompts, each prompt once, llama.cpp server prompt cache disabled with `--cache-ram 0`, per-request `cache_prompt=false`, `cached_tokens=0` every row, no prompt/KV/context checkpoint/response reuse, no n-gram/history acceleration, no speculation. Config: `GLM-4.7-Flash-UD-Q4_K_XL.gguf`, HF revision `0d32489ecb9db6d2a4fc93bd27ef01519f95474d`, llama.cpp/SYCL on one B70, `ctx=4096`, `batch=1024`, `ubatch=256`, `POLL=100`, FlashAttention on, f16 KV. Primary p10 `40.019`, mean `40.261`, full-output after-TTFT median `40.678`, TTFT median `206.206 ms`. Result packet `results/rapid-model-snapshots-b70/glm-4.7-flash-udq4/README.md`, evidence `data/rapid-model-snapshots-b70/glm-4.7-flash-udq4-llamacpp-faon-cacheoff-poll100-confirm-ctx4096-realistic128-20260704T221455Z.json`, queue `experiments/rapid-model-snapshots-b70/localmaxxing/glm-4.7-flash-udq4-llamacpp-realistic128-20260704.queue.json`, approved response `data/localmaxxing-responses/glm-4.7-flash-udq4-llamacpp-realistic128-20260704.submit.log`. Faster `~44 tok/s` rows appeared only in concurrent four-GPU screens, so the promoted row uses the conservative standalone confirmation. |

Date: 2026-07-04

Model: `bartowski/microsoft_Phi-4-mini-instruct-GGUF`, GGUF Q4_K_M and Q8_0,
llama.cpp/SYCL on one Intel Arc Pro B70.

| Label | LocalMaxxing ID | GPUs | Input | Output | tok/s out | tok/s total | Validation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `phi4-mini-instruct-q4km-llamacpp-realistic128` | `cmr6yazhe00hcmn01i5gz2xe0` | 1 | suite median 60 | 128 | **96.548 median 1-100 after TTFT** | 91.750 median wall full128 | **policy-compliant rapid realistic suite, Q4_K_M compact reference**: fixed `rapid-model-snapshots-b70-realistic-v1`, 12 unique prompts, each prompt once, llama.cpp server prompt cache disabled with `--cache-ram 0`, per-request `cache_prompt=false`, `cached_tokens=0` every row, no prompt/KV/context checkpoint/response reuse, no n-gram/history acceleration, no speculation. Config: `microsoft_Phi-4-mini-instruct-Q4_K_M.gguf`, HF revision `7ff82c2aaa4dde30121698a973765f39be5288c0`, llama.cpp/SYCL on one B70, `ctx=4096`, `batch=1024`, `ubatch=256`, FlashAttention on, f16 KV. Primary p10 `96.351`, mean `97.461`, full-output after-TTFT median `96.580`, TTFT median `69.937 ms`; same-recipe standalone repeat `96.574 tok/s`. Result packet `results/rapid-model-snapshots-b70/phi4-mini-instruct-gguf/README.md`, evidence `data/rapid-model-snapshots-b70/phi4-mini-instruct-q4km-llamacpp-faon-cacheoff-confirm-ctx4096-realistic128-20260704T224303Z.json`, queue `experiments/rapid-model-snapshots-b70/localmaxxing/phi4-mini-instruct-q4km-llamacpp-realistic128-20260704.queue.json`, approved response `data/localmaxxing-responses/phi4-mini-instruct-q4km-llamacpp-realistic128-20260704.submit.log`. Concurrent four-GPU screen rows were lower and are support-only. |
| `phi4-mini-instruct-q8-llamacpp-realistic128` | `cmr6yazvy00hgmn01s5rtowwa` | 1 | suite median 60 | 128 | **72.246 median 1-100 after TTFT** | 67.592 median wall full128 | **policy-compliant rapid realistic suite, Q8_0 compact higher-quality reference**: same strict suite and no-cache policy as the Q4 row, no speculation or history acceleration. Config: `microsoft_Phi-4-mini-instruct-Q8_0.gguf`, HF revision `7ff82c2aaa4dde30121698a973765f39be5288c0`, llama.cpp/SYCL on one B70, `ctx=4096`, `batch=1024`, `ubatch=256`, FlashAttention on, f16 KV. Primary p10 `71.908`, mean `72.588`, full-output after-TTFT median `72.159`, TTFT median `119.457 ms`; same-recipe support row `72.884 tok/s`. Result packet `results/rapid-model-snapshots-b70/phi4-mini-instruct-gguf/README.md`, evidence `data/rapid-model-snapshots-b70/phi4-mini-instruct-q8-llamacpp-faon-cacheoff-confirm2-ctx4096-realistic128-20260704T224430Z.json`, queue `experiments/rapid-model-snapshots-b70/localmaxxing/phi4-mini-instruct-q8-llamacpp-realistic128-20260704.queue.json`, approved response `data/localmaxxing-responses/phi4-mini-instruct-q8-llamacpp-realistic128-20260704.submit.log`. |

Date: 2026-07-04

Model: `unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF`, GGUF
`UD-Q4_K_XL`, llama.cpp/SYCL on one Intel Arc Pro B70.

| Label | LocalMaxxing ID | GPUs | Input | Output | tok/s out | tok/s total | Validation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `mistral-small-3.2-24b-instruct-2506-udq4-llamacpp-realistic128` | `cmr6ura7300e4mn01yrdw7wto` | 1 | suite median 616 | 128 | **27.297 median 1-100 after TTFT** | 20.634 median wall full128 | **policy-compliant rapid realistic suite, valid/modest dense-model reference**: fixed `rapid-model-snapshots-b70-realistic-v1`, 12 unique prompts, each prompt once, llama.cpp server prompt cache disabled with `--cache-ram 0`, per-request `cache_prompt=false`, `cached_tokens=0` every row, no prompt/KV/context checkpoint/response reuse, no n-gram/history acceleration, no speculation. Config: `Mistral-Small-3.2-24B-Instruct-2506-UD-Q4_K_XL.gguf`, HF revision `b750ec2299225e492f1bd27cab88a0a595fa848f`, llama.cpp/SYCL on one B70, `ctx=4096`, `batch=1024`, `ubatch=256`, FlashAttention on, f16 KV. Primary p10 `27.126`, mean `27.356`, full-output after-TTFT median `27.224`, TTFT median `1501.774 ms`. Result packet `results/rapid-model-snapshots-b70/mistral-small-3.2-24b-instruct-2506-udq4/README.md`, evidence `data/rapid-model-snapshots-b70/mistral-small-3.2-24b-instruct-2506-udq4-llamacpp-faon-cacheoff-v2-ctx4096-realistic128-20260704T205443Z.json`, queue `experiments/rapid-model-snapshots-b70/localmaxxing/mistral-small-3.2-24b-instruct-2506-udq4-llamacpp-realistic128-20260704.queue.json`, approved response `data/localmaxxing-responses/mistral-small-3.2-24b-instruct-2506-udq4-llamacpp-realistic128-20260704.submit.log`. Q8 fit check passed but was only `16.380 tok/s`; quick Q4 knob screen found no easy win, so this is a useful expected-performance snapshot rather than a frontier lane. |

Date: 2026-07-04

Model: `unsloth/Qwen3.6-27B-MTP-GGUF`, GGUF `UD-Q4_K_XL`, llama.cpp/SYCL on
one Intel Arc Pro B70.

| Label | LocalMaxxing ID | GPUs | Input | Output | tok/s out | tok/s total | Validation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `qwen36-27b-mtp-gguf-q4-b70-llamacpp-realistic-mtp3-30tok-20260703` | `cmr6mn5ct0076mn01on3dnpyn` | 1 | 69 | 128 | **30.679 median 1-100 after TTFT** | 26.581 median wall full128 | **policy-compliant realistic suite, non-competitive model/runtime reference**: fixed `qwen36-27b-autoround-int4-b70-realistic-v1`, 12 unique prompts, each prompt once, `cached_tokens=0` every row, no prompt/KV/context checkpoint/response reuse, no n-gram/history acceleration, draft-MTP3 accepted tokens verified by the target GGUF model. Config: `Qwen3.6-27B-UD-Q4_K_XL.gguf`, llama.cpp/SYCL `9860 (fdb1db877)`, one B70, `ctx=4096`, `batch=1024`, `ubatch=256`, FlashAttention on, f16 KV, `n_max=3`, `n_min=0`, `p_min=0.00`, `--ctx-checkpoints 0`. Primary p10 `27.589`, mean `30.405`, full-output after-TTFT median `29.860`, TTFT median `499.824 ms`. Result packet `results/qwen36-27b-mtp-gguf-q4-b70/README.md`, evidence `data/qwen36-27b-mtp-gguf-q4-b70-baselines/llamacpp-mtp3-aot-np1-realistic128-20260703T060748Z.json`, queue `experiments/qwen36-27b-mtp-gguf-q4-b70/localmaxxing/qwen36-27b-gguf-q4-mtp3-20260703.queue.json`, approved response `data/localmaxxing-responses/qwen36-27b-gguf-q4-mtp3-20260703.submit.log`. This row is useful for expected-performance comparison but does not displace the faster AutoRound vLLM Qwen27 record. |

Date: 2026-07-03

Model: `unsloth/gemma-4-26B-A4B-it-GGUF`, Gemma 4 26B A4B Q8 lane,
llama.cpp/SYCL on one Intel Arc Pro B70.

| Label | LocalMaxxing ID | GPUs | Input | Output | tok/s out | tok/s total | Validation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `gemma4-26b-a4b-q8-b70-llamacpp-service-32k-smoke-20260703` | `cmr47ivql0045nv011pfdjlaa` | 1 | 32571 | 76 | **115.179 after TTFT** | 979.156 prompt+output wall | **approved long-context service / prompt-processing result, not the short-decode headline**: one cold near-32K request from `lc-24000-late`, `cached_tokens=0`, unique prompt, exact JSON retrieval passed, UD-Q8_K_XL target/verifier with Q4_0 MTP draft verified by target; `tokSPrefill=996.600`, TTFT `32682 ms`; supporting service ladder passed `32/32` long-context rows and `64/64` canary rows across four B70 lanes with average lane median prefill `1192.965 tok/s` and long-context decode `131.786 tok/s`; payload `data/localmaxxing-gemma4-26b-a4b-q8-b70-llamacpp-service-32k-20260703.payload.json`, response `data/localmaxxing-responses/gemma4-26b-a4b-q8-b70-llamacpp-service-32k-20260703.submit.log` |
| `gemma4-26b-a4b-q8-b70-llamacpp-realistic-finalpostnorm-faon-vmm-ctx32768-full512-124tok-20260701` | `cmr1u77na01k2ld01kalwzs1e` | 1 | suite median 69 | 512 | **124.977 median 1-100 after TTFT** | 108.581 median wall full512 | **policy-compliant realistic suite**: exact promoted full512 recipe rerun after the LM-head/Q8 subgroup experiment; fixed `gemma4-26b-a4b-q8-b70-realistic-v1`, each prompt once, `cached_tokens=0` every row, no prompt/KV/context/response reuse, no n-gram/history acceleration, UD-Q8_K_XL target/verifier with Q4_0 MTP draft verified by target; FA-on 32K/VMM VDR2 selected-down baseline plus `LLAMA_GEMMA4_FUSED_FINAL_POST_NORM_RESIDUAL=1`; reordered-Q8 VDR2, VDR2 selected-down fused weighted-sum, `LLAMA_SYCL_F16_P021_SMALL_NCOLS=1`, `LLAMA_SPEC_VERIFY_BULK_SAMPLED_IDS=1`, `FLASH_ATTN=on`, `GGML_SYCL_ENABLE_VMM=1`, `CTX_SIZE=32768`, `n_max=3`, `n_min=2`, `p_min=0.0475`, `UBATCH_SIZE=1024`, LM-head subgroup unset; p10 `103.836`, mean `122.474`, full512 after-TTFT `114.871`, TTFT median `178.694 ms`; valid but high-variance, with same exact batch support `121.591`, `119.264`, `113.633`; supersedes `cmr01nnet000mld01x2tt6qds` |
| `gemma4-26b-a4b-q8-b70-llamacpp-realistic-finalpostnorm-faon-vmm-ctx32768-full512-123tok-20260630` | `cmr01nnet000mld01x2tt6qds` | 1 | suite median 69 | 512 | **123.677 median 1-100 after TTFT** | 106.441 median wall full512 | **policy-compliant realistic suite**: fixed `gemma4-26b-a4b-q8-b70-realistic-v1`, each prompt once, `cached_tokens=0` every row, no prompt/KV/context/response reuse, no n-gram/history acceleration, UD-Q8_K_XL target/verifier with Q4_0 MTP draft verified by target; FA-on 32K/VMM VDR2 selected-down baseline plus `LLAMA_GEMMA4_FUSED_FINAL_POST_NORM_RESIDUAL=1`; reordered-Q8 VDR2, VDR2 selected-down fused weighted-sum, `LLAMA_SYCL_F16_P021_SMALL_NCOLS=1`, `LLAMA_SPEC_VERIFY_BULK_SAMPLED_IDS=1`, `FLASH_ATTN=on`, `GGML_SYCL_ENABLE_VMM=1`, `CTX_SIZE=32768`, `n_max=3`, `n_min=2`, `p_min=0.0475`, `UBATCH_SIZE=1024`; p10 `105.673`, mean `120.825`, full512 after-TTFT `110.683`, TTFT median `179.125 ms`; valid but high-variance, with second finalpost `116.551` and controls `117.873` / `114.709`; supersedes `cmqztiqdn02vnoe01egox6q3f` |
| `gemma4-26b-a4b-q8-b70-llamacpp-realistic-vdr2-selecteddown-faon-vmm-ctx32768-full512-121tok-20260629` | `cmqztiqdn02vnoe01egox6q3f` | 1 | suite median 69 | 512 | **121.414 median 1-100 after TTFT** | 105.881 median wall full512 | **policy-compliant realistic suite**: same FA-on 32K/VMM VDR2 selected-down baseline/control identity as the previous `117.914` row; fixed `gemma4-26b-a4b-q8-b70-realistic-v1`, each prompt once, `cached_tokens=0` every row, no prompt/KV/context/response reuse, no n-gram/history acceleration, UD-Q8_K_XL target/verifier with Q4_0 MTP draft verified by target; reordered-Q8 VDR2, VDR2 selected-down fused weighted-sum, `LLAMA_SYCL_F16_P021_SMALL_NCOLS=1`, `LLAMA_SPEC_VERIFY_BULK_SAMPLED_IDS=1`, `FLASH_ATTN=on`, `GGML_SYCL_ENABLE_VMM=1`, `CTX_SIZE=32768`, `n_max=3`, `n_min=2`, `p_min=0.0475`, `UBATCH_SIZE=1024`; LM-head experiment flags unset (`LLAMA_SYCL_Q8_0_LM_HEAD_1COL_DMMV=0`, `LLAMA_SYCL_Q8_0_LM_HEAD_1COL_NO_REORDER=0`); p10 `107.032`, mean `120.136`, full512 after-TTFT `110.391`, TTFT median `179.118 ms`; supporting same-family confirmation `119.948` plus lower variance rows `113.572`, `114.088`, `111.988`; supersedes the FA-on 32K/VMM `117.914` row |
| `gemma4-26b-a4b-q8-b70-llamacpp-realistic-vdr2-selecteddown-faon-vmm-ctx32768-full512-20260629` | `cmqzq5zu402troe01t774uyox` | 1 | suite median 69 | 512 | **117.915 median 1-100 after TTFT** | 106.807 median wall full512 | **policy-compliant realistic suite, superseded by same-family baseline row**: fixed `gemma4-26b-a4b-q8-b70-realistic-v1`, each prompt once, `cached_tokens=0` every row, no prompt/KV/context/response reuse, no n-gram/history acceleration, UD-Q8_K_XL target/verifier with Q4_0 MTP draft verified by target; reordered-Q8 VDR2, VDR2 selected-down fused weighted-sum, `FLASH_ATTN=on`, `GGML_SYCL_ENABLE_VMM=1`, `CTX_SIZE=32768`, `LLAMA_SYCL_F16_P021_SMALL_NCOLS=1`, `LLAMA_SPEC_VERIFY_BULK_SAMPLED_IDS=1`, `n_max=3`, `n_min=2`, `p_min=0.0475`, `UBATCH_SIZE=1024`; p10 `107.807`, mean `118.881`, full512 after-TTFT `110.958`, TTFT median `180.169 ms`; superseded by `cmqztiqdn02vnoe01egox6q3f` at `121.414` and then `cmr01nnet000mld01x2tt6qds` at `123.677` |
| `gemma4-26b-a4b-q8-b70-llamacpp-realistic-vdr2-selecteddown-reordervdr2-full512-repeat-20260629` | `cmqyrpox4021dqk01co5o4fcw` | 1 | suite median 69 | 512 | **115.847 median 1-100 after TTFT** | 100.640 median wall full512 | **policy-compliant realistic suite**: same VDR2 selected-down recipe as the prior `115.728` row; fixed `gemma4-26b-a4b-q8-b70-realistic-v1`, each prompt once, `cached_tokens=0` every row, no prompt/KV/context/response reuse, no n-gram/history acceleration, UD-Q8_K_XL target/verifier with Q4_0 MTP draft verified by target; reordered-Q8 VDR2, VDR2 selected-down fused weighted-sum, `LLAMA_SYCL_F16_P021_SMALL_NCOLS=1`, `LLAMA_SPEC_VERIFY_BULK_SAMPLED_IDS=1`, `n_max=3`, `n_min=2`, `p_min=0.0475`, `UBATCH_SIZE=1024`; p10 `102.573`, mean `114.574`, full512 after-TTFT `104.661`, TTFT median `181.167 ms`; BF16-direct lanes in the adjacent retest did not beat controls; supersedes the selected-down `115.728` row |
| `gemma4-26b-a4b-q8-b70-llamacpp-realistic-vdr2-selecteddown-reordervdr2-full512-20260629` | `cmqyo0jyt08ippk01vhiobdnm` | 1 | suite median 69 | 512 | **115.728 median 1-100 after TTFT** | 100.228 median wall full512 | **policy-compliant realistic suite, superseded by same-recipe repeat**: fixed `gemma4-26b-a4b-q8-b70-realistic-v1`, each prompt once, `cached_tokens=0` every row, no prompt/KV/context/response reuse, no n-gram/history acceleration, UD-Q8_K_XL target/verifier with Q4_0 MTP draft verified by target; reordered-Q8 VDR2, VDR2 selected-down fused weighted-sum, `LLAMA_SYCL_F16_P021_SMALL_NCOLS=1`, `LLAMA_SPEC_VERIFY_BULK_SAMPLED_IDS=1`, `n_max=3`, `n_min=2`, `p_min=0.0475`, `UBATCH_SIZE=1024`; p10 `101.449`, mean `113.158`, full512 after-TTFT `104.602`, TTFT median `181.348 ms`; supporting full512 confirmations measured `113.471`, `113.815`, and `114.811`; supersedes the bulk sampled-ID verifier row `98.340` |
| `gemma4-26b-a4b-q8-b70-llamacpp-realistic-vdr2-mtp-n3-nmin2-p00475-ub1024-f16p021-bulksampled-full512-20260628` | `cmqxchyra03xmqr01b963gmi1` | 1 | suite median 69 | 512 | **98.340 median 1-100 after TTFT** | 87.737 median wall full512 | **policy-compliant realistic suite**: fixed `gemma4-26b-a4b-q8-b70-realistic-v1`, each prompt once, `cached_tokens=0` every row, no prompt/KV/context/response reuse, no n-gram/history acceleration, UD-Q8_K_XL target/verifier with Q4_0 MTP draft verified by target; reordered-Q8 VDR2, `LLAMA_SYCL_F16_P021_SMALL_NCOLS=1`, `LLAMA_SPEC_VERIFY_BULK_SAMPLED_IDS=1`, `n_max=3`, `n_min=2`, `p_min=0.0475`, `UBATCH_SIZE=1024`; p10 `85.979`, mean `95.953`, full512 after-TTFT `91.174`, TTFT median `180.211 ms`; supporting full512 confirmations measured `96.015`, `95.903`, and `94.941`; supersedes the F16-p021 `95.825` row |
| `gemma4-26b-a4b-q8-b70-llamacpp-realistic-vdr2-mtp-n3-nmin2-p00475-ub1024-f16p021-smallncols-full512-20260628T010121` | `cmqx3687103v4qr01ace1ft3m` | 1 | suite median 69 | 512 | **95.825 median 1-100 after TTFT** | 88.262 median wall full512 | **policy-compliant realistic suite, superseded**: fixed `gemma4-26b-a4b-q8-b70-realistic-v1`, each prompt once, `cached_tokens=0` every row, no prompt/KV/context/response reuse, no n-gram/history acceleration, UD-Q8_K_XL target/verifier with Q4_0 MTP draft verified by target; reordered-Q8 VDR2, `LLAMA_SYCL_F16_P021_SMALL_NCOLS=1`, `n_max=3`, `n_min=2`, `p_min=0.0475`, `UBATCH_SIZE=1024`; p10 `85.504`, mean `95.605`, full512 after-TTFT `91.142`, TTFT median `179.723 ms`; supporting full512 confirmations measured `95.817`, `93.422`, and `95.566`; superseded by bulk sampled-ID verifier row `98.340` |
| `gemma4-26b-a4b-q8-b70-llamacpp-realistic-vdr2-mtp-n3-nmin2-p00475-ub1024-recordconfirm-20260627T221722` | `cmqwxep4a03qiqr010chjn93s` | 1 | suite median 69 | 512 | **90.983 median 1-100 after TTFT** | 82.897 median wall full512 | **policy-compliant realistic suite**: fixed `gemma4-26b-a4b-q8-b70-realistic-v1`, each prompt once, `cached_tokens=0` every row, no prompt/KV/context/response reuse, no n-gram/history acceleration, UD-Q8_K_XL target/verifier with Q4_0 MTP draft verified by target; reordered-Q8 VDR2, `n_max=3`, `n_min=2`, `p_min=0.0475`, `UBATCH_SIZE=1024`; p10 `80.120`, mean `90.184`, full512 after-TTFT `85.919`, TTFT median `179.287 ms`; supporting strict repeats in the same batch measured `88.571`, `89.873`, and `87.300`, with a prior same-identity high observation at `91.393`; submitted conservatively from the repeated-confirmation batch and supersedes the VDR2 `90.322` row |
| `gemma4-26b-a4b-q8-b70-llamacpp-realistic-vdr2-mtp-n3-nmin2-p00475-ub1024-v21-20260627T201757` | `cmqwt1zk803ozqr01hctqss2z` | 1 | suite median 69 | 512 | **90.322 median 1-100 after TTFT** | 83.212 median wall full512 | **policy-compliant realistic suite**: fixed `gemma4-26b-a4b-q8-b70-realistic-v1`, each prompt once, `cached_tokens=0` every row, no prompt/KV/context/response reuse, no n-gram/history acceleration, UD-Q8_K_XL target/verifier with Q4_0 MTP draft verified by target; reordered-Q8 VDR2, `n_max=3`, `n_min=2`, `p_min=0.0475`, `UBATCH_SIZE=1024`; p10 `86.029`, mean `92.180`, full512 after-TTFT `86.217`, TTFT median `179.681 ms`; supporting strict VDR2 rows `89.455`, `89.437`, `88.063`, and `85.906`; supersedes the VDR2 `89.455` row and VDR4 `87.611` row |
| `gemma4-26b-a4b-q8-b70-llamacpp-realistic-vdr2-mtp-n3-nmin2-p00475-ub1024-v19-20260627T191931` | `cmqwqzayr03o8qr01j6lgx93n` | 1 | suite median 69 | 512 | **89.455 median 1-100 after TTFT** | 80.625 median wall full512 | **policy-compliant realistic suite, superseded**: fixed `gemma4-26b-a4b-q8-b70-realistic-v1`, each prompt once, `cached_tokens=0` every row, no prompt/KV/context/response reuse, no n-gram/history acceleration, UD-Q8_K_XL target/verifier with Q4_0 MTP draft verified by target; reordered-Q8 VDR2, `n_max=3`, `n_min=2`, `p_min=0.0475`, `UBATCH_SIZE=1024`; p10 `77.556`, mean `87.849`, full512 after-TTFT `84.452`; supporting strict VDR2 rows `87.308`, `87.240`, `87.274`, and `88.906`; superseded by the VDR2 `90.322` row |
| `gemma4-26b-a4b-q8-b70-llamacpp-realistic-mtp-n3-nmin2-p005-ub1024-v8-20260627T174753` | `cmqwnl2ag03lgqr01ch5bxknq` | 1 | suite median 69 | 512 | **87.611 median 1-100 after TTFT** | 77.865 median wall full512 | **policy-compliant realistic suite, superseded**: fixed `gemma4-26b-a4b-q8-b70-realistic-v1`, each prompt once, `cached_tokens=0` every row, no prompt/KV/context/response reuse, no n-gram/history acceleration, UD-Q8_K_XL target/verifier with Q4_0 MTP draft verified by target; prior VDR4 high in the confirmed `n3/p0.05/UB1024` family, with prior strict rows `84.825`, `83.836`, and `84.527`; superseded by the VDR2 `90.322` strict row |
| `gemma4-26b-a4b-q8-b70-llamacpp-realistic-mtp-n3-nmin2-p005-ub1024-20260627T171157` | `cmqwn5wq703l3qr01ilxrw6p2` | 1 | suite median 69 | 512 | **84.825 median 1-100 after TTFT** | 78.321 median wall full512 | **policy-compliant realistic suite**: fixed `gemma4-26b-a4b-q8-b70-realistic-v1`, each prompt once, `cached_tokens=0` every row, no prompt/KV/context/response reuse, no n-gram/history acceleration, UD-Q8_K_XL target/verifier with Q4_0 MTP draft verified by target; confirmations `83.836` and `84.527` in same `n3/p0.05/UB1024` family |
| `gemma4-26b-a4b-q8-b70-llamacpp-mtp-n7-q8target-q40draft-q8reorder-vdr2-ub720-nmin3-pmin010-fresh-20260627T155347` | `cmqwkedg303jeqr013z753j62` | 1 | 588 | 512 | 176.216 first / 176.403 mean | 139.317 | 1536 repeats / 6144 canary rows passed; Q8 target/verifier with Q4_0 MTP draft only; same Q8 MoE-ID reorder broad verifier path as the prior UB720 record, with reordered Q8_0 MMVQ compile knob `GGML_SYCL_REORDER_Q8_0_VDR_MMVQ=2`; diagnostic pre-final-gate row0 metric only, all benchmark rows `cached_tokens=0`; not warmed/history/ngram accelerated |
| `gemma4-26b-a4b-q8-b70-llamacpp-mtp-n7-q8target-q40draft-q8reorder-ub720-nmin3-pmin010-fresh-20260627T144855` | `cmqwi45d803gyqr01td3vf9ka` | 1 | 588 | 512 | 171.108 first / 170.129 mean | 135.666 | 1536 repeats / 6144 canary rows passed; Q8 target/verifier with Q4_0 MTP draft only; same Q8 MoE-ID reorder broad verifier path as the superseded UB704 record, with `UBATCH_SIZE=720`; diagnostic pre-final-gate row0 metric only, all benchmark rows `cached_tokens=0`; not warmed/history/ngram accelerated |
| `gemma4-26b-a4b-q8-b70-llamacpp-mtp-n7-q8target-q40draft-q8reorder-ub704-nmin3-pmin010-fresh-20260627T143126` | `cmqwhkbzj03guqr01h00c8n04` | 1 | 588 | 512 | 170.112 first / 169.876 mean | 134.896 | 1536 repeats / 6144 canary rows passed; Q8 target/verifier with Q4_0 MTP draft only; same Q8 MoE-ID reorder broad verifier path as the superseded UB768 record, with `UBATCH_SIZE=704`; diagnostic pre-final-gate row0 metric only, all benchmark rows `cached_tokens=0`; not warmed/history/ngram accelerated |
| `gemma4-26b-a4b-q8-b70-llamacpp-mtp-n7-q8target-q40draft-q8reorder-ub768-nmin3-pmin010-fresh-20260627T142318` | `cmqwh8du403gfqr01d6ut1ddo` | 1 | 588 | 512 | 169.949 first / 169.550 mean | 135.182 | 1536 repeats / 6144 canary rows passed; Q8 target/verifier with Q4_0 MTP draft only; adds `LLAMA_SYCL_MUL_MAT_ID_MULTI_TOKEN_FAST=1` + `LLAMA_SYCL_MUL_MAT_ID_Q8_0_REORDER=1` to the prior route-cache/fused-output/fused-selected-softmax/RMS-reuse stack; diagnostic pre-final-gate row0 metric only, all benchmark rows `cached_tokens=0`; not warmed/history/ngram accelerated |
| `gemma4-26b-a4b-q8-b70-llamacpp-syclopt0-faoff-20260623T0715` | `cmqq8phxt0103qo01afcgyjq8` | 1 | 574 | 156 | 41.806 | n/a | 384/384 chat canary |
| `gemma4-26b-a4b-q8-b70-llamacpp-syclopt0-faoff-parallel1-cache0-20260623T0915` | `cmqq9nqbh010gqo01a9jnzl6r` | 1 | 574 | 146 | 42.154 | n/a | 384/384 chat canary |
| `gemma4-26b-a4b-q8-b70-llamacpp-syclopt0-faoff-parallel1-cache0-long512-20260623T0945` | `cmqqa6zbx010xqo01cdtfn8e0` | 1 | 75 | 512 | 42.716 | 41.351 | 384/384 chat canary |
| `gemma4-26b-a4b-q8-b70-llamacpp-mtp-n3-aot-repeat-long512-20260623T0353` | `cmqqctk4w014kqo011gyyks7r` | 1 | 75 | 512 | 48.347 | 46.602 | 384/384 chat canary |
| `gemma4-26b-a4b-q8-b70-llamacpp-mtp-n3-aot-filledlong512-20260623T0853` | `cmqqexo5x0151qo0154xsie7s` | 1 | 588 | 512 | 68.192 | 63.428 | 384/384 chat canary |
| `gemma4-26b-a4b-q8-b70-llamacpp-mtp-n3-aot-psplit020-filledlong512-20260623T0858` | `cmqqf759s0154qo01gwqa14uc` | 1 | 588 | 512 | 68.515 | 63.666 | 384/384 chat canary |
| `gemma4-26b-a4b-q8-b70-llamacpp-mtp-n4-aot-filledlong512-20260623T0858` | `cmqqf75p70157qo018fsavf0g` | 1 | 588 | 512 | 74.395 | 68.797 | 384/384 chat canary |
| `gemma4-26b-a4b-q8-b70-llamacpp-mtp-n4-aot-psplit020-filledlong512-20260623T0907` | `cmqqfe75s015aqo01xr94yxh0` | 1 | 588 | 512 | 74.498 | 68.900 | 384/384 chat canary |
| `gemma4-26b-a4b-q8-b70-llamacpp-mtp-n6-aot-nmin2-pmin015-filledlong512-20260623T0912` | `cmqqfnilo015lqo011nm0q2tn` | 1 | 588 | 512 | 83.520 | 76.569 | 384/384 chat canary |
| `gemma4-26b-a4b-q8-b70-llamacpp-mtp-n7-aot-nmin2-pmin015-filledlong512-20260623T0919` | `cmqqfv296015sqo0126mym3ko` | 1 | 588 | 512 | 87.878 | 80.252 | 384/384 chat canary |
| `gemma4-26b-a4b-q8-b70-llamacpp-mtp-n7-aot-nmin2-pmin010-filledlong512-20260623T0925` | `cmqqg1r0l015xqo01e6d696mx` | 1 | 588 | 512 | 88.345 | 80.553 | 384/384 chat canary |
| `gemma4-26b-a4b-q8-b70-llamacpp-mtp-n7-aot-nmin2-pmin010-nobs-filledlong512-20260623T0936` | `cmqqgftv50160qo01km3s7lkt` | 1 | 588 | 512 | 90.243 | 82.243 | 384/384 chat canary |
| `gemma4-26b-a4b-q8-b70-llamacpp-mtp-n7-aot-nmin2-pmin010-nobs-dthreads32-filledlong512-20260623T0941` | `cmqqgn3cm0163qo010optg91u` | 1 | 588 | 512 | 90.419 | 82.342 | 384/384 chat canary |
| `gemma4-26b-a4b-q8-b70-llamacpp-mtp-n7-aot-nmin2-pmin012-nobs-dthreads32-dtb32-filledlong512-20260623T1018` | `cmqqi1p2c016jqo01vndau1y9` | 1 | 588 | 512 | 91.050 | 82.970 | 384/384 chat canary |
| `gemma4-26b-a4b-q8-b70-llamacpp-mtp-n7-c926ad098-ctxcp0-nmin2-pmin012-nobs-dthreads32-dtb32-filledlong512-20260623` | `cmqqkmbhr017oqo017rdfxqh2` | 1 | 588 | 512 | 91.157 | 71.057 | 384/384 chat canary |
| `gemma4-26b-a4b-q8-b70-llamacpp-mtp-n7-c926ad098-fasttopk10-filledlong512-20260623T1508` | `cmqqsecuk01azqo018ahv0i1s` | 1 | 588 | 512 | 91.619 | 71.287 | 384/384 chat canary |
| `gemma4-26b-a4b-q8-b70-llamacpp-mtp-n7-c926ad098-fasttopk10-cpucleanup-filledlong512-20260623T2217` | `cmqr7ni7u01gxqo01wtqsrn3u` | 1 | 588 | 512 | 91.877 first / 91.899 mean | 71.485 | 384/384 chat canary |
| `gemma4-26b-a4b-q8-b70-llamacpp-mtp-n7-c926ad098-fastargmax-cpucleanup-vmm0-ub512-poll100-filledlong512-20260623T2228` | `cmqr82niq01hgqo01v42y7ue8` | 1 | 588 | 512 | 92.397 first / 92.767 mean | 83.289 | 384/384 chat canary; conservative diagnostic pre-final-gate first-request metric only |
| `gemma4-26b-a4b-q8-b70-llamacpp-mtp-n7-q8target-q40draft-fresh-20260624T0812` | `cmqrsupdk000jqr01af3eu6vu` | 1 | 588 | 512 | 95.264 first / 95.386 mean | 81.285 | 384/384 chat canary; Q8 target/verifier with Q4_0 MTP draft only; diagnostic pre-final-gate first-request metric only |
| `gemma4-26b-a4b-q8-b70-llamacpp-mtp-n7-q8target-q40draft-directunroll7-qonly-fresh-20260624T1432` | `cmqs4jnx100k6qr01d1iy78kl` | 1 | 588 | 512 | 96.822 first / 97.226 mean | 82.462 | 384/384 chat canary; Q8 target/verifier with Q4_0 MTP draft only; direct argmax-ID unroll + q-only assistant inputs; diagnostic pre-final-gate first-request metric only |
| `gemma4-26b-a4b-q8-b70-llamacpp-mtp-n7-q8target-q40draft-directunroll7-qonly-b1024u1024-th8-fresh-20260624T1357` | `cmqs56wv100kjqr01de3fdspd` | 1 | 588 | 512 | 98.491 first / 97.886 mean | 86.194 | 384/384 chat canary; Q8 target/verifier with Q4_0 MTP draft only; direct argmax-ID unroll + q-only assistant inputs; `BATCH_SIZE=1024`, `UBATCH_SIZE=1024`, `THREADS=8`; diagnostic pre-final-gate row0 metric only |
| `gemma4-26b-a4b-q8-b70-llamacpp-mtp-n7-q8target-q40draft-directunroll7-qonly-b1024u1024-th8-syclgraph0-fresh-20260624T1447` | `cmqs7uyqb00lnqr01u9dtv63r` | 1 | 588 | 512 | 98.617 first / 97.956 mean | 86.262 | 384/384 chat canary; Q8 target/verifier with Q4_0 MTP draft only; direct argmax-ID unroll + q-only assistant inputs; `BATCH_SIZE=1024`, `UBATCH_SIZE=1024`, `THREADS=8`, `GGML_SYCL_DISABLE_GRAPH=0`; diagnostic pre-final-gate row0 metric only |
| `gemma4-26b-a4b-q8-b70-llamacpp-mtp-n7-q8target-q40draft-rowargmax-deferh-pmin014-fresh-20260624T1735` | `cmqsd2jpn00pwqr017fq21akz` | 1 | 588 | 512 | 101.428 first / 100.769 mean | 88.374 | 384/384 chat canary; Q8 target/verifier with Q4_0 MTP draft only; verifier row-argmax IDs + deferred target `h_nextn` + `MTP_P_MIN=0.14`; superseded by safer verifier row-argmax result; diagnostic pre-final-gate row0 metric only |
| `gemma4-26b-a4b-q8-b70-llamacpp-mtp-n7-q8target-q40draft-rowargmax-safer-deferh-pmin014-fresh-20260624T1830` | `cmqsf630x00r1qr01d1usfo2d` | 1 | 588 | 512 | 101.482 first / 101.249 mean | 88.582 | 1536/1536 chat canary; Q8 target/verifier with Q4_0 MTP draft only; stricter verifier row-argmax shape guard + deferred target `h_nextn` + `MTP_P_MIN=0.14`; superseded by immediate-command-list result; diagnostic pre-final-gate row0 metric only, all benchmark rows `cached_tokens=0` |
| `gemma4-26b-a4b-q8-b70-llamacpp-mtp-n7-q8target-q40draft-rowargmax-safer-deferh-pmin014-immediatecl1-fresh-20260624T1932` | `cmqshlz8j00s0qr01f7lr24oh` | 1 | 588 | 512 | 101.602 first / 100.835 mean | 88.508 | 1536/1536 chat canary; Q8 target/verifier with Q4_0 MTP draft only; safer verifier row-argmax + deferred target `h_nextn` + `MTP_P_MIN=0.14` plus `UR_L0_USE_IMMEDIATE_COMMANDLISTS=1`; superseded by selected-softmax/weighted-sum result; diagnostic pre-final-gate row0 metric only, all benchmark rows `cached_tokens=0` |
| `gemma4-26b-a4b-q8-b70-llamacpp-mtp-n7-q8target-q40draft-selectedsoftmax-weightedsum-pmin0136-fresh-20260625T0315` | `cmqsylo2l011nqr011yydjvne` | 1 | 588 | 512 | 103.299 first / 102.193 mean | 89.849 | 1536/1536 chat canary; Q8 target/verifier with Q4_0 MTP draft only; selected-softmax + weighted-sum MoE source guards, safer verifier row-argmax, deferred target `h_nextn`, `MTP_P_MIN=0.136`, and `UR_L0_USE_IMMEDIATE_COMMANDLISTS=1`; superseded by route-cache micro-record; diagnostic pre-final-gate row0 metric only, all benchmark rows `cached_tokens=0` |
| `gemma4-26b-a4b-q8-b70-llamacpp-mtp-n7-q8target-q40draft-routecache-mtpfusedoutargmax-selfusedweights-rmsreuse-ub768-nmin3-pmin010-fresh-20260627T070421` | `cmqw1tgzx0366qr01g4lkv7f1` | 1 | 588 | 512 | 104.309 first / 103.934 mean | 90.851 | 1536 repeats / 6144 canary rows passed; Q8 target/verifier with Q4_0 MTP draft only; same route-cache/fused-output/fused-selected-softmax recipe with `UBATCH_SIZE=768`, `MTP_N_MIN=3`, `MTP_P_MIN=0.10` on GPU0 plus `LLAMA_GEMMA4_MOE_REUSE_ATTN_RMS=1`; superseded within the diagnostic/pre-final-gate lane by later Q8 MoE-ID reorder rows; all benchmark rows `cached_tokens=0` |
| `gemma4-26b-a4b-q8-b70-llamacpp-mtp-n7-q8target-q40draft-routecache-mtpfusedoutargmax-selfusedweights-ub768-nmin3-pmin010-fresh-20260627T035307` | `cmqvv3kop0309qr013ekr8apu` | 1 | 588 | 512 | 104.226 first / 104.174 mean | 90.741 | 1536 repeats / 6144 canary rows passed; Q8 target/verifier with Q4_0 MTP draft only; same route-cache/fused-output/fused-selected-softmax recipe with `UBATCH_SIZE=768`, `MTP_N_MIN=3`, `MTP_P_MIN=0.10` on GPU0; diagnostic pre-final-gate row0 metric only, all benchmark rows `cached_tokens=0`; support mean also improves over the previous `104.071` record, but this remains a small variance-class row, not material progress toward `>150` |
| `gemma4-26b-a4b-q8-b70-llamacpp-mtp-n7-q8target-q40draft-routecache-mtpfusedoutargmax-selfusedweights-ub768-fresh-20260627T002926` | `cmqvmjvzx02qvqr01qh9jikow` | 1 | 588 | 512 | 104.071 first / 103.589 mean | 90.487 | 1536 repeats / 6144 canary rows passed; Q8 target/verifier with Q4_0 MTP draft only; same route-cache/fused-output/fused-selected-softmax recipe with `UBATCH_SIZE=768` on GPU3; superseded by `cmqvv3kop0309qr013ekr8apu`; diagnostic pre-final-gate row0 metric only, all benchmark rows `cached_tokens=0`; support mean is lower than prior record, so this was a row0 variance-class micro-record over `103.983`, not material progress toward `>150` |
| `gemma4-26b-a4b-q8-b70-llamacpp-mtp-n7-q8target-q40draft-routecache-mtpfusedoutargmax-selfusedweights-repeat-fresh-20260626T230510` | `cmqvjupek02pgqr01d46algvg` | 1 | 588 | 512 | 103.983 first / 104.096 mean | 90.479 | 1536/1536 chat canary; Q8 target/verifier with Q4_0 MTP draft only; exact same route-cache/fused-output recipe as prior row, repeated on GPU0; superseded by the `104.226` `UBATCH_SIZE=768`, `n_min=3`, `p_min=0.10` micro-record; diagnostic pre-final-gate row0 metric only, all benchmark rows `cached_tokens=0`; variance-class micro-record over `103.954` |
| `gemma4-26b-a4b-q8-b70-llamacpp-mtp-n7-q8target-q40draft-routecache-mtpfusedoutargmax-selfusedweights-fresh-20260626T222525` | `cmqviful602p0qr01vp27jw5i` | 1 | 588 | 512 | 103.954 first / 104.135 mean | 90.686 | 1536/1536 chat canary; Q8 target/verifier with Q4_0 MTP draft only; route-cache recipe plus `LLAMA_GEMMA4_MTP_FUSED_OUTPUT_ARGMAX=1` and `LLAMA_GEMMA4_MOE_SELECTED_SOFTMAX_FUSED=1`; superseded same-stack diagnostic pre-final-gate row0 metric only, all benchmark rows `cached_tokens=0`; small validated micro-record over `103.515` |
| `gemma4-26b-a4b-q8-b70-llamacpp-mtp-n7-q8target-q40draft-routecache-ctx8192-gpu2-pmin0136-fresh-20260626T191746` | `cmqvbq8tf02m1qr010dom0vu1` | 1 | 588 | 512 | 103.515 first / 103.193 mean | 90.220 | 1536/1536 chat canary; Q8 target/verifier with Q4_0 MTP draft only; same route-cache recipe, validated after a four-GPU CTX screen on GPU2/ctx8192; superseded by fused-output-argmax/fused-selected-softmax record; diagnostic pre-final-gate row0 metric only, all benchmark rows `cached_tokens=0`; small validated micro-record over `103.301` |
| `gemma4-26b-a4b-q8-b70-llamacpp-mtp-n7-q8target-q40draft-routecache-pmin0136-fresh-20260626T184617` | `cmqvalync02lhqr01h76rnti3` | 1 | 588 | 512 | 103.301 first / 103.063 mean | 89.977 | 1536/1536 chat canary; Q8 target/verifier with Q4_0 MTP draft only; same selected-softmax + weighted-sum recipe plus default-off `LLAMA_SYCL_MUL_MAT_ID_ROUTE_CACHE=1`; superseded by GPU2/ctx8192 route-cache validation; diagnostic pre-final-gate row0 metric only, all benchmark rows `cached_tokens=0`; micro-record only (`+0.001884 tok/s`) |

## Warmed/History Artifacts, Not Headline Records

These four rows were submitted before the fresh/warmed policy was clarified.
They are valid Q8 verification of a repeated continuation, but not valid
realistic cold-suite speed claims because the draftless n-gram source had already
seen the benchmark output. Local queue artifacts were corrected on 2026-06-26
so top-level `tokSOut` records the cold row0 rate and warmed means live under
diagnostic `engineFlags`.

| Label | LocalMaxxing ID | GPUs | Input | Output | row0 fresh tok/s | warmed tok/s | Validation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `gemma4-26b-a4b-q8-b70-llamacpp-ngrammod-24-48-64-filledlong512-20260623T1745` | `cmqqxbkzx01cxqo01j8p97627` | 1 | 588 | 512 | 41.138 | 245.980 | 384/384 chat canary; warmed/history artifact, retraction-needed |
| `gemma4-26b-a4b-q8-b70-llamacpp-ngrammod-20-32-64-filledlong512-20260623T1750` | `cmqqxjnif01d0qo01ix4oeixo` | 1 | 588 | 512 | 41.097 | 255.041 | 384/384 chat canary; warmed/history artifact, retraction-needed |
| `gemma4-26b-a4b-q8-b70-llamacpp-ngrammod-20-32-64-filledlong512-20260623T1815` | `cmqqxx7bp01dbqo012d2qiiw6` | 1 | 588 | 512 | 41.364 | 280.040 | 384/384 chat canary; warmed/history artifact, retraction-needed |
| `gemma4-26b-a4b-q8-b70-llamacpp-ngrammod-20-32-64-filledlong512-20260623T1855` | `cmqqyby6801dvqo01as3wenz2` | 1 | 588 | 512 | 41.308 | 280.642 | 384/384 chat canary; warmed/history artifact, retraction-needed |

Required packet: see
[`results/gemma4-26b-a4b-q8-b70/localmaxxing-and-targets.md`](gemma4-26b-a4b-q8-b70/localmaxxing-and-targets.md).

Submit artifacts:

- queue: `data/localmaxxing-gemma4-26b-a4b-q8-b70-syclopt0-faoff-20260623.queue.json`
- rejected first attempt: `data/localmaxxing-responses/gemma4-26b-a4b-q8-b70-syclopt0-faoff-20260623.submit.log`
- approved retry: `data/localmaxxing-responses/gemma4-26b-a4b-q8-b70-syclopt0-faoff-20260623.submit2.log`
- second approved update:
  `data/localmaxxing-responses/gemma4-26b-a4b-q8-b70-syclopt0-faoff-parallel1-cache0-20260623.submit.log`
- sustained-decode queue:
  `data/localmaxxing-gemma4-26b-a4b-q8-b70-long512-20260623.queue.json`
- sustained-decode approved response:
  `data/localmaxxing-responses/gemma4-26b-a4b-q8-b70-long512-20260623.submit.log`
- draft-MTP short-prompt approved response:
  `data/localmaxxing-responses/gemma4-26b-a4b-q8-b70-mtp-n3-aot-repeat-long512-20260623.submit.log`
- draft-MTP filled-long approved responses:
  `data/localmaxxing-responses/gemma4-26b-a4b-q8-b70-mtp-n3-aot-filledlong512-20260623.submit.log`,
  `data/localmaxxing-responses/gemma4-26b-a4b-q8-b70-mtp-n3-aot-psplit020-filledlong512-20260623.submit.log`,
  `data/localmaxxing-responses/gemma4-26b-a4b-q8-b70-mtp-n4-aot-filledlong512-20260623.submit.log`,
  `data/localmaxxing-responses/gemma4-26b-a4b-q8-b70-mtp-n4-aot-psplit020-filledlong512-20260623.submit.log`,
  `data/localmaxxing-responses/gemma4-26b-a4b-q8-b70-mtp-n6-aot-nmin2-pmin015-filledlong512-20260623.submit.log`,
  `data/localmaxxing-responses/gemma4-26b-a4b-q8-b70-mtp-n7-aot-nmin2-pmin015-filledlong512-20260623.submit.log`,
  `data/localmaxxing-responses/gemma4-26b-a4b-q8-b70-mtp-n7-aot-nmin2-pmin010-filledlong512-20260623.submit.log`,
  `data/localmaxxing-responses/gemma4-26b-a4b-q8-b70-mtp-n7-aot-nmin2-pmin010-nobs-filledlong512-20260623.submit.log`,
  `data/localmaxxing-responses/gemma4-26b-a4b-q8-b70-mtp-n7-aot-nmin2-pmin010-nobs-dthreads32-filledlong512-20260623.submit.log`,
  `data/localmaxxing-responses/gemma4-26b-a4b-q8-b70-mtp-n7-aot-nmin2-pmin012-nobs-dthreads32-dtb32-filledlong512-20260623.submit.log`,
  `data/localmaxxing-responses/gemma4-26b-a4b-q8-b70-mtp-n7-c926ad098-ctxcp0-nmin2-pmin012-nobs-dthreads32-dtb32-filledlong512-20260623.submit.log`,
  `data/localmaxxing-responses/gemma4-26b-a4b-q8-b70-mtp-n7-c926ad098-fasttopk10-filledlong512-20260623.submit.log`,
  `data/localmaxxing-responses/gemma4-26b-a4b-q8-b70-mtp-n7-c926ad098-fasttopk10-cpucleanup-filledlong512-20260623.submit.log`,
  `data/localmaxxing-responses/gemma4-26b-a4b-q8-b70-mtp-n7-c926ad098-fastargmax-cpucleanup-vmm0-ub512-poll100-filledlong512-20260623.submit.log`
- Q8-target/Q4_0-draft historical pre-final-gate approved response:
  `data/localmaxxing-responses/gemma4-26b-a4b-q8-b70-llamacpp-mtp-n7-q8target-q40draft-fresh-20260624.submit.log`
- historical Q8-target/Q4_0-draft pre-final-gate approved response:
  `data/localmaxxing-responses/gemma4-26b-a4b-q8-b70-llamacpp-mtp-n7-q8target-q40draft-directunroll7-qonly-b1024u1024-th8-syclgraph0-fresh-20260624.submit.log`
- historical row-argmax/defer-h Q8-target/Q4_0-draft pre-final-gate approved response:
  `data/localmaxxing-responses/gemma4-26b-a4b-q8-b70-llamacpp-mtp-n7-q8target-q40draft-rowargmax-deferh-pmin014-fresh-20260624.submit.log`
- historical selected-softmax/weighted-sum Q8-target/Q4_0-draft pre-final-gate
  approved response:
  `data/localmaxxing-responses/gemma4-26b-a4b-q8-b70-llamacpp-mtp-n7-q8target-q40draft-selectedsoftmax-weightedsum-pmin0136-fresh-20260625.submit.log`
- historical route-cache + fused assistant output argmax + fused selected-softmax
  weights + RMS reuse + `UBATCH_SIZE=768`, `MTP_N_MIN=3`, `MTP_P_MIN=0.10`
  Q8-target/Q4_0-draft pre-final-gate approved response:
  `data/localmaxxing-responses/gemma4-26b-a4b-q8-b70-llamacpp-mtp-n7-q8target-q40draft-routecache-mtpfusedoutargmax-selfusedweights-rmsreuse-ub768-nmin3-pmin010-fresh-20260627.submit.log`
- prior route-cache + fused assistant output argmax + fused selected-softmax
  weights + `UBATCH_SIZE=768`, `MTP_N_MIN=3`, `MTP_P_MIN=0.10`
  Q8-target/Q4_0-draft pre-final-gate approved response:
  `data/localmaxxing-responses/gemma4-26b-a4b-q8-b70-llamacpp-mtp-n7-q8target-q40draft-routecache-mtpfusedoutargmax-selfusedweights-ub768-nmin3-pmin010-fresh-20260627.submit.log`
- prior route-cache + fused assistant output argmax + fused selected-softmax
  weights Q8-target/Q4_0-draft pre-final-gate approved response:
  `data/localmaxxing-responses/gemma4-26b-a4b-q8-b70-llamacpp-mtp-n7-q8target-q40draft-routecache-mtpfusedoutargmax-selfusedweights-fresh-20260626.submit.log`
- draftless ngram-mod filled-long approved responses:
  `data/localmaxxing-responses/gemma4-26b-a4b-q8-b70-ngrammod-24-48-64-filledlong512-20260623.submit.log`,
  `data/localmaxxing-responses/gemma4-26b-a4b-q8-b70-ngrammod-20-32-64-filledlong512-20260623.submit.log`,
  `data/localmaxxing-responses/gemma4-26b-a4b-q8-b70-ngrammod-20-32-64-ctx4096ub512-filledlong512-20260623.submit2.log`,
  `data/localmaxxing-responses/gemma4-26b-a4b-q8-b70-ngrammod-20-32-64-poll100-filledlong512-20260623.submit.log`
- draftless ngram-mod filtered no-op submit artifact:
  `data/localmaxxing-responses/gemma4-26b-a4b-q8-b70-ngrammod-20-32-64-ctx4096ub512-filledlong512-20260623.submit.log`
  (empty because the first command filtered on a non-matching label)

Correction on 2026-06-23: the four draftless ngram-mod submissions above are
not valid fresh-response headline throughput because the speedup depends on
repeated-output continuation history. They remain useful warmed/history
artifacts, but should be retracted from any public headline leaderboard view.
Their first synthetic measured rows were only about `41 tok/s` after TTFT:
`41.138` (`cmqqxbkzx01cxqo01j8p97627`), `41.097`
(`cmqqxjnif01d0qo01ix4oeixo`), `41.364`
(`cmqqxx7bp01dbqo012d2qiiw6`), and `41.308`
(`cmqqyby6801dvqo01as3wenz2`). Do not average warmed repeated rows into a
fresh-response claim.
API deletion was attempted for all four IDs and returned 404 because
LocalMaxxing currently exposes only `GET/POST /api/benchmarks` and
`POST /api/benchmarks/dry-run`; see
`data/localmaxxing-responses/gemma4-ngram-history-accelerated-delete-attempts-20260623.json`
and the OpenAPI method snapshot at
`data/localmaxxing-responses/localmaxxing-openapi-benchmark-methods-20260623.json`.

The first attempt failed only because the payload used `backend="SYCL/Level Zero"`.
The accepted payload uses LocalMaxxing's enum `backend="xpu"` and stores
`SYCL/Level Zero` as `engineFlags.backendDetail`.

Date: 2026-06-23

Model: `nameistoken/Qwen3.6-35B-A3B-Quark-W8A8-INT8`, Quark W8A8 INT8,
vLLM/XPU on Intel Arc Pro B70.

| Label | LocalMaxxing ID | GPUs | Input | Output | tok/s out | tok/s total |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `qwen36-35b-quark-int8-b70-tp4-strict-deep-gate-20260615a13deep2` | `cmqq4mw4c00yfqo01gb2ucgxj` | 4 | 512 | 512 | 93.551 | 178.773 |
| `qwen36-35b-quark-int8-b70-tp2-safe-smoke-20260615tp2safe1` | `cmqq4mwgm00yiqo0133bj962q` | 2 | 512 | 512 | 85.869 | 162.283 |

Note: the TP4 submission is the current strict-valid deep gate: JSON `128/128`,
color `256/256`, and quality suite pass. The TP2 submission is the best safer
reference smoke with JSON `16/16` and color `16/16`; quality suite was skipped,
so it is labeled as a TP2 reference rather than a stronger deep-gate result.
Payload queue and response log:
`data/localmaxxing-qwen36-35b-quark-int8-b70-valid-2x4x-20260623.queue.json`
and
`data/localmaxxing-responses/qwen36-35b-quark-int8-b70-valid-2x4x-20260623.submit.log`.

Date: 2026-05-15

Model: `Lasimeri/MiniMax-M2.7-int4-AutoRound`, AutoRound W4A16 safetensors,
vLLM/XPU TP4.

| Label | LocalMaxxing ID | GPUs | Input | Output | tok/s out | tok/s total |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `vllm-minimax-m27-clean-weight-piecewise-aot-p512-n1536` | `cmp6a5c1o00mpo3011hg8ncyp` | 4 | 512 | 1536 | 65.752 | 87.670 |

Note: repaired piecewise/AOT compiled path with the default-off MiniMax Q/K
RMSNorm clean-weight guard enabled. Three p512/n1536 repeats were `64.622`,
`66.659`, and `65.976` output tok/s. Raw-prompt quality canaries at 64 and
256 generated tokens both passed with `0` NUL tokens, `0` non-space control
chars, and nontrivial token diversity. This supersedes the earlier quality-
corrected `~61` tok/s TP4 baseline, but the older `~73` tok/s AOT diagnostic
remains invalid because it failed the raw corruption gate.

Date: 2026-05-09

Model: `Lasimeri/MiniMax-M2.7-int4-AutoRound`, AutoRound W4A16 safetensors, vLLM/XPU TP4.

| Label | LocalMaxxing ID | GPUs | Input | Output | tok/s out | tok/s total |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `vllm-minimax-m27-autoround-u4-decode-p512-n128` | `cmoxptkfd00hsml01hf2ajhhp` | 4 | 512 | 128 | 29.748 | 148.742 |
| `vllm-minimax-m27-autoround-u4-decode-p512-n256` | `cmoxq7cww00i8ml019ihbeqc9` | 4 | 512 | 256 | 33.034 | 99.101 |
| `vllm-minimax-m27-autoround-u4-fp32-route-p512-n256` | `cmoy8hs3n002smk01ksgcpavr` | 4 | 512 | 256 | 34.158 | 102.474 |
| `vllm-minimax-m27-autoround-u4-pp2tp2-negative-p512-n256` | `cmoy9exmf003lmk01d3it9cz2` | 4 | 512 | 256 | 17.550 | 52.651 |
| `vllm-minimax-m27-autoround-u4-default-ipc-p512-n256` | `cmoy9qat60040mk01l5y8n3al` | 4 | 512 | 256 | 34.578 | 103.734 |
| `vllm-minimax-m27-autoround-u4-default-ipc-p512-n512` | `cmoyagit0004dmk014gk25e2k` | 4 | 512 | 512 | 37.136 | 74.272 |
| `vllm-minimax-m27-autoround-xpu-graph-fixedkv-p512-n256` | `cmoyfl7cm0057mk01suxo0glp` | 4 | 512 | 256 | 32.723 | 98.169 |

Note: unsigned llm-scaler u4 decode-only MoE path, no speculative decode, no expert dropping, no sampling changes, and no power-limit changes. The XPU graph fixed-KV result is a negative/diagnostic run: PIECEWISE graph capture succeeded with local vLLM patches, but it was slower than the non-graph default-IPC path.

Date: 2026-05-03

Model: `Lorbus/Qwen3.6-27B-int4-AutoRound`

All submitted results returned `APPROVED`.

| Label | LocalMaxxing ID | GPUs | Input | Output | tok/s out | tok/s total |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `vllm-int4-single-b70-mtp-500-256` | `cmoq41b9d001alg043wsnthz2` | 1 | 500 | 256 | 45.2 | 133.44 |
| `vllm-int4-single-b70-mtp-500-512` | `cmoq47sll0005l104v3i0f9l3` | 1 | 500 | 512 | 41.3 | 81.60 |
| `vllm-int4-tp2-b70-nonmtp-500-256` | `cmoq4e9dw0002js04ledqyycn` | 2 | 500 | 256 | 49.1 | 144.88 |
| `vllm-int4-tp2-b70-nonmtp-500-512` | `cmoq4krfb000cl40456wobg7e` | 2 | 500 | 512 | 48.3 | 95.56 |
| `vllm-int4-single-b70-nonmtp-500-256` | `cmoq4r8rc0001l804tocgibus` | 1 | 500 | 256 | 31.8 | 93.80 |
| `vllm-int4-tp2-b70-mtp-500-256` | `cmoq4xppt0003ky04xidngli9` | 2 | 500 | 256 | 35.6 | 105.03 |
Date: 2026-07-11

Model: `webhie/Qwen3.6-27B-int4-AutoRound`, AutoRound INT4 W4A16 target,
runtime INT8 target LM-head, runtime INT4 intrinsic-MTP draft LM-head,
vLLM/XPU TP2 on two Intel Arc Pro B70 GPUs.

| Label | LocalMaxxing ID | GPUs | Output | tok/s out | tok/s wall |
| --- | --- | ---: | ---: | ---: | ---: |
| `qwen36-27b-webhie-int4-autoround-b70-vllm-tp2-fp16-fullgraph-transaction-95tok-20260711` | `cmrh35ct50092mj01h7jgydqj` | 2 | 512 | 95.385 | 80.405 |
| `qwen36-27b-webhie-int4-autoround-b70-vllm-tp2-fp16-graphsafe-fa-fullgraph-93tok-20260711` | `cmrgue7kl007pmj01yrkcyqmv` | 2 | 512 | 93.036 | 79.837 |
| `qwen36-27b-webhie-int4-autoround-b70-vllm-tp2-fp16-capturegdn-91tok-20260711` | `cmrgojixq005rmj0141e9fjj2` | 2 | 512 | 91.714 | 76.670 |
| `qwen36-27b-webhie-int4-autoround-b70-vllm-tp2-capturegdn-87tok-20260711` | `cmrgn3szj005dmj01u8tel6yd` | 2 | 512 | 87.029 | 75.780 |

Strict fresh-response record: 12 unique realistic prompts once, every request
`cached_tokens=0`, no cache/history/response reuse, target-verified MTP3,
exact cases + repeat128 + baseline parity + 1K needle passed. Graph-safe
FlashAttention reduces target graph calls from 33 PIECEWISE segments to one
full graph; exact ReplaySSM pending/direct-output transaction fusions raise the
current record to 95.385 tok/s. The route is short-context-only pending
graph-safe paged decode.
Current packet:
`results/qwen36-27b-autoround-int4-b70/tp2-fp16-fullgraph-transaction-20260711.json`.

## Laguna S 2.1 INT4 (4x B70)
- 2026-07-22: `cmrw7cn1k006jnz01gq2z981v` APPROVED — DFlash batched-exact, **33.086 tok/s** (median_tok_s_1_100_after_ttft, full-512 contract), 13/13 exact vs deterministic q=1 teacher on 2 fresh starts, cached_tokens=0, TP4+EP4 INT4 W4A16, one active generation. Payload: data/localmaxxing-laguna-s-2.1-int4-b70-dflash-bulletproof-33.086tok-20260722.queue.json

- 2026-07-22: `cmrwlyxez00f4nz01zefturuv` APPROVED — Laguna S 2.1 INT4 (4x B70), **33.268 tok/s** (fused W1+SiLU + route-parallel W2), lower of 2 fresh starts (33.303/33.268, spread 0.108%), +0.55% over prior record cmrw7cn1k. 13/13 exact vs q1 teacher x2 starts, cross-req+rollover exact, cached_tokens=0. Payload: data/localmaxxing-laguna-s-2.1-int4-b70-dflash-fused-w1-route-w2-33.268tok-20260722.queue.json

- 2026-07-22: `cmrwot89400gqnz014oodtlbp` APPROVED — Laguna S 2.1 INT4 (4x B70), **33.439 tok/s** (M8 route-interleave expert GEMM occupancy: W1 EU 43.8->47.7%, W2 46.5->49.1%), lower of 2 starts (33.439/33.546), +0.51% over cmrwlyxez. 13/13 exact x2, rollover exact, cached_tokens=0. Superseded by `cmrx6p5dv001bo4017hb7sixz`.

- 2026-07-23: `cmrx6p5dv001bo4017hb7sixz` APPROVED — Laguna S 2.1 INT4 (4x B70), **33.895 tok/s** (exact shared-elementwise + QKNorm/RoPE launch-reduction stack on the route-interleaved MoE record base), conservative lower candidate of a preregistered A-B-B-A endpoint (34.551/33.895 candidate versus 32.827/33.273 adjacent controls), +1.364% over `cmrwot894`. Both candidate/control pairs passed; candidate won 12/13 and 13/13 prompt rows and saved 3.490/4.015 ms per target cycle. All 52 requests were exact vs canonical q1 and `cached_tokens=0`; long-next 8/8 and rollover 4/4 passed. Queue: `data/localmaxxing-laguna-s-2.1-int4-b70-dflash-shared-elementwise-qknorm-33.895tok-20260723.queue.json`; response: `data/localmaxxing-responses/laguna-s-2.1-int4-b70-dflash-shared-elementwise-qknorm-33.895tok-20260723.response.json`.

- 2026-07-24: `cmrzjb7i906x4o401egrnm05m` APPROVED — Laguna S 2.1 INT4 (4x B70), **92.164 tok/s** (validated exact Breakable M8 PIECEWISE graph on the DFlash7 route-interleaved/shared-elementwise/QKNorm-RoPE stack), conservative lower graph start of a preregistered fresh A1-B1-B2-A2 campaign (92.761/92.164 graph versus 34.491/34.591 eager). Graph won 13/13 and 12/13 rows and saved 55.049/54.220 ms per target cycle with acceptance drift below 0.000308. All 52 requests were bitwise exact vs canonical q1 and `cached_tokens=0`; long-next 8/8 and rollover 4/4 passed. Each graph start captured/replayed exactly once on all four ranks with audited 146/145 topology. Queue: `data/localmaxxing-laguna-s-2.1-int4-b70-dflash-breakable-graph-92.164tok-20260724.queue.json`; response: `data/localmaxxing-responses/laguna-s-2.1-int4-b70-dflash-breakable-graph-92.164tok-20260724.response.json`.

- 2026-07-25: `cmrzrd4tf001ipa013xpx4kid` APPROVED — Laguna S 2.1 INT4 (4x B70), **94.920 tok/s** (persistent exact-attention metadata on the validated Breakable M8 PIECEWISE graph stack), conservative lower candidate of a preregistered graph-vs-graph A1-B1-B2-A2 campaign (94.920/95.067 metadata-on versus 92.550/92.878 metadata-off). Candidate won 13/13 rows in both adjacent pairs, improved headline throughput by 2.561%/2.356%, and saved 0.911/1.648 ms per aggregate target cycle with acceptance drift below 0.000308. All 52 requests were bitwise exact vs canonical q1 and `cached_tokens=0`; cross-leg exactness was 39/39, long-next 8/8, and rollover 4/4. All four starts captured/replayed the audited 146/145 topology on all ranks. Queue: `data/localmaxxing-laguna-s-2.1-int4-b70-dflash-persistent-metadata-94.920tok-20260725.queue.json`; response: `data/localmaxxing-responses/laguna-s-2.1-int4-b70-dflash-persistent-metadata-94.920tok-20260725.response.json`.

- 2026-07-26: `cms2ccv2d00lps201rej94pjy` APPROVED — Laguna S 2.1 INT4 (4x B70), **102.971435596 tok/s** under the submitted legacy `100 events / 99-interval span` convention; a later reproduction audit recomputed **101.941721240 tok/s** under conventional interval accounting. Width 12 / DFlash depth 11 ran on the audited 146/145 Breakable PIECEWISE graph with 31 runtime E4M3FN W8A16 draft-projection conversions per rank. This was the first valid score from one preregistered cold service: every fixed prompt once, no warmup generation or retry, 13/13 token IDs and output-text hashes exact vs canonical q1, all `cached_tokens=0`, 512-output-then-next 2/2, rollover 1/1, clean teardown, and 73-second pre/post idle gates. The relative improvement over the prior row remains 8.482% because both used the same convention. No gain is attributed to the intended FP8 draft LM head because its runtime preparation log was absent. Preserve this approved receipt and do not duplicate-submit. Correction: `experiments/laguna-s-2.1-xpu-b70/notes/2026-07-26-throughput-window-accounting-correction.md`; queue: `data/localmaxxing-laguna-s-2.1-int4-b70-width12-dflash-fp8-102.971tok-20260726.queue.json`; response: `data/localmaxxing-responses/laguna-s-2.1-int4-b70-width12-dflash-fp8-102.971tok-20260726.response.json`.

- 2026-07-30: `cms8e85mr00fmpf013wvkqc0s` APPROVED — Laguna S 2.1 INT4 (4x B70), **119.598566758 tok/s** under current-policy conventional 99-inter-token-interval accounting; the same timestamps produce **120.806633089 tok/s** under the historical 100-event compatibility formula. Width 12 / DFlash depth 11 used BF16 KV, FP8 W8A16 draft projections, the exact target 146/145 graph, and a segmented 20/19 draft graph whose six attention bodies replay as graph-safe subgraphs. The first authorized cold 13-prompt score was 13/13 token-and-text exact vs canonical q1, all cache-zero, one invocation, no warmup or retry, and clean teardown/post-idle. Queue: `data/localmaxxing-laguna-s-2.1-int4-b70-segmented-dflash-attn-119.599tok-20260730.queue.json`; response: `data/localmaxxing-responses/laguna-s-2.1-int4-b70-segmented-dflash-attn-119.599tok-20260730.response.json`; evidence: `experiments/laguna-s-2.1-xpu-b70/notes/2026-07-30-segmented-dflash-attention-subgraphs-preregistration.md`.

- 2026-07-31: `cms905x22003spm01pwyvp3c9` APPROVED — Laguna S 2.1 INT4 (4x B70), **121.290560973 tok/s** conventional and **122.515718154 tok/s** historical compatibility. The separately named spill-free 128-GRF kernel is confined to exact width-12 target decode; draft, prefill, and other policies retain 256 GRFs. Two independent cold suites measured `120.086327950` and `121.290560973` conventionally; both were 13/13 token-and-text exact, cache-zero, target 146/145 and draft 14/13 on all ranks, with no warmup/retry and clean teardown. Queue: `data/localmaxxing-laguna-s-2.1-int4-b70-decode-grf128-121.291tok-20260731.queue.json`; response: `data/localmaxxing-responses/laguna-s-2.1-int4-b70-decode-grf128-121.291tok-20260731.response.json`; evidence: `experiments/laguna-s-2.1-xpu-b70/notes/2026-07-31-decode-grf128-confirmed-record.md`.

- 2026-07-31: `cms9osksu00b3pm010hf9bnk8` APPROVED — Laguna S 2.1 INT4 (4x B70), **122.828558121 tok/s** conventional and **124.069250627 tok/s** historical compatibility. Immutable BF16 group scales are cloned into contiguous `[expert,K/32,N]` layout only for exact width-12 target decode. Two independent cold candidates measured `121.383776672` and `122.828558121` conventionally; the same-DSO selector-off control measured `118.802183680`. All three were 13/13 token-and-text exact and cache-zero with target 146/145 and draft 14/13 on all ranks, no warmup/retry, and clean teardown. Queue: `data/localmaxxing-laguna-s-2.1-int4-b70-transposed-scales-122.829tok-20260731.queue.json`; response: `data/localmaxxing-responses/laguna-s-2.1-int4-b70-transposed-scales-122.829tok-20260731.response.json`; evidence: `experiments/laguna-s-2.1-xpu-b70/notes/2026-07-31-transposed-decode-scales-confirmed-record.md`.

- 2026-07-31: `cms9thsax00ccpm01cmddk057` APPROVED — Laguna S 2.1 INT4 (4x B70), **124.642412721 tok/s** conventional and **125.901426991 tok/s** historical compatibility. Exact width-12 Q/K RMSNorm plus NeoX RoPE preserves the incumbent BF16 reduction and rounding boundaries while reducing three device kernels to one per target attention layer. Two independent cold candidates measured `124.442780113` and `124.642412721` conventionally, 0.1604% apart and 1.314%/1.477% above the preceding confirmed record. Both were 13/13 token-and-text exact and cache-zero with target 146/145 and draft 14/13 on all ranks, no warmup/retry, and clean teardown. Queue: `data/localmaxxing-laguna-s-2.1-int4-b70-qknorm-rope-m12-124.642tok-20260731.queue.json`; response: `data/localmaxxing-responses/laguna-s-2.1-int4-b70-qknorm-rope-m12-124.642tok-20260731.response.json`; evidence: `experiments/laguna-s-2.1-xpu-b70/notes/2026-07-31-qknorm-rope-m12-confirmed-record.md`.

- 2026-07-31: `cms9wuuf300cqpm01t5i285tq` APPROVED — Laguna S 2.1 INT4 (4x B70), **125.461973164 tok/s** conventional and **126.729265822 tok/s** historical compatibility. Exact M12 shared-expert SiLU/multiply and routed-scale/add reduce 192 device operations to 96 per 48-layer target cycle on top of the exact Q/K RMSNorm+RoPE record. The first formally valid final-source suite was 13/13 token-and-text exact and cache-zero with target 146/145, draft 14/13, and selector evidence on all four ranks, no warmup or benchmark retry, and clean 72-second pre/post idle gates. A `125.068655744` diagnostic remains non-promoted because its local-scope evidence emitted only one marker. Queue: `data/localmaxxing-laguna-s-2.1-int4-b70-shared-elementwise-m12-125.462tok-20260731.queue.json`; response: `data/localmaxxing-responses/laguna-s-2.1-int4-b70-shared-elementwise-m12-125.462tok-20260731.response.json`; evidence: `experiments/laguna-s-2.1-xpu-b70/notes/2026-07-31-shared-elementwise-m12-record.md`.

## Qwen3.8 27B official FP8 (2x B70, vLLM XPU) — R187 whole-graph compile line (2026-09-03)

All three approved on submission (HTTP 201). Attestations: `experiments/qwen38-27b-b70/data/2026-09-03-qwen38-fp8-r18{8,7,1}-whole-graph-depth{1,2,3}-result.json`; responses in `data/localmaxxing-responses/`.

| label | run id | c | prompt tok | output tok | headline | notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `qwen38-27b-official-fp8-whole-graph-r187-tp2-mtp1-strict-55tok-20260903` | `cmtmfa23g01tvl601eyqliy9y` | 1 | 56 | 512 | **54.935 median 1-100 after TTFT** | R188 strict pair 55.006/54.865, 12/12 vs same-config MTP0 oracle; whole-graph compile (splitting_ops=[]) on the R156 image; identity c1-c16 |
| `qwen38-27b-official-fp8-whole-graph-r187-tp2-mtp2-strict-70tok-20260903` | `cmtmfa2i701tyl601yrkxjn46` | 1 | 56 | 512 | **70.142 median 1-100 after TTFT** | R187 depth-2 strict pair 70.146/70.138, 12/12 vs oracle; identity c1-c4 (two ladders) |
| `qwen38-27b-official-fp8-whole-graph-r187-tp2-mtp3-strict-79tok-20260903` | `cmtmfa2t101u1l601gth9lyx6` | 1 | 56 | 512 | **79.183 median 1-100 after TTFT** | R191 depth-3 strict pair 79.163/79.203, 12/12 vs oracle; identity c1-c16 (two ladders) |
| `qwen38-27b-official-fp8-whole-graph-r187-tp2-mtp4-strict-82tok-20260904` | `cmtmk61qo01x8l601vtqbitg5` | 1 | 56 | 512 | **82.396 median 1-100 after TTFT** | R197 depth-4 strict pair 82.447/82.345, 12/12 vs oracle; identity c1-c16 (two ladders, R197/R201) |
| `qwen38-27b-official-fp8-whole-graph-r187-tp2-mtp5-strict-86tok-20260904` | `cmtn23c500005mm010ierd4g3` | 1 | 56 | 512 | **86.182 median 1-100 after TTFT** | R200 depth-5 strict pair 86.266/86.097, 12/12 vs oracle; identity c1-c16 (two ladders, R204a/b) |

> **Correction (2026-09-07):** the command snippets in the four Qwen3.5 entries below name
> `ghcr.io/steveseguin/vllm-openai-xpu-b70`, a mirror tag pushed the same day that is still **private**, so that
> reference does not pull for anyone else. The identical image (same digest `sha256:521eb277…`) is public at
> `ghcr.io/steveseguin/vllm-openai-xpu-qwen38-int4`, which is what every recipe and package actually instructs users to
> pull, and an anonymous pull of it was verified by tag and by digest on 2026-09-07. Later submissions cite the public
> name; making the mirror public would also resolve it.

## Qwen3.5 4B W4A16 (1x B70, vLLM XPU) — R276 stack, MTP depth 3 with the draft-only INT4 head (2026-09-07)

Approved on submission (HTTP 201). Attestation: `experiments/qwen35-4b-b70/data/qwen35-4b-w4a16-tp1-mtp3-graph1-dhint4-20260907-v1-strict-result.json`; response in `data/localmaxxing-responses/`. Model `RedHatAI/Qwen3.5-4B-quantized.w4a16` 7a613872 served as published through the R276 image and the shared Qwen3.5 launcher; recipe `repro/qwen35-4b-w4a16-b70/`.

| label | run id | c | prompt tok | output tok | headline | notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `qwen35-4b-w4a16-tp1-mtp3-graph-drafthead-strict-177tok-20260907` | `cmtrj2tp3000hps01n3fadg9d` | 1 | 56 | 512 | **177.287 median 1-100 after TTFT** | campaign v1 depth-3 strict pair 177.406/177.168, 12/12 vs sibling and vs the MTP0 oracle (102.625/102.376, G1 12/12). The FP8-dynamic build of the same model is not submitted: it fails the base repeat-exactness gate (11/12, 9/12, 11/12 across three fresh-server pairs) |
| `qwen35-4b-w4a16-tp1-mtp3-graph-drafthead-shortlist67k-strict-192tok-20260912` | `cmtyqbecv0aq9ps01ms6eum7z` | 1 | 56 | 512 | **191.728 median 1-100 after TTFT** | 2026-09-12, R294: the draft-only INT4 lm_head scores a 67,248-row token shortlist (the target verifies every draft, so outputs cannot change). Campaign slu67k depth-3 strict pair 191.874/191.583, 12/12 vs sibling and vs the MTP0 oracle (G1 12/12); the same image scoring every row reads 177.56/177.26 (slbase). Image R294b (`sha256:78bd728d`); note `experiments/qwen35-4b-b70/notes/2026-09-12-the-draft-head-only-needs-a-shortlist.md` |

## Qwen3.5 9B W4A16 (1x B70, vLLM XPU) — R276 stack, MTP depth 3 with the draft-only INT4 head (2026-09-07)

Approved on submission (HTTP 201). Attestation: `experiments/qwen35-9b-b70/data/qwen35-9b-w4a16-tp1-mtp3-graph1-dhint4-20260907-w1-strict-result.json`; response in `data/localmaxxing-responses/`. Model `RedHatAI/Qwen3.5-9B-quantized.w4a16` a398088c served as published (compressed-tensors W4A16, publisher MTP head) through the R276 image and the shared Qwen3.5 launcher; recipe `repro/qwen35-9b-w4a16-b70/`.

| label | run id | c | prompt tok | output tok | headline | notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `qwen35-9b-w4a16-tp1-mtp3-graph-drafthead-strict-113tok-20260907` | `cmtrhoyl1000cps01o43bhl72` | 1 | 56 | 512 | **113.265 median 1-100 after TTFT** | campaign w1 depth-3 strict pair 113.627/112.904, 12/12 vs sibling and vs the MTP0 oracle (64.332/64.338, G1 12/12); 15% faster than the FP8 route on the same model and, without speculation, byte-exact at every concurrency rung through 64 users in both passes (1268.4 tok/s at c64, 64/64) where the FP8 route flips from c16 |
| `qwen35-9b-w4a16-tp1-mtp3-graph-drafthead-shortlist67k-strict-124tok-20260912` | `cmtyqbel70aqcps01zrvj4kjp` | 1 | 56 | 512 | **124.084 median 1-100 after TTFT** | 2026-09-12, R294 (as the 4B row): campaign slu67k depth-3 strict pair 124.030/124.130, 12/12 vs sibling and vs the MTP0 oracle (G1 12/12); same image scoring every row 113.48/113.49 (slbase); acceptance unchanged (0.928/0.827/0.726 per position against 0.919/0.787/0.712) |
| `qwen35-9b-w4a16-tp2-mtp3-graph-drafthead-strict-172tok-20260907` | `cmtrn9hoy001ops01qzd4axry` | 1 | 56 | 512 | **172.296 median 1-100 after TTFT** (two B70s, TP2) | campaign w3 depth-3 strict pair 172.271/172.321, 12/12 vs sibling and vs the two-card MTP0 oracle (97.586/97.535, G1 12/12); 17% above the FP8 route on two cards |
| `qwen35-4b-w4a16-tp2-mtp3-graph-drafthead-strict-237tok-20260908` | `cmtrycz0y002pps011142ifrk` | 1 | 56 | 512 | **236.916 median 1-100 after TTFT** (two B70s, TP2) | Four two-card depth-3 servers across campaigns t1 and t2: 240.615, 227.533, 240.158, 239.359. Three agree within 0.5% and one sits 5.4% low, so the submitted figure is the mean of all four rather than campaign t2's own pair (239.758) - t2 was run because t1's pair was too widely spread to submit, and quoting t2 alone would be selecting the better of two campaigns. Every campaign passed G1, G2 and both G3 comparisons 12/12, so it is lossless at either figure. The second card is worth +35% without speculation and +32% with it on this model |

## Qwen3.5 9B FP8-dynamic (1x B70, vLLM XPU) — R276 stack, MTP depth 3 with the draft-only INT4 head (2026-09-07)

Approved on submission (HTTP 201). Attestation: `experiments/qwen35-9b-b70/data/qwen35-9b-fp8-tp1-mtp3-graph1-dhint4-20260907-c2-strict-result.json`; response in `data/localmaxxing-responses/`. Model `RedHatAI/Qwen3.5-9B-FP8-dynamic` 790f0576 served as published (compressed-tensors FP8, publisher MTP head) through the R276 image and the FP8 recipe's strict launchers; recipe `repro/qwen35-9b-fp8-b70/`.

| label | run id | c | prompt tok | output tok | headline | notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `qwen35-9b-fp8-tp1-mtp3-graph-drafthead-strict-98tok-20260907` | `cmtqyanxc00bjpa01nojy87wp` | 1 | 56 | 512 | **98.139 median 1-100 after TTFT** | campaign c2 depth-3 strict pair 98.251/98.027, 12/12 vs sibling and vs the MTP0 oracle (50.165/50.173, G1 12/12); canaries on every server; cache zero; FP8 draft head gives 76.9 (c1); depth 4 withheld (8/12 vs the oracle); chat-mode workload with visible thinking measures 131.5 on the same prompts and is not submitted |
| `qwen35-9b-fp8-tp2-mtp3-graph-drafthead-strict-148tok-20260907` | `cmtqzhlvn00c0pa0109xxfb2f` | 1 | 56 | 512 | **147.801 median 1-100 after TTFT** (two B70s, TP2) | campaign c5 depth-3 strict pair 147.712/147.890, 12/12 vs sibling and vs the two-card MTP0 oracle (79.456/79.400, G1 12/12); same launcher with TENSOR_PARALLEL_SIZE=2; attestation `experiments/qwen35-9b-b70/data/qwen35-9b-fp8-tp2-mtp3-graph1-dhint4-20260907-c5-strict-result.json` |

## Qwen3.8 27B AutoRound INT4 (2x B70, vLLM XPU) — fixed-K W4A16 line with XPU graph capture and the draft-only INT4 head (2026-09-06)

Approved on submission (HTTP 201). Attestation: `experiments/qwen38-27b-b70/data/2026-09-06-qwen38-int4-r257-graph-drafthead-depth4-strict-result.json`; response in `data/localmaxxing-responses/`. Model `devan-carlin/Qwen3.8-27B-int4-AutoRound` bce40cac served through the plain gptq kernel path (identical tensors, relabelled); R228 image (`ghcr.io/steveseguin/vllm-openai-xpu-qwen38-int4@sha256:aaf920b0…`), fixed-K row-invariant oneDNN W4A16 extension 271db0d4 (GitHub release `qwen38-int4-fixed-k-r221-20260906`), FP16 32-row linears, grouped GDN speculative rows, `FULL_DECODE_ONLY` capture sizes 1-8, draft-only INT4 lm_head, MTP depth 4, TP2.

| label | run id | c | prompt tok | output tok | headline | notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `qwen38-27b-autoround-int4-fixed-k-graph-drafthead-tp2-mtp4-strict-112tok-20260906` | `cmtq3mx7e03gen701xxpwu67z` | 1 | 56 | 512 | **112.344 median 1-100 after TTFT** | R257 depth-4 strict pair 112.362/112.325, 12/12 vs sibling and vs the eager MTP0 oracle (R239: 34.21/35.64; with graphs R253: 49.83/49.89); identity-qualified through c16 on the warm two-pass ladder (R265b, 580.4 tok/s aggregate); 2K-32K real-content depth ladder 18/18 oracle-exact (R260b); recipe `repro/qwen38-27b-autoround-int4-b70` |
| `qwen38-27b-autoround-int4-fixed-k-graph-drafthead-shortlist67k-tp2-mtp4-strict-117tok-20260912` | `cmtyqbeu40aqgps011wl4mljo` | 1 | 56 | 512 | **117.528 median 1-100 after TTFT** | 2026-09-12, R294 on the served R276 configuration (TP2, depth 4, sizes to 320, INT4 draft head): R299 strict pair 117.463/117.593, 12/12 vs sibling and vs a fresh MTP0 oracle pair (G1 12/12, 50.01/50.04); same image scoring every row 112.74 (R300; its second server was lost to a copy-engine reset on card e3:00.0). Image R294b |
| `qwen38-27b-fp8-tp2-mtp5-shortlist-r310-strict` | `cmu4zwfht07nzlq01tyj03f17` | 1 | 56 | 512 | **88.407 median 1-100 after TTFT** | 2026-09-17, official Qwen3.8-27B-FP8 on two B70s, R310 image, MTP depth 5 with the draft-only INT4 shortlist head and decode-identical verifier rows, 33,024-token context: fresh pair 88.320 (review campaign) / 88.494 (package launcher replayed from an anonymous public-source download at 5b494649f), both 12/12 identical to the same-image no-MTP server (33.035), 64/64 on the 64-prompt sequential oracle plus two queued passes, 2K/8K/16K screen and chat quality exact; APPROVED. Attestation `experiments/qwen38-27b-b70/data/2026-09-17-fp8-tp2-mtp5-r310-promotion-attestation.json`, packet `experiments/qwen38-27b-b70/data/2026-09-17-fp8-two-card-depth5/`. Replaces the withdrawn September 4 depth-5 line (86.18, phantom first token). |
| `qwen38-27b-fp8-tp1-mtp5-shortlist-r310-24k-strict` | `cmu53h4l407o3lq01od0vwjrr` | 1 | 56 | 512 | **53.430 median 1-100 after TTFT** | 2026-09-17, official Qwen3.8-27B-FP8 on ONE B70 (32 GiB), R310 image, host-memory input embedding, MTP depth 5 with the draft-only INT4 shortlist head and decode-identical verifier rows, 24,576-token context with a 2,048-token prefill chunk: fresh pair 53.426 (research probe) / 53.435 (shipped launcher), both 12/12 identical to the same-image no-MTP server (19.41), 64/64 on the 64-prompt sequential oracle; the launcher run also matched the chat quality suite and a 21-request logprob replay. APPROVED. Attestation `experiments/qwen38-27b-b70/data/2026-09-17-fp8-tp1-mtp5-r310-24k-promotion-attestation.json`. |
| `qwen38-27b-fp8-tp2-mtp5-shortlist-allgather-r310-strict` | `cmu5qk0kz07zglq01eh1opkhx` | 1 | 56 | 512 | **90.476 median 1-100 after TTFT** | 2026-09-17, official Qwen3.8-27B-FP8 on two B70s, R310 image, MTP depth 5 with the draft-only INT4 shortlist head, decode-identical verifier rows and the two-rank allreduce done as one allgather plus a fixed-order add (launcher overlay `b70_allgather_allreduce.py`; oneCCL settings unchanged), 33,024-token context: fresh pair 90.370 (comm-2 campaign) / 90.583 (package launcher replayed from an anonymous public-source download at e24479d7f), both 12/12 identical to the same-image no-MTP server (33.861 under the same overlay, itself 12/12 identical to the ring-allreduce no-MTP outputs), 64/64 on the 64-prompt sequential oracle plus two queued passes, 2K/8K/16K screen and chat quality exact; APPROVED. Attestation `experiments/qwen38-27b-b70/data/2026-09-17-fp8-tp2-mtp5-r310-allgather-promotion-attestation.json`, packet `experiments/qwen38-27b-b70/data/2026-09-17-fp8-two-card-allgather/`. Supersedes `cmu4zwfht07nzlq01tyj03f17` (88.407, ring allreduce). |
| `qwen38-27b-fp8-tp1-mtp5-shortlist-r311b-32k-strict` | `cmu5wc2e50804lq01r0br2i5p` | 1 | 56 | 512 | **54.325 median 1-100 after TTFT** | 2026-09-17, official Qwen3.8-27B-FP8 on ONE B70 (32 GiB), R311b image (single-checkpoint speculative GDN state: one recurrent-state block per request, replay-commit of the accepted prefix), host-memory input embedding, MTP depth 5 with the draft-only INT4 shortlist head and decode-identical verifier rows, 32,768-token context at 0.975 memory (KV budget 40,140 tokens; the R310 recipe held 26,178): fresh pair 54.362 (ckpt-3 research launcher) / 54.288 (package launcher), both 12/12 identical to the same-image no-MTP server at the 896-token attention block (19.430; itself 12/12 identical to the 832-token reference), the package server 64/64 on the 64-prompt sequential oracle plus two queued passes, 2K/8K/16K screen, chat quality and the 21-request logprob replay exact; APPROVED. Attestation `experiments/qwen38-27b-b70/data/2026-09-17-fp8-tp1-mtp5-r311b-32k-promotion-attestation.json`, receipts `experiments/qwen38-27b-b70/data/2026-09-17-fp8-onecard-32k/`. Supersedes `cmu53h4l407o3lq01od0vwjrr` (53.430, 24,576 tokens, R310). |
| `qwen38-27b-fp8-tp1-mtp5-shortlist-r312d-32k-strict` | `cmu6ytqyr0827lq01b76whp6d` | 1 | 56 | 512 | **54.224 median 1-100 after TTFT** | 2026-09-18, official Qwen3.8-27B-FP8 on ONE B70 (32 GiB), R312d-c image (R311b plus the one-pass verifier attention `paged_decode_multiq`: the draft's five guessed rows are scored in one pass over the KV cache instead of one pass each), host-memory input embedding, MTP depth 5 with the draft-only INT4 shortlist head, decode-identical verifier rows and the single-checkpoint recurrent state, 32,768-token context at 0.975 memory: median of two fresh servers, 54.212 (lc-4 research launcher) / 54.236 (acceptance-campaign package launcher), both 12/12 identical to the same-image no-MTP references, 64/64 on the 64-prompt sequential oracle plus two queued passes, the 2K/8K/16K screen, the 2,048-30,720-token long corpus in three content types, chat quality and the 21-request logprob replay all exact; writing speed after a long prompt +10% at 16K, +14% at 24K and +17% at 30K, short prompts level. APPROVED (HTTP 201). Attestation `experiments/qwen38-27b-b70/data/2026-09-18-fp8-tp1-mtp5-r312d-32k-promotion-attestation.json`, receipts `experiments/qwen38-27b-b70/data/2026-09-18-fp8-onecard-r312d/`, response `experiments/qwen38-27b-b70/data/localmaxxing-responses/qwen38-27b-fp8-tp1-mtp5-shortlist-r312d-32k-strict-20260918.response.json`. The image `sha256:ea61e698...` was pushed to ghcr on 2026-09-18 as `r312d-fp8-tp1-20260918` and its registry digest came back equal to the pinned local id. Supersedes `cmu5wc2e50804lq01r0br2i5p` (54.325, R311b). This is the canonical record for this payload; the identical second POST `cmu6ytvxr082alq015dpjgiz4` below is withheld. |
| `qwen38-27b-fp8-tp1-mtp5-shortlist-r312d-32k-strict` (second POST of the same payload) | `cmu6ytvxr082alq015dpjgiz4` | 1 | 56 | 512 | **WITHHELD - accidental duplicate, not an independent result** | 2026-09-18, byte-identical re-POST of the payload behind `cmu6ytqyr0827lq01b76whp6d`, accepted seconds later and also APPROVED (HTTP 201). The repository owner submitted the queue file and the assistant submitted the same file again before seeing the first receipt, so two public records now describe one measurement. Per [`docs/localmaxxing.md`](../docs/localmaxxing.md) a duplicate is recorded as withheld and flagged here rather than omitted, so this row stays. It carries no new evidence: same queue payload, same two fresh servers, same 54.224 tok/s, same attestation. **It should be withdrawn or ignored upstream** - `scripts/submit_localmaxxing_results.py` has no delete or withdraw call and the public API exposes none, so nothing in this repository can remove it. Response `experiments/qwen38-27b-b70/data/localmaxxing-responses/qwen38-27b-fp8-tp1-mtp5-shortlist-r312d-32k-strict-20260918.duplicate.response.json`. |

The one-card R312d-c payload was submitted twice on 2026-09-18 by mistake and both POSTs returned 201 APPROVED. `cmu6ytqyr0827lq01b76whp6d` is the canonical record and the one the package and the index point at; `cmu6ytvxr082alq015dpjgiz4` is the accidental duplicate, withheld above and awaiting upstream withdrawal. Nothing was re-measured and no number changed between the two.

## Qwen3.8 Flash-Next 125B-A6B official FP8 (4x B70, vLLM XPU) — deterministic full-decode-graph line (2026-09-04)

Approved on submission (HTTP 201). Identity: the promoted MTP0 line (overlay
`2169dbfe` on `1372c62d` + staged kernels `2f829747`, `FULL_DECODE_ONLY`
capture size 1, `VLLM_XPU_MKLDNN_DETERMINISTIC=1`, public oneCCL twoshots,
W13-N32 MoE map, PLE-only UVA, TP4/EP4, 4352 served tokens), frozen packet
A78 at attempt 134. Fixed realistic suite v1 run once cold, cache zero on all
twelve prompts, 512 requested output tokens, every row past 100 generated
events. Payload queue:
`experiments/qwen38-flash-next-fp8-b70/data/20260904-tp4-mtp0-a134-localmaxxing-payload-queue.json`.

| label | run id | c | headline | notes |
| --- | --- | ---: | ---: | --- |
| `qwen38-flash-next-official-fp8-tp4-fullgraphdet-mtp0-realistic-20260904` | `cmtn32b2w000tmm01t7j2wlpn` | 1 | **14.433684 class-balanced median of prompt-class medians, 99 intervals after TTFT** (all-prompt median 14.757123, p10 14.015291, full after-TTFT 16.058, wall 15.046, TTFT median 1.86 s) | attestation `20260904-tp4-mtp0-a134-promotion-attestation.json` binds the suite JSON to the A73/A78 quality and determinism evidence |
### Qwen3.8 Flash-Next official FP8, TP4+EP4 deterministic full-decode graph, MTP0, W13-N64 MoE map (2026-09-08)

Approved on submission (HTTP 201, run `cmts8zca50032ps01e0ddqm18`), validated against the
server dry-run endpoint first. Identity: the MTP0 record's own overlay `2a372e86` with both
reference Triton kernels restored (`VLLM_XPU_HC_TRITON=1`, `VLLM_XPU_QSA_FUSED_INDEXER=1`),
never-routed experts host-placed at 3.5 GiB/rank, `FULL_DECODE_ONLY` capture size 1,
`VLLM_XPU_MKLDNN_DETERMINISTIC=1`, public oneCCL twoshots, TP4/EP4, 4352 served tokens, no
speculation — and **one line of the tuned M1 MoE map changed**: `W1_CONFIG.BLOCK_SIZE_N`
32 -> 64, which makes the W13 phase tile equal to the base tile so the phase delta is inert.
No source change: 64 was already an allowed tile, so the certified head runs unmodified and
the configuration is simpler than the 33.797067 one it supersedes.

Two cold suites, A325 (34.510128) and A326 (34.495292, fresh server); this submission reports
the lower. Every row of both is above every row of the superseded A301 suite, cache zero on
all twelve prompts. Lossless: six exact-2K and six exact-4K rows across A321/A322/A323 on
three servers all carry the certified stream's hashes `afffd2110812…` and `1d833e5f4633…`.
The server tile ladder measured around it: 31.39 at 16 (A320), 33.38 at 32 (A304, superseded),
34.15 at 64, 26.29 at 128 (A327) — an optimum, and this record sits on it.

Guide: `repro/qwen38-flash-next-fp8-tp4-mtp0-w13n64-b70-34tps-20260908/`. Payload queue:
`experiments/qwen38-flash-next-fp8-b70/data/20260908-tp4-mtp0-a326-w13n64-localmaxxing-payload-queue.json`;
receipt `data/localmaxxing-responses/qwen38-flash-next-fp8-tp4-mtp0-qsafused-w13n64-realistic-20260908.json`.

| label | run id | c | headline | notes |
| --- | --- | ---: | ---: | --- |
| `qwen38-flash-next-official-fp8-tp4-fullgraphdet-mtp0-placement-hctriton-qsafused-w13n64-realistic-20260908` | `cmts8zca50032ps01e0ddqm18` | 1 | **34.495292 class-balanced median of prompt-class medians, 99 intervals after TTFT** | supersedes `cmtrmp37v001bps01a7fi46nf` (33.797067), which is retained |

### Qwen3.8 Flash-Next official FP8, TP4+EP4 deterministic full-decode graph, lossless MTP1, exact serial GDN verifier rows in the kernel extension (2026-09-13)

Approved on submission (HTTP 201, run `cmtzask41000nlq011f16bpbc`). Identity: the fused-QSA
MTP1 overlay `6d872457` unchanged, with the GDN verifier rows run by the kernel extension's own
exact serial mode (`VLLM_XPU_GDN_NATIVE_SPEC_RECURRENT_SERIAL_EXACT=1`, persistent scratch,
completion barrier) on a `_xpu_C.abi3.so` rebuilt from kernel head `bbae3c5` over the lane head
`e421889` (the served build gates that mode to four rows); every other component of the 37.83
line unchanged. Same output authority: exact-2K `afffd211…` and exact-4K `1d833e5f…` on the three
certification servers (A364, A365, A366) and the record server; all twelve suite outputs
bit-identical to run `cmtrmp3mj001fps01thcathd0`. Frozen packets A364 (frozen-client battery)
and A367 (suite). Guide: `repro/qwen38-flash-next-fp8-tp4-mtp1-exactgdn-b70-47tps-20260913/`.
Receipt `data/localmaxxing-responses/qwen38-flash-next-fp8-tp4-mtp1-exactgdn-realistic-20260913.json`.

| label | run id | c | headline | notes |
| --- | --- | ---: | ---: | --- |
| `qwen38-flash-next-official-fp8-tp4-fullgraphdet-mtp1-placement-hctriton-qsafused-exactgdn-realistic-20260913` | `cmtzask41000nlq011f16bpbc` | 1 | **46.854250 class-balanced median of prompt-class medians (99 inter-token intervals after TTFT)** | +23.9% over the 37.83 line with identical outputs; short rows 53.4, exact-2K 48.2, exact-4K 48.5 tok/s on the certification battery |

### Qwen3.8 Flash-Next official FP8, TP4+EP4 deterministic full-decode graph, lossless MTP1, both reference Triton kernels (2026-09-07)

Approved on submission (HTTP 201, run `cmtrmp3mj001fps01thcathd0`). Identity: the fused-QSA
MTP1 overlay `6d872457` — the QSA pre-indexer restored to the model's own fused reference
kernel on top of the Triton-HC glue restoration — with the lossless MTP1 selectors, never-routed
experts host-placed at 3.5 GiB/rank, `FULL_DECODE_ONLY` capture sizes 1 and 2,
`VLLM_XPU_MKLDNN_DETERMINISTIC=1`, public oneCCL twoshots, W13-N32 MoE map, TP4/EP4, 4352
served tokens, one speculative token. Frozen packets A305 (frozen-client battery) and A306
(suite). Guide: `repro/qwen38-flash-next-fp8-tp4-mtp1-qsafused-b70-38tps-20260907/`. Receipt
`data/localmaxxing-responses/qwen38-flash-next-fp8-tp4-mtp1-qsafused-realistic-20260907.json`.

| label | run id | c | headline | notes |
| --- | --- | ---: | ---: | --- |
| `qwen38-flash-next-official-fp8-tp4-fullgraphdet-mtp1-placement-hctriton-qsafused-realistic-20260907` | `cmtrmp3mj001fps01thcathd0` | 1 | **37.825654 class-balanced median of prompt-class medians, 99 intervals after TTFT** | fastest lossless-MTP1 line |

### Qwen3.8 Flash-Next official FP8, TP4+EP4 deterministic full-decode graph, MTP0, both reference Triton kernels (2026-09-07)

Approved on submission (HTTP 201, run `cmtrmp37v001bps01a7fi46nf`). The MTP0 twin of the row
above: overlay `2a372e86`, both reference Triton kernels restored, never-routed experts
host-placed, W13-N32 MoE map, no speculation. Frozen packets A304 (frozen-client battery) and
A301 (suite). **Superseded on 2026-09-08** by `cmts8zca50032ps01e0ddqm18` (34.495292) and
retained. Receipt
`data/localmaxxing-responses/qwen38-flash-next-fp8-tp4-mtp0-qsafused-realistic-20260907.json`.

| label | run id | c | headline | notes |
| --- | --- | ---: | ---: | --- |
| `qwen38-flash-next-official-fp8-tp4-fullgraphdet-mtp0-placement-hctriton-qsafused-realistic-20260907` | `cmtrmp37v001bps01a7fi46nf` | 1 | **33.797067 class-balanced median of prompt-class medians, 99 intervals after TTFT** | superseded, retained |

### Qwen3.8 Flash-Next official FP8, TP4+EP4 deterministic full-decode graph, lossless MTP1, never-routed experts host-placed (2026-09-06)

Approved on submission (HTTP 201, run `cmtq59cy503jvn701kgvg62zt`). Identity: the lossless
MTP1 line (head `1b2a17c1`) with the same nine placement commits as the MTP0 row
(overlay `005dc578`): PLE table and input embeddings host-offloaded over UVA (12.25 GiB
budget, 12.22 GiB/rank), every hot routed expert resident, 3.5 GiB/rank of
never-routed experts in pinned host memory behind a per-expert offset table, tuned
W13-N32 map keyed on the logical expert count, one publisher speculative token.
Frozen packets A225 (battery: exact-2K 33.21/33.22, exact-4K 32.48/32.50, both MTP0
authorities reproduced, 6/7 quality, 16/16 repeat, exact needle) and A226 (suite).
Fixed realistic suite v1 run once cold, cache zero on all twelve prompts; all twelve
row hashes equal to the approved MTP0 and MTP1 rows. Payload queue:
`experiments/qwen38-flash-next-fp8-b70/data/20260906-tp4-mtp1-a226-localmaxxing-payload-queue.json`;
receipt `data/localmaxxing-responses/qwen38-flash-next-fp8-tp4-mtp1-placement-realistic-20260906.json`.

| label | run id | c | headline | notes |
| --- | --- | ---: | ---: | --- |
| `qwen38-flash-next-official-fp8-tp4-fullgraphdet-mtp1-placement-realistic-20260906` | `cmtq59cy503jvn701kgvg62zt` | 1 | **31.929484 class-balanced median of prompt-class medians, 99 intervals after TTFT** (all-prompt median 31.523812, p10 30.192517, wall 30.993, TTFT median 0.57 s) | attestation `20260906-tp4-mtp1-a226-promotion-attestation.json`; supersedes `cmtp5u0ip02eln701lntsl2ns` (27.048435) as the fastest quality-preserving row; every output pin equal to the MTP0 line |

### Qwen3.8 Flash-Next official FP8, TP4+EP4 deterministic full-decode graph, MTP0, never-routed experts host-placed (2026-09-06)

Approved on submission (HTTP 201, run `cmtq4elns03ivn701hgvpo053`). Identity: the promoted
MTP0 line with the clean placement overlay `cb59004b` (on `2169dbfe`; per-expert
offset table in the Triton MoE kernel, load-time placement, tuned map keyed on the
logical expert count), `FULL_DECODE_ONLY` capture size 1, `VLLM_XPU_MKLDNN_DETERMINISTIC=1`,
public oneCCL twoshots, W13-N32 MoE map, TP4/EP4, 4352 served tokens. Placement: PLE
table and input embeddings host-offloaded over UVA (12.25 GiB budget, 12.22 GiB/rank),
every hot routed expert resident, 3.5 GiB/rank of never-routed experts (census of the
exact-2K trajectory and the realistic suite) in pinned host memory. Frozen packets
A223/A224 (battery, two servers) and A227 (suite). Fixed realistic suite v1 run once
cold, cache zero on all twelve prompts, 512 requested output tokens; all twelve row
hashes equal to the approved A188 and A134 runs. Payload queue:
`experiments/qwen38-flash-next-fp8-b70/data/20260906-tp4-mtp0-a227-localmaxxing-payload-queue.json`;
receipt `data/localmaxxing-responses/qwen38-flash-next-fp8-tp4-mtp0-placement-realistic-20260906.json`.

| label | run id | c | headline | notes |
| --- | --- | ---: | ---: | --- |
| `qwen38-flash-next-official-fp8-tp4-fullgraphdet-mtp0-placement-realistic-20260906` | `cmtq4elns03ivn701hgvpo053` | 1 | **27.640875 class-balanced median of prompt-class medians, 99 intervals after TTFT** (all-prompt median 27.645364, p10 27.632006, wall 26.767, TTFT median 0.55 s) | attestation `20260906-tp4-mtp0-a227-promotion-attestation.json`; supersedes `cmtp3g14502cun701y5ey93rh` (25.617613) as the fastest no-speculation row; every output pin unchanged |

### Qwen3.8 Flash-Next official FP8, TP4+EP4 deterministic full-decode graph, lossless MTP1, VRAM headroom (2026-09-05)

Approved on submission (HTTP 201, run `cmtp5u0ip02eln701lntsl2ns`). Identity: the MTP1 lineage overlay `1b2a17c1`
(the 2026-09-03 exact-verify MTP1 selectors on the promoted `2169dbfe` line:
serial GDN verifier rows, row-wise TP all-reduce, row-wise hyperconnection norm
variance) + staged kernels `2f829747`, `FULL_DECODE_ONLY` capture size 1,
`VLLM_XPU_MKLDNN_DETERMINISTIC=1`, public oneCCL twoshots, W13-N32 MoE map,
TP4/EP4, 4352 served tokens, one speculative token, with the placement changed
exactly as on the MTP0 headroom row (`embed_tokens.weight` + `mlp.experts`
host-offloaded under a 13.4 GiB UVA budget, 13.78 GiB per rank); frozen packet
A190/A189 at attempt 189. Fixed realistic suite v1 run once cold, cache zero on
all twelve prompts, 512 requested output tokens, every row past 100 generated
events; all twelve row hashes equal to the approved MTP0 rows (A134 / A188). The
A190 battery reproduces both MTP0 depth authorities (exact-2K `afffd211…`,
exact-4K `c6193cc6…`), so the speculation is lossless at every measured pin.
Payload queue:
`experiments/qwen38-flash-next-fp8-b70/data/20260905-tp4-mtp1-a189-localmaxxing-payload-queue.json`;
receipt `data/localmaxxing-responses/qwen38-flash-next-fp8-tp4-mtp1-headroom-realistic-20260905.json`.

| label | run id | c | headline | notes |
| --- | --- | ---: | ---: | --- |
| `qwen38-flash-next-official-fp8-tp4-fullgraphdet-mtp1-headroom-realistic-20260905` | `cmtp5u0ip02eln701lntsl2ns` | 1 | **27.048435 class-balanced median of prompt-class medians, 99 intervals after TTFT** (all-prompt median 27.526174, p10 24.116202, full after-TTFT 28.210, wall 26.049, TTFT median 0.96 s) | attestation `20260905-tp4-mtp1-a189-promotion-attestation.json` binds the suite JSON to the A190 frozen-client battery and the A184/A190 exact-2K pair |

### Qwen3.8 Flash-Next official FP8, TP4+EP4 deterministic full-decode graph, MTP0, VRAM headroom (2026-09-05)

Approved on submission (HTTP 201, run `cmtp3g14502cun701y5ey93rh`). Identity: the promoted MTP0
line's exact code (overlay `2169dbfe` on `1372c62d` + staged kernels `2f829747`,
`FULL_DECODE_ONLY` capture size 1, `VLLM_XPU_MKLDNN_DETERMINISTIC=1`, public oneCCL
twoshots, W13-N32 MoE map, TP4/EP4, 4352 served tokens) with only the placement
changed: `embed_tokens.weight` and the routed experts matched by `mlp.experts`
host-offloaded under a 13.4 GiB UVA budget (every rank 13.78 GiB: embedding,
layer-0 experts, PLE, layer-1 experts, layer-2 `w13_weight`), frozen packet A187/A188
at attempt 188. Fixed realistic suite v1 run once cold, cache zero on all twelve
prompts, 512 requested output tokens, every row past 100 generated events; all
twelve row hashes equal to the approved A134 run. The old step was the xe driver
paging whole expert buffers over PCIe with the card full to the byte. Payload queue:
`experiments/qwen38-flash-next-fp8-b70/data/20260905-tp4-mtp0-a188-localmaxxing-payload-queue.json`;
receipt `data/localmaxxing-responses/qwen38-flash-next-fp8-tp4-mtp0-headroom-realistic-20260905.json`.

| label | run id | c | headline | notes |
| --- | --- | ---: | ---: | --- |
| `qwen38-flash-next-official-fp8-tp4-fullgraphdet-mtp0-headroom-realistic-20260905` | `cmtp3g14502cun701y5ey93rh` | 1 | **25.617613 class-balanced median of prompt-class medians, 99 intervals after TTFT** (all-prompt median 25.880608, p10 25.816470, full after-TTFT 25.652, wall 24.830, TTFT median 0.59 s) | attestation `20260905-tp4-mtp0-a188-promotion-attestation.json` binds the suite JSON to the A187 frozen-client battery (6/7 quality, 16/16 repeat, exact needle, exact-2K/4K authorities) and the three-server exact-2K pair |

## 2026-09-13: the served image moved to R304; the approved entries stand

The three approved 2026-09-12 entries (4B 191.728, 9B 124.084, 27B INT4 117.528) were measured on image R294b
(sha256:78bd728d). The recipes now serve R304 (sha256:7cd7bb16, the same stack rebased onto stock vLLM XPU v0.29.0
with three upstream fixes; see `experiments/qwen38-27b-b70/notes/2026-09-12-rebase-onto-vllm-v0290.md`). R304's strict
pairs under the recipe contract are 191.37/191.41 (4B), 123.22/123.86 (9B) and 117.24/116.95 (27B), within 0.5% of the
approved figures, so no re-submission was made; the R304 attestations and queue payloads are in each lane's `data/`
(`*-20260912-r304-strict-result.json`, `localmaxxing-*-r304-strict-20260913.queue.json`) should a resubmission ever be
wanted.

### Qwen3.8 Flash-Next Unsloth UD-IQ3_XXS, lab own Xe runtime, TP2, packet 97 record bundle (2026-10-18)

Submitted 2026-10-18 at about 06:44 UTC after a local dry-run and a server dry-run (HTTP 200 `{"valid": true}`): HTTP 201, run `cmvdgjqwj000rrf013ay3ew6t`, status APPROVED. It supersedes `cmvd78ela0007uj01k1ojlm8g` (55.686963). Receipt: `data/localmaxxing-responses/2026-10-18-packet97-record-bundle-chain-b-ws128.txt`.

**Identity:** packet 97 decision `f1e5d7f47fc0fe54` = packet 84's selection plus packet 91 route-fast + rec-both-plus and packet 90 E1 half-scale expert cache, with head=production. Packet 93's head-transpose was excluded after a lane-A loss.

**Evidence:** four brackets of the identical selection, all exact:
- lane A: +0.69% and +0.70%;
- lane B: +0.74%, plus one bracket inside 1.0% control drift.

Packet 97d's identical-selection rule admitted it.

**Chain history:**
- the first chain (`device-cards01-a`) failed at KD's host reference (E1 half-cache layout unsupported there) before any device execution;
- packet 97e fixed it with a sealed draft-only reference and added a 1,408-check every-window CPU startup gate;
- this chain ran in a fresh folder, `device-cards01-b`.

**Headline: 56.086987 tok/s** class-balanced (all-prompt 56.247777; WS128 window rate 56.351).
- +0.72% over packet 84.
- Progression since 2026-10-17: 39.42 → 45.70 → 46.00 → 46.96 → 51.03 → 52.90 → 54.16 → 55.19 → 55.69 → **56.09**.

### Qwen3.8 Flash-Next Unsloth UD-IQ3_XXS, lab own Xe runtime, ONE card, packet 58g (2026-10-18)

Submitted 2026-10-18 at about 02:55 UTC after a local dry-run and a server dry-run (HTTP 200 `{"valid": true}`): HTTP 201, run `cmvd8bhou000duj01hxaihg15`, status APPROVED. Receipt: `experiments/own-xpu-runtime/stage2/packet58s-onecard-submission/submission/card0-58g-a-v3/submission-response.txt`.

**Identity:** packet 58g one-card engine on card 0 (`0000:43:00.0`-filtered mask), all 48 target layers. 48.6 GB of packed routed experts are pinned in host memory, with an 18 GB device expert cache filled copy-on-miss and a zero-copy fallback miss path. Non-expert target weights (5.8 GB) and BF16 KV at 4,096 are on the device. Plain greedy, **no draft/MTP**. Arithmetic `iq3-p49-split32-v1`, exact to the packet 49 CPU oracle on all 12 prompts (fresh WS, WS128x and WS128 exactness repeats).

**Headline: 24.338653 tok/s** class-balanced (single whole-host WS128; WS128x under possible shared load measured 24.01).

**Public check:** HTTP GET of the public speed-test list for model id `cmtas1yaz000cqq01umzx85mw` returned 57 runs, 16 on one GPU, none on a single Intel Arc Pro B70. Other single-GPU hardware is faster (Strix Halo unified memory up to 110 tok/s, Radeon AI Pro R9700 63.97, CMP 170HX 46.05). This fills the 1x B70 slot; it is not a cross-hardware one-GPU record.

**Path to the submission:**
- four device refusals (58b GPUActive accounting, 58c lifetimes, 58e journal boundary/device mask, 58f `p28 extent/alignment` from an 8 KiB pointer table passed as a 360 MB weight bank) fixed in 58g with a full-size CPU gate over every submit-time extent check;
- packet 58s preparer; the server rejects `specNumTokens: 0`, so it is omitted for no-draft runs (the first preparation failed the server dry-run on it).

**Next:** packet 58h (one-card MTP draft feasibility).

### Qwen3.8 Flash-Next Unsloth UD-IQ3_XXS, lab own Xe runtime, TP2, packet 84 record bundle (2026-10-18)

Submitted 2026-10-18 at about 02:23 UTC after a local dry-run and a server dry-run (HTTP 200 `{"valid": true}`): HTTP 201, run `cmvd78ela0007uj01k1ojlm8g`, status APPROVED. It supersedes `cmvd48tdv083ale01clv86fbd` (55.189917). Receipt: `data/localmaxxing-responses/2026-10-18-packet84-record-bundle-ws128.txt`.

**Identity:** packet84-record-bundle = packet 80's pinned selection plus packet 82 `recurrence=rec-parallel` (GDN recurrence serial-preparation latency cut; identical arithmetic):
- packet 82 grid/confirmation: +0.93% on lane A, +0.42% on lane B over the larger same-lane control, 13/13 exact;
- packet 84s lane-B composition screen: 55.542 vs controls 55.050 / 55.011 (+0.93% over their mean), 13/13 exact, acceptance unchanged 0.7854.

Orchestration (`ops/packet84-orchestration/orchestrate.py`) pinned `experts=wide64` and `draft_head=production`, and recorded packet 81 (expert load-count, neutral) as a coordinator closure (`--closed`). Packet 83 (draft bytes) had no winner. Route-fast (+1.34% composed on lane B) was not admissible under this bundle's rules and is carried into packet 91. Placement 1 (24/24, draft on rank 1), 90 s chain gaps.

**Headline: 55.686963 tok/s** class-balanced (all-prompt 55.812214; WS128 window rate 55.956).
- +0.90% over packet 80.
- Progression since 2026-10-17: 39.42 → 45.70 → 46.00 → 46.96 → 51.03 → 52.90 → 54.16 → 55.19 → **55.69**.

**Submission-tool fix before posting:** packet 80's collection-phase `verify_receipt` fix (pass the lane-admission sidecar bytes) was ported to packet 84's tool.

### Qwen3.8 Flash-Next Unsloth UD-IQ3_XXS, lab own Xe runtime, TP2, packet 80 record bundle (2026-10-18)

Submitted 2026-10-18 at about 00:57 UTC after a local dry-run and a server dry-run (HTTP 200 `{"valid": true}`): HTTP 201, run `cmvd48tdv083ale01clv86fbd`, status APPROVED. It supersedes `cmvcuvh4q080wle01pgjwixvj` (54.162022).

**Identity:** packet80-record-bundle = packet 70's selection plus two changes, each confirmed exact and faster than same-lane production on both lanes:
- packet 73 `hc-wide` HC-gate kernels: +0.98% on A, +0.73% on B;
- packet 76 `ordered` rank-1 event retirement: +1.05% on A, +0.41% on B.

The evidence-based orchestration also proposed packet 78's route-fast + norm-fused via a composite screen. The coordinator pinned both back to production (`orchestrate.py --pin`), because norm-fused alone measured −0.65% and the composite scored below hc-wide alone on both lanes. Placement 1 (24/24, draft on rank 1), 90 s chain gaps.

**Headline: 55.189917 tok/s** class-balanced (all-prompt 55.344345).
- Hit/miss cycles 15.79/27.14 ms (packet 70: 16.09/27.57).
- Acceptance 0.787.
- +1.90% over packet 70.
- Progression since 2026-10-17: 39.42 → 45.70 → 46.00 → 46.96 → 51.03 → 52.90 → 54.16 → **55.19**.

**Submission-tool fixes before posting:**
- the collection-phase `verify_receipt` call now passes the lane-admission sidecar bytes;
- the draft-placement disclosure is placement-aware (the draft on rank 1 uses prefix rows of the shared head).

Evidence: `experiments/own-xpu-runtime/stage2/packet80-record-bundle/submission/prepared/`. Receipt: `data/localmaxxing-responses/qwen38-flash-next-unsloth-iq3xxs-ownrt-tp2-packet80-record-bundle-realistic-20261017.json`.

### Qwen3.8 Flash-Next Unsloth UD-IQ3_XXS, lab own Xe runtime, TP2, packet 70 record bundle (2026-10-17)

Submitted 2026-10-17 at about 20:35 UTC after a local dry-run and a server dry-run (HTTP 200 `{"valid": true}`): HTTP 201, run `cmvcuvh4q080wle01pgjwixvj`, status APPROVED. It supersedes `cmvcr0nee07wele01ypyng2nz` (52.899081).

**Identity:** packet70-record-bundle = packet 64's selection (draft-HC, batched rollback copies, 24/24) plus packet 65's `wide64` routed-expert kernels. `wide64` shares raw code/scale loads across adjacent chains while keeping exact order, so the arithmetic is unchanged.
- **Selection:** a preregistered both-lanes rule (`ops/packet70-orchestration`). Packet 65 quick screens were 13/13 exact on all 12 screens: `wide64` +5.39% on lane A, +4.80% on lane B over same-lane production.
- **Chain:** 90 s gaps instead of 305 s for every window.

**Headline: 54.162022 tok/s** class-balanced (all-prompt 54.304251).
- Hit/miss cycles 16.09/27.57 ms (packet 64: 16.45/28.37).
- Acceptance 0.787.
- +2.39% over packet 64. Today: 39.42 → 45.70 → 46.00 → 46.96 → 51.03 → 52.90 → **54.16**.

**First attempt failed.** It stopped at K2 (19:33 UTC) after its device work passed: a CPU-side validator rejected the new `experts` selection key. That was fixed and resealed (`6e18ee8ee`, wrapper-only), the failed tree was kept as `device-cards01-a-k2fail-20261017T1933`, and a fresh chain ran 19:43–20:34. All windows are from the fresh chain.

Evidence: `experiments/own-xpu-runtime/stage2/packet70-record-bundle/submission/prepared/`. Receipt: `data/localmaxxing-responses/qwen38-flash-next-unsloth-iq3xxs-ownrt-tp2-packet70-record-bundle-realistic-20261017.json`.

### Qwen3.8 Flash-Next Unsloth UD-IQ3_XXS, lab own Xe runtime, TP2, packet 64 record bundle (2026-10-17)

Submitted 2026-10-17 at about 18:47 UTC after a local dry-run and a server dry-run (HTTP 200 `{"valid": true}`): HTTP 201, run `cmvcr0nee07wele01ypyng2nz`, status APPROVED. It supersedes `cmvco3d6606u1le01941ek8hq` (51.033041).

**Identity:** packet64-record-bundle, sealed base `53ffe4605`, device binary `aeda7568…`. Selection `1-draft-hc-batch`, made by the preregistered both-lanes rule (`ops/packet64-orchestration`, 17:37 UTC). Screens were 13/13 exact on both lanes; +1.38% on lane A and +0.90% on lane B over same-lane production. It is packet 61x plus three changes:
- packet 63's draft-side HC schedules and fusions (draft arithmetic only; the target verifies every token);
- packet 62's batched rollback copies (one uploaded descriptor table and a flat copy kernel);
- balanced 24/24 placement, draft on rank 1.

**Headline: 52.899081 tok/s** class-balanced (all-prompt 52.960451).
- Hit/miss cycles 16.45/28.37 ms (packet 61x: 17.24/28.48).
- Acceptance 0.787.
- +3.66% over packet 61x. Today: 39.42 → 45.70 → 46.00 → 46.96 → 51.03 → **52.90**.

The first prepared bundle (`submission/prepared/`) was never posted: its notes were 2,068 characters, over the API's 2,000 limit. `prepared-v2` condenses the lane-admission and spin wording and keeps every disclosure; it is the same WS128 evidence.

Evidence: `experiments/own-xpu-runtime/stage2/packet64-record-bundle/submission/prepared-v2/`. Receipt: `data/localmaxxing-responses/qwen38-flash-next-unsloth-iq3xxs-ownrt-tp2-packet64-record-bundle-realistic-20261017.json`.

### Qwen3.8 Flash-Next Unsloth UD-IQ3_XXS, lab own Xe runtime, TP2, packet 61x spin + HC fusion (2026-10-17)

Submitted 2026-10-17 at about 17:25 UTC after a local dry-run and a server dry-run (HTTP 200 `{"valid": true}`): HTTP 201, run `cmvco3d6606u1le01941ek8hq`, status APPROVED. It supersedes `cmvcf84kb06r2le0174bgk16l` (46.962697).

**Identity:** packet61x-spin-hcfusion-wait, sealed base `4941d17af`, seal `7a4f76c0…`, device binary `c846812c…`. It is packet 56 plus two host/kernel-structure changes:
- controller waits: pure PAUSE spin with a yield every 256 iterations on mailbox, device and pending-draft progress waits; rank-0 queue profiling on, without timing reads (packet 56x variant (a));
- packet 60 HC fusion: three exact-order kernels per side, both sides, for the M=1 row and both serial M=2 rows, with unchanged BF16 intermediates and target arithmetic.

The target verifies every token, so outputs equal the packet 49 oracle (12/12 prompts, 1,536 tokens, repeated in fresh WS/WSs/WS128x/WS128 processes).

**Headline: 51.033041 tok/s** class-balanced (all-prompt 51.154559, p10 49.895).
- Hit/miss cycles 17.24/28.48 ms (packet 56: 18.22/33.04).
- Acceptance 0.787 (unchanged).
- +8.67% over packet 56. Today's progression: 39.42 → 45.70 → 46.00 → 46.96 → **51.03**.

**Resumed chain, disclosed:** the first chain (`device-cards01-a`) passed K0, K1a, K1b, K2 and W0p, then stopped at KD on a wrapper host-scratch path check. The wrapper-only repair (`53ffe4605`) left binaries, screen seal and dispatch unchanged. `device-cards01-b` imported those five receipts byte-identical under hash pins (`resume-manifest.json`, bound into the evidence bundle). KD, W2m, WS, WSs, WS128x and WS128 all ran fresh. The submission tool was extended (`05d39a699`) to admit that chain only through `resume_chain.validate(prepared=True)`; the payload notes and `engineFlags.chainResume` state the resume.

Evidence: `experiments/own-xpu-runtime/stage2/packet61x-spin-hcfusion-wait/submission/prepared/`. Receipt: `data/localmaxxing-responses/qwen38-flash-next-unsloth-iq3xxs-ownrt-tp2-packet61x-spin-hcfusion-wait-realistic-20261017.json`.

### Qwen3.8 Flash-Next Unsloth UD-IQ3_XXS, lab own Xe runtime, TP2, packet 56 draft-head prefix (2026-10-17)

Submitted 2026-10-17 at about 13:22 UTC after a local dry-run and a server dry-run (HTTP 200 `{"valid": true}`): HTTP 201, run `cmvcf84kb06r2le0174bgk16l`, status APPROVED. It supersedes `cmvcconpv06o9le01nnxeuwpi` (46.003849).

**Identity:** packet56-draft-prefix, sealed base `44cb624cb`, device binary `b3458fb1…`. It is packet 49d plus one draft-side change: the one-token MTP draft takes its proposal argmax over vocabulary rows [0, 91,392) of the shared output head.
- N was fixed by a preregistered rule on independent local text (99.51% coverage), never the benchmark.
- The target verifies every token with the full head, so its outputs equal the packet 49 oracle, 12/12.

**Headline: 46.962697 tok/s** class-balanced (all-prompt 47.206748, p10 45.525).
- Hit/miss cycles 18.22/33.04 ms (49d: 19.02/32.81).
- Acceptance 0.787 (49d: 0.791).
- +2.08% over 49d.
- The head micro-benchmark went from 1,424 to 540 µs and transferred almost entirely (−0.80 ms hit).

The generated payload notes field is bound to the computed result and does not mention the draft prefix; the linked result packet discloses it.

Evidence: `experiments/own-xpu-runtime/stage2/packet56-draft-prefix/submission/prepared/`. Receipt: `data/localmaxxing-responses/qwen38-flash-next-unsloth-iq3xxs-ownrt-tp2-packet56-draft-prefix-realistic-20261017.json`.

### Qwen3.8 Flash-Next Unsloth UD-IQ3_XXS, lab own Xe runtime, TP2, packet 49d-round3 (2026-10-17)

Submitted 2026-10-17 at about 12:10 UTC after a local dry-run and a server dry-run (HTTP 200 `{"valid": true}`): HTTP 201, run `cmvcconpv06o9le01nnxeuwpi`, status APPROVED. It supersedes `cmvc9xc0f06o0le01x7afsrcw` (45.695513).

Identity: packet49d-round3, sealed base `a58ed0d9a`, seal `6fdc4d1a…`, device binary `05b2c282…`. It is packet 49c plus these exact-order kernels:
- **banked from packet 53b:** expert gate/up virtual8 split-stream, expert down virtual16, small FFN virtual4;
- **selected from packet 54:** route-exp32-rank4 and recurrence rows4-shared.

The same `iq3-p49-split32-v1` oracle applies; the topology is unchanged.

**Integration gate.** The 49d integration trigger was a resource gate. The coordinator lowered it from 40 to 30 µs per layer, hash-bound in `coordinator-amendment.json`, before any 49d device work; this is disclosed in the result packet.

**Exactness.** KD, W2m (64/64), WS, WSs and WS128x passed, 12/12.

**Headline: 46.003849 tok/s** class-balanced (all-prompt 46.058122, p10 45.101).
- Hit/miss cycles 19.02/32.81 ms; acceptance 0.791.
- +0.67% over 49c. Only about 20% of the micro-benchmark projection transferred.

Evidence: `experiments/own-xpu-runtime/stage2/packet49d-round3/submission/prepared/`. Receipt: `data/localmaxxing-responses/qwen38-flash-next-unsloth-iq3xxs-ownrt-tp2-packet49d-round3-realistic-20261017.json`.

### Qwen3.8 Flash-Next Unsloth UD-IQ3_XXS, lab own Xe runtime, TP2, packet 49c-round2 (2026-10-17)

Submitted 2026-10-17 after a local dry-run and a server dry-run (HTTP 200 `{"valid": true}`): HTTP 201, run `cmvc9xc0f06o0le01x7afsrcw`, status APPROVED. It supersedes `cmv9wjmtj013gle01v8k1yg4v` (39.422009).

Identity:
- runtime: packet49c-round2, sealed build base `192ee28f2`, seal `2ebe64ad…`, device binary `0c69a30f…`; boot `2cba7160`;
- changes from SPEED6:
  - split32 QSA decode attention (packet 47, new arithmetic `iq3-p49-split32-v1`);
  - exact-order expert gate/up and down GEMV (packet 48b);
  - exact-order route, HC gate/low and attention output/combine (packet 51);
- topology unchanged: 23/25 split, MTP draft on rank 1, cards 0+1, capacity 4,096, BF16 KV.

Scope: the fixed realistic 12-prompt suite, cold, 128 tokens each, 99 intervals after TTFT.
- The owner's 2026-10-15 128-token scope authorization was extended to this pinned packet by the coordinator's 2026-10-17 decision, under the owner's standing instruction to decide and to submit verified records.
- The strict 512-cap gate is declared false.

Exactness: 12/12 exact against the packet 49 CPU oracle.
- The device windows (W2m 64/64 with layer fixtures; WS, WSs and WS128x 12/12) are the authority.
- The oracle repeat in a fresh process matched.
- Against the old arithmetic-v2 outputs, 3/12 prompts are identical and 9/12 diverge from token 4-78. This is informational: lossless against the line's own reference, as in the October 11 rebase.

Headline: **45.695513 tok/s** class-balanced (all-prompt 45.622004, p10 44.586).
- Acceptance median 0.791 (SPEED6 0.787).
- Hit/miss cycles 19.16/33.20 ms (SPEED6 22.20/38.72 ms), so the gain is kernel time.
- This was one timed WS128; no repeat confirmation has run yet.

Payload queue, result, attestation and evidence bundle: `experiments/own-xpu-runtime/stage2/packet49c-round2/submission/prepared/`. Receipt: `data/localmaxxing-responses/qwen38-flash-next-unsloth-iq3xxs-ownrt-tp2-packet49c-round2-realistic-20261017.json`.

### Qwen3.8 Flash-Next Unsloth UD-IQ3_XXS, lab own Xe runtime, TP2, packet 45 SPEED6: 23/25 split, draft on rank 1 (2026-10-15)

Submitted 2026-10-15 after a server dry-run (HTTP 200 `{"valid": true}`): HTTP 201, run `cmv9wjmtj013gle01v8k1yg4v`, status APPROVED. It supersedes `cmv9j70v100v1le01q9jxyx2r` (38.157157).

Identity:
- runtime: packet 45 SPEED6 `34c62b433` (seal build receipt `9b6fa7f3…`, device binary `a68963d2…`);
- placement: 23/25 target-layer split with the official one-token MTP draft head on rank 1;
- memory: right-sized scratch with a pre-launch 30 GiB per-card arena admission (85.22 MiB headroom on rank 1);
- speculative state: write-set-exact rollback snapshot with confirmed-redo restore reduction;
- kernels and controller: draft events profiled once, K2-selected kernels, native controller;
- context capacity: 4,096 positions (32K refused for this split).

Scope: the same fixed realistic 12-prompt suite, cold, 128 tokens each. This is the owner-authorized 128-token scope; the strict 512-cap gate is declared false, and the helper exception is pinned to the SPEED3 and SPEED6 identities only. Exactness: 12/12 bit-exact vs the arithmetic-v2 oracles. The device suite windows (W2m, WS, WSs, WS128x) are the exactness authority under the seal-6 amendment.

Headline: run 1 on cards 0-1, **39.422009 tok/s** class-balanced (all-prompt 39.269034).

Confirmation:

| Run | Class-balanced | All-prompt |
|---|---:|---:|
| Run 2, cards 0-1 (fresh process) | 39.386 | 39.219 |
| Replicate, cards 2-3 | 39.378 | 39.199 |
| Interleaved packet-44 control | | 37.211 (8/12 requests retained; its window was refused at packet 44's 6 GB build cap after device execution) |

The planned run 3 did not execute.

Payload queue: `experiments/qwen38-flash-next-ud-iq3xxs-b70/data/20261015-own-rt-iq3-tp2-c4096-s23dr1-localmaxxing-payload-queue.json`. Receipt: `data/localmaxxing-responses/qwen38-flash-next-unsloth-iq3xxs-ownrt-tp2-mtp1-c4096-s23dr1-realistic-20261015.json`.

| label | run id | c | headline | notes |
| --- | --- | ---: | ---: | --- |
| `qwen38-flash-next-unsloth-iq3xxs-ownrt-tp2-mtp1-c4096-s23dr1-realistic-20261015` | `cmv9wjmtj013gle01v8k1yg4v` | 1 | **39.422009 class-balanced median of prompt-class medians, 99 intervals after TTFT** | lab's own runtime; engineName `custom`; 2x B70; target-verified MTP1; 23/25 split, draft rank 1 |

### Qwen3.8 Flash-Next Unsloth UD-IQ3_XXS, lab own Xe runtime, TP2, packet 45 SPEED3: 24/24 split, draft on rank 0 (2026-10-15)

Submitted 2026-10-15 after a server dry-run (HTTP 200 `{"valid": true}`): HTTP 201, run `cmv9j70v100v1le01q9jxyx2r`, status APPROVED.

Identity:
- runtime: packet 45 SPEED3 `75d2c459d` (seal build receipt `8460585f…`, device binary `724e4dee…`), the lab's own two-process Xe runtime, one rank per card;
- arithmetic: arithmetic identity `iq3-p17-detmath-v2`;
- placement: 24/24 target-layer split with the official one-token MTP draft head on rank 0;
- speculative state: write-set-exact rollback snapshot (44.27 MiB per capture, full-state contract kept);
- kernels and controller: draft events profiled once, K2-selected kernels, native controller;
- context capacity: 4,096 positions.

The suite is the same fixed realistic 12-prompt suite as 2026-10-13: cold, `cached_tokens=0`, complete state reset per request, 128 generated tokens each. The owner authorized the same 128-token scope on 2026-10-15. The packet's own strict 512-cap gate reads false, and the payload declares it (`realisticSuiteScopeException`, `strict512TokenFinalGatePassed=false`). Exactness: 12/12 requests bit-exact against the immutable arithmetic-v2 oracles. The device suite windows (W2m, WS, WSs, WS128x) are the real-model exactness authority under the packet's seal-6 amendment.

Headline: class-balanced median of the 99-interval metric, **38.157157 tok/s** (all-prompt 38.004151). This is run 1, the pre-registered headline.

Same-boot confirmation on cards 0-1, alternating speed-repair-3 and packet-44 runs in fresh processes:

| Run | All-prompt median | Class-balanced |
|---|---:|---:|
| Speed repair 3, run 2 | 38.031 | 38.217 |
| Packet-44 control | 37.794 | |
| Speed repair 3, run 3 | 38.043 | 38.214 |

The second configuration (draft rank 1, cards 2-3) measured 38.131 class-balanced. Two submit attempts first returned HTTP 400, because the payload's 1,754-character literal `commandSnippet` overflowed the server's parsed `extraFlags` limit (1,000 characters). The snippet was compacted to the 2026-10-13 placeholder style (548 characters); the full commands are kept in `data/own-xpu-runtime-packet45-device-rounds-20261014/chains/970-978`.

Payload queue: `experiments/qwen38-flash-next-ud-iq3xxs-b70/data/20261015-own-rt-iq3-tp2-c4096-s24dr0-localmaxxing-payload-queue.json`. Receipt: `data/localmaxxing-responses/qwen38-flash-next-unsloth-iq3xxs-ownrt-tp2-mtp1-c4096-s24dr0-realistic-20261015.json`. Device-round ledger: `notes/2026-10-14-packet45-device-qualification-rounds.md`.

| label | run id | c | headline | notes |
| --- | --- | ---: | ---: | --- |
| `qwen38-flash-next-unsloth-iq3xxs-ownrt-tp2-mtp1-c4096-s24dr0-realistic-20261015` | `cmv9j70v100v1le01q9jxyx2r` | 1 | **38.157157 class-balanced median of prompt-class medians, 99 intervals after TTFT** | lab's own runtime; engineName `custom`; 2x B70; target-verified MTP1; 24/24 split, draft rank 0 |

### Qwen3.8 Flash-Next Unsloth UD-IQ3_XXS, lab own Xe runtime, TP2, target-verified official MTP draft head (2026-10-13)

Approved on submission (HTTP 201, run `cmv6pugme0020oa01fjrho6nx`), validated against the
server dry-run endpoint first (HTTP 200 `{"valid": true}`). Identity: packet 44
(`a668240d6`, device binary `e9ccb50a…`), the lab's own two-process Xe runtime
(arithmetic identity `iq3-p17-detmath-v2`), one rank per card, the model's official
one-token draft head on rank 1 supplying guesses with every accepted token verified by
the unchanged target (output identical to sequential decode), K2-selected kernels,
native controller, context capacity 4,096 (the reference's context). The fixed
realistic suite ran once per prompt, cold, 128 generated tokens each, complete state
reset per request; 12/12 requests bit-exact against their arithmetic-v2 CPU oracles
(1,536/1,536 tokens, 4,608/4,608 retained layer fixtures). Headline is the
class-balanced median of the 99-interval metric: **37.856264 tok/s** (all-prompt
median 37.766554). The same binary is exact at 32,768 positions (37.71/37.70 tok/s,
chain receipts linked from the packet). Reference llama.cpp SYCL two-card median on
the same suite: 28.49 tok/s. First submission for this model/quantization/GPU-count
category. Payload queue:
`experiments/qwen38-flash-next-ud-iq3xxs-b70/data/20261013-own-rt-iq3-tp2-c4096-localmaxxing-payload-queue.json`;
receipt `data/localmaxxing-responses/qwen38-flash-next-unsloth-iq3xxs-ownrt-tp2-mtp1-c4096-realistic-20261013.json`.

| label | run id | c | headline | notes |
| --- | --- | ---: | ---: | --- |
| `qwen38-flash-next-unsloth-iq3xxs-ownrt-tp2-mtp1-c4096-realistic-20261013` | `cmv6pugme0020oa01fjrho6nx` | 1 | **37.856264 class-balanced median of prompt-class medians, 99 intervals after TTFT** | lab's own runtime; engineName `custom`; 2x B70; target-verified MTP1 |


### Qwen3.8 Flash-Next Unsloth UD-IQ3_XXS, lab own Xe runtime, TP2, packet 103 record bundle (bundle 5, 2026-10-18)

Submitted 2026-10-18 at about 10:57 UTC after a local dry-run and a server dry-run (HTTP 200 `{"valid": true}`): HTTP 201, run `cmvdpmbbo0022rf017ynt8i35`, status APPROVED. It supersedes `cmvdgjqwj000rrf013ay3ew6t` (56.086987). Receipt: `data/localmaxxing-responses/2026-10-18-packet103-record-bundle-chain-b-ws128.txt`.

**Identity:** packet 103 decision `1ad512f75aab3fce` = packet 97's selection (route-fast, rec-both-plus, wide64+halfcache, hc-wide, head production) plus packet 100 down-tile16 (lossless 16-row down-weight transpose at load) and packet 101 split32 draft attention. Device binary `81cd3f47…`, build receipt `3d209d2d…`. Draft head prefix 91,392 rows (packet 56 preregistered rule).

**Evidence:** composites of the identical selection, all exact: lane A 57.551 vs controls 55.609 / 55.760 (+3.2%), lane B 57.291 vs 55.744 / 55.594 (+2.8%).

**Chain history:** the first chain (`device-cards01-a`, launched 09:16) passed K0–W2m including KD, then WS refused at admission (`drain_gate.py` negative sleep in the shared 60 s cooldown after a lane-B teardown; no device work; fault count unchanged). Packet 103x had earlier removed an import-time `RLIMIT_AS` that broke the first composite. The record chain re-ran in a fresh folder `device-cards01-b` (10:04–10:54) with the other lane paused; all 11 windows passed.

**Result:** 57.550573 tok/s class-balanced (57.739 all-prompt median), TTFT median 902.5 ms, wall rate 41.05 tok/s, 12/12 prompts and 1,536 tokens exact. Same 128-token owner-authorized scope as the previous records.


### Qwen3.8 Flash-Next Unsloth UD-IQ3_XXS, lab own Xe runtime, ONE card, packet 58p tile16 (2026-10-18)

Submitted 2026-10-18 at about 13:16 UTC after a local dry-run and a server dry-run (HTTP 200 `{"valid": true}`): HTTP 201, run `cmvdukc200064rf01lqsql9x8`, status APPROVED. It supersedes `cmvd8bhou000duj01hxaihg15` (24.338653). Receipt: `data/localmaxxing-responses/2026-10-18-packet58p-onecard-ws128.txt`.

**Identity:** packet 58g one-card engine (all 48 target layers on card 0, 48.6 GB host-pinned expert banks, 18 GB device expert cache, zero-copy miss path, BF16 KV, target-only plain greedy) with packet 100's lossless down-weight tile16 layout as the only change.

**Evidence:** packet 58n whole-host screen (one load per arm): production 20.999 / 21.336, tile16-only 26.274, all exact (+23%). Packet 125's transfer micro: tile16 raises zero-copy miss bandwidth ~1.27×. Packet 58q found most of the production arms' deficit in host preparation (major page faults); the record chain's WS128 ran with 0 major faults per token over 1,536 tokens (median host preparation 0.53 ms).

**Chain:** packet 58p `card0-58p-a`, 12:48–13:12 UTC, K1a, K1b, KD, W2m, WS, WS128x, WS128 all passed (first launch attempt at 12:47 refused in 3 s because the coordinator's waiter did not supply the oneAPI `LD_LIBRARY_PATH` that WINDOW.md passes through; relaunched with the recorded path). Public list checked 13:14 UTC: the only 1× B70 entry was the lab's own 24.339.

**Result:** 26.228599 tok/s (median of six prompt-class medians, 99 intervals), TTFT median 3.31 s, wall rate 15.80 tok/s, 12/12 prompts and 1,536 tokens exact. Single timed run; same 128-token scope as the previous record.


### Qwen3.8 Flash-Next Unsloth UD-IQ3_XXS, lab own Xe runtime, TP2, bundle 7 (packet 124c, 2026-10-18)

Submitted 2026-10-18 at about 14:30 UTC after a local dry-run and a server dry-run (HTTP 200 `{"valid": true}`): HTTP 201, run `cmvdx8urg0068rf01vvb32bcs`, status APPROVED. It supersedes `cmvdpmbbo0022rf017ynt8i35` (57.550573). Receipt: `data/localmaxxing-responses/2026-10-18-packet124c-record-bundle-chain-a-ws128.txt`.

**Identity:** bundle 7 = packet 103's selection plus packet 109 exact other-fusion (72 fewer launches per half), packet 105b exact target-head split (rank 0 computes suffix rows [202,240, 248,320), exact lowest-index merge) and packet 114 draft-head prefix 80,128 rows (preregistered on non-benchmark text; never tuned on the benchmark). Same selection as packet 118 (decision `89f2d60778eb2d6e`); packet 124c carries only host-side fixes (drain-cooldown clamp, K2 sub-selection, nine restored symlinks incl. the packet49 oracle link).

**Evidence:** composites of the identical selection vs packet 103's selection, all exact: lane A 58.321 vs 57.414 / 57.685, lane B 57.958 vs 57.190 / 57.345 (packet ratios +1.48% A, +1.40% B).

**Chain history:** packet 124 (11:37) failed at K2 (selection exact-key check saw `other_fusion`); packet 124b (12:22) passed K2 and W0p, then the queue runner stopped at the oracle-authority check (copied `oracle` directory instead of the packet 49 symlink); packet 124c (13:14–14:28, lane B paused through the whole-host windows) passed all 11 windows.

**Result:** 58.223834 tok/s class-balanced (58.205 all-prompt median), TTFT median 897 ms, wall rate 41.40 tok/s, 12/12 prompts and 1,536 tokens exact. Same 128-token scope as the previous records.

### Qwen3.8 Flash-Next Unsloth UD-IQ3_XXS, lab own Xe runtime, TP2, bundle 8 (packet 136, 2026-10-18)

Submitted 2026-10-18 at about 17:50 UTC after a local dry-run and a server dry-run (HTTP 200 `{"valid": true}`): HTTP 201, run `cmve4dtir007wrf01k57sdf23`, status APPROVED. It supersedes `cmvdx8urg0068rf01vvb32bcs` (58.223834). Receipt: `data/localmaxxing-responses/2026-10-18-packet136-record-bundle-chain-a-ws128.txt`.

**Identity:** bundle 8 = bundle 7 (packet 124c selection) plus packet 131b `rollback_state=banks`: rank 0's speculative snapshot rotates between banks instead of copying the full rollback state each cycle (about 61% of the 48.6 MB per-cycle capture bytes removed), with exact state transcripts and no extra device allocation. Placement 1 (24/24, draft on rank 1), BF16 KV, 4096 capacity, unchanged full target verification, draft prefix 80,128 rows preregistered on non-benchmark text.

**Evidence:**
- Lane B v4 fresh-load grid (packet 131b): +0.81% strict over every control, drift 0.11%, exact, acceptance unchanged.
- Lane A confirm (packet 136b): control 58.33 vs candidate 58.81, plus a composed 12×64 smoke, all exact.

**Chain:** `packet136-chain-a`, 16:55–17:42 UTC, K0 → WS128, all passed; GPU fault count unchanged (2). Lane B ran the packet 138 capture during the chain's lane-A-only windows.
- The first lane-A confirm (16:08) was refused before any device work: the entry script added `PYTHONDONTWRITEBYTECODE` to the closed environment. Packet 136b fixed it before any evidence was written.
- The sealed `prepare_submission` refused at the oracle-checker binding: packet 136's seal omits its own `oracle/suite_check.py`, which is the packet 49 symlink. Packet 136s fixed only that binding, in a copy (`ops/packet136s-submission/`), by checking the hash through the shared-oracle binding and the parent packet 124c seal. Every other check is unchanged and the sealed tree is untouched. The template's "target 23/25" text is a stale literal; the real split is 24/24 (`layer_boundary` 24).

**Result:** 58.798109 tok/s class-balanced (58.761837 all-prompt median), TTFT median 897 ms, wall rate 41.66 tok/s, 12/12 prompts and 1,536 tokens exact. Same 128-token scope as the previous records.


### Qwen3.8 Flash-Next Unsloth UD-IQ3_XXS, lab own Xe runtime, one B70, packet58w chain b (2026-10-18)

Submitted 2026-10-18 at about 19:12 UTC after a local dry-run and a server dry-run (HTTP 200 `{"valid": true}`): HTTP 201, run `cmve789qr008vrf01pm678ee8`, status APPROVED. It supersedes `cmvdukc200064rf01lqsql9x8` (26.228599). Receipt: `data/localmaxxing-responses/2026-10-18-packet58w-onecard-chain-b-ws128.txt`.

**Identity:** the packet58p one-card line (packet58g engine + tile16 down layout; 48.6 GB host-pinned experts, 18 GB immutable device expert cache, zero-copy misses, target-only, BF16 KV) plus packet58v `cache_maintenance=overlap`. Cache fills of the previous position run on the copy engine while the next position computes. Victims are republished as host pointers before reuse, and new device pointers are published at a later boundary only after the fill completes. Bytes and arithmetic are unchanged.

**Evidence:** packet58v one-load bracket (17:50–18:04 UTC), all views exact: serial 22.731 (first view, empty cache), overlap 28.116, serial 26.053, overlap 28.153, serial 26.079. The readiness rule was amended (p58wb) after this data and before any chain: the first, cold-cache view counts as warm-up, as in the packet58t precedent. The amendment is disclosed in the notes.

**Chains:**
- Chain a (`packet58-onecard-58w-a`, 18:12–18:37) passed every window, exact, but WS128 measured 25.773 (WS128x 28.078). It was **not submitted**. Codex CPU gates reading the GGUF ran during it.
- A note committed before any rerun (`notes/2026-10-18-own-runtime-packet58w-chain-a-result.md`) preregistered exactly one quiet-host rerun, with its result final either way.
- Chain b (`packet58-onecard-58w-b`, 18:43–19:08, all Codex units frozen, fresh fault review): every window passed, WS128x 28.204, WS128 28.043.

**Result:** 28.042989 tok/s class-balanced, TTFT median 3.04 s, wall rate 17.08 tok/s, 12/12 prompts and 1,536 tokens exact. Process faults over 1,536 tokens: 92 major, 26,047 minor; no new GPU fault lines (count 2). Same 128-token scope as the previous one-card records.


### Qwen3.8 Flash-Next Unsloth UD-IQ3_XXS, lab own Xe runtime, one B70, packet58z (2026-10-18)

Submitted 2026-10-18 at about 21:20 UTC after a local dry-run and a server dry-run (HTTP 200 `{"valid": true}`): HTTP 201, run `cmvebtu5f009frf01gsnfi2eh`, status APPROVED. It supersedes `cmve789qr008vrf01pm678ee8` (28.042989). Receipt: `data/localmaxxing-responses/2026-10-18-packet58z-onecard-ws128.txt`.

**Identity:** the packet58w record line (tile16 down layout, overlapped expert-cache maintenance, target-only, BF16 KV, zero-copy misses) with packet58x's larger device expert cache: 21,552,729,600 bytes, admitted from the measured device census with the 1.5 GB reserve and the measured host bound (packet58u). Cached bytes are immutable copies of the same expert bytes, so outputs are unchanged.

**Evidence:** packet58x one-load bracket (20:12–20:26 UTC), all views exact: 18 GB 23.110 (first view, cold-cache warm-up; excluded per the p58wb rule), max 29.569, 18 GB 28.157, max 29.364, 18 GB 28.200, a strict gain of +4.13% with warm-control drift of 0.15%. This clears the +2% chain rule on its own.

**Chain:**
- `packet58-onecard-58z-a`, 20:52–21:16 UTC, all seven windows passed, exact; Codex frozen from WS. The first launch at 20:52:06 refused before any device work: the coordinator's waiter wrote the fault review to the wrong filename. The relaunch at 20:52:43 used the packet's `evidence/fault-review-58z.json`.
- The submission was prepared with packet58z's own tool. Its vendored `shared_submission_cli.py` resolved `REPO_ROOT` to `stage2/` (`parents[1]` inside the packet folder), so the dry-run refused. `ops/packet58zs-submission/submit58z.py` imports the unmodified sealed CLI and corrects only `REPO_ROOT`; the sealed tree is untouched.

**Result:** 29.259764 tok/s class-balanced, WS128x 29.505, 12/12 prompts and 1,536 tokens exact. Process faults over 1,536 tokens: 26 major, 26,128 minor; no new GPU fault lines (count 2). Same 128-token scope as the previous one-card records.


### Qwen3.8 Flash-Next Unsloth UD-IQ3_XXS, lab own Xe runtime, one B70, packet58ad (2026-10-18)

Submitted 2026-10-18 at about 23:10 UTC after a local dry-run and a server dry-run (HTTP 200 `{"valid": true}`): HTTP 201, run `cmvefq3ep009orf0186k21lba`, status APPROVED. It supersedes `cmvebtu5f009frf01gsnfi2eh` (29.259764). Receipt: `data/localmaxxing-responses/2026-10-18-packet58ad-onecard-ws128.txt`.

**Identity:** the packet58z line (tile16, overlapped cache maintenance, 21.55 GB admitted device expert cache, target-only, BF16 KV, zero-copy misses) plus packet60's exact three-stage target-HC fusion, ported to one card by packet58ab. Three kernels per HC side (norm; low/activation + inject; gate + mix) replace the older seven-kernel path. Arithmetic is identical and outputs are unchanged. packet147 identified it as the top remaining one-card lever.

**Evidence:** packet58ab one-load bracket (22:29–22:42 UTC), all views exact: production 25.592 (first view, cold-cache warm-up, excluded), p60fusion 30.518, production 29.570, p60fusion 30.550, production 29.479. That is +3.21% strict with warm-control drift of 0.31%. packet58ad's readiness required the warm-up rule and ≥ +2% over 29.260.

**Chain:** `packet58-onecard-58ad-a`, 22:43–23:06 UTC, in the same whole-host hold as the bracket (review 32). All seven windows passed and were exact; Codex was frozen from WS. It was launched by the generic `fn-run/onecard-chain.sh` waiter (paths derived from the packet; `--check` first). Prepared with packet58ad's own submission tool; its brief fixed the vendored CLI's repository-root resolution, so no wrapper was needed.

**Result:** 30.395631 tok/s class-balanced, WS128x 30.391, 12/12 prompts and 1,536 tokens exact. Process faults over 1,536 tokens: 0 major, 26,136 minor; no new GPU fault lines (count 2). Same 128-token scope as the previous one-card records.

### Qwen3.8 Flash-Next Unsloth UD-IQ3_XXS, lab own Xe runtime, one B70, packet58ah (2026-10-19)

Submitted 2026-10-19 at about 01:20 UTC, after a local dry-run and a server dry-run (HTTP 200 `{"valid": true}`): HTTP 201, run `cmvekebvh00a0rf01q3v2c3cz`, status APPROVED. It supersedes `cmvefq3ep009orf0186k21lba` (30.395631). Receipt: `data/localmaxxing-responses/2026-10-19-packet58ah-chain-b-onecard-ws128.txt`.

**Identity:** the packet58ad line (tile16, overlapped cache maintenance, 21.55 GB admitted device expert cache, zero-copy misses, packet60 HC fusion, target-only, BF16 KV) plus the packet58ag one-card ports of three accepted two-card mechanisms:
- the HC-wide geometry;
- packet109's exact other-fusion;
- E1 exact half-scale expert cache, with ordered foreground retirement.

Arithmetic is identical and outputs are unchanged.

**Evidence:** packet58ag one-load bracket (23:56–00:08 UTC on 2026-10-19), all views exact (60/60):
- production 30.423 (first view, warm-up, excluded);
- ports 31.631;
- production 30.585;
- ports 31.620;
- production 30.511.

That is +3.38% strict with warm-control drift of 0.24%.

**Chains:** both ran in whole-host holds, with all seven windows passed and exact.
- **Chain a** (`packet58-onecard-58ah-a`, 00:17–00:41): WS128 **30.050**, below the record, refused by the packet's tool and **not submitted**. It had 3,736 process major faults against 124 in WS128x (31.536), with Codex frozen from WS.
- **Rerun preregistration:** exactly one quiet-host rerun was preregistered before any rerun (`notes/2026-10-19-own-runtime-packet58ah-chain-a-result.md`), with all Codex frozen from before K1a. Chain b is final; there is no third run and no choosing between attempts.
- **Chain b** (`packet58-onecard-58ah-b`, 00:52–01:16): WS128 **31.663**, with 24 major faults. WS128x 31.027 took the paging hit this time (2,079 major faults).
- Host paging of the file-mapped lookup tables varies between fresh windows. Packet58aj (resident lookup copies) is being prepared to remove that variance.

**Result:** 31.662719 tok/s class-balanced, 12/12 prompts and 1,536 tokens exact. No new GPU fault lines (count 2). Same 128-token scope as the previous one-card records; strict512 is false; 512-token prefill and natural completion are unmeasured.

### Qwen3.8 Flash-Next Unsloth UD-IQ3_XXS, lab own Xe runtime, one B70, packet58aj (2026-10-19)

Submitted 2026-10-19 at about 04:18 UTC, after a local dry-run and a server dry-run (HTTP 200 `{"valid": true}`): HTTP 201, run `cmveqsmsl00ebrf014yvrsosx`, status APPROVED. It supersedes `cmvekebvh00a0rf01q3v2c3cz` (31.662719). Receipt: `data/localmaxxing-responses/2026-10-19-packet58aj-chain-a-onecard-ws128.txt`.

**Identity:** the packet58ah record line, plus packet58t's exact resident lookup copies: every row of `token_embd` and `per_layer_token_embd` (29.3 GB) is copied into anonymous memory at load and SHA256-verified. There is no page-cache advice, mlock or setting change. The first-operation wait is 300 s. Arithmetic and outputs are unchanged.

**Evidence:** packet58ajb one-load bracket (03:18–03:33 UTC), 60/60 exact:
- mapped A0 26.928 (warm-up, excluded);
- resident 31.959;
- mapped 31.558;
- resident 32.061;
- mapped 31.525.

Minimum gain is +1.27% and drift 0.105%. The readiness wording ("within ±0.5%") was amended after the result to non-inferiority (≥ −0.5% vs every warm control); this is disclosed in the payload and is a readiness gate only.

**Chain:** `packet58-onecard-58aj-a`, 03:40–04:15 UTC. All seven windows passed and were exact. Codex was frozen from WS. WS128 **31.967** (0 major faults); WS128x 31.975 (1,716 major faults).

The two windows agree within 0.03%, whereas chains 58ah-a/b differed by up to 5% from host paging. Resident lookups made the timing window insensitive to page faults. This run had no rerun.

**Result:** 31.966820 tok/s class-balanced, 12/12 prompts and 1,536 tokens exact, and no new GPU fault lines (count 2). Same 128-token scope; strict512 is false; 512-token prefill and natural completion are unmeasured.


### Qwen3.8 Flash-Next Unsloth UD-IQ3_XXS, lab own Xe runtime, one B70, packet58as (2026-10-19)

Submitted 2026-10-19 at about 10:05 UTC, after a local dry-run and a server dry-run (HTTP 200 `{"valid": true}`): HTTP 201, run `cmvf31py400furf01tv54rxo7`, status APPROVED. It supersedes `cmveqsmsl00ebrf014yvrsosx` (31.966820). Receipt: `data/localmaxxing-responses/2026-10-19-packet58as-chain-a-onecard-ws128.txt`.

**Identity:** the packet58aj record line with the native host `wait()` changed from a 1 ms `sleep_for` poll to a bounded spin. The spin runs 250 µs, then sleeps ≤ 20 µs at a time, keeps every deadline and checks for errors on every iteration; it reimplements the two-card packet56w/56x semantics. Arithmetic, selection and kernels are unchanged. No host setting, governor or power state changed. The owner thread uses about 33% of one core instead of about 25%.

The chain binary (`4f957f34…`) is the bracket binary (`83abf236…`) rebuilt with only a CLI `--wait-policy` option (default poll; the chain passes spin). The diff is `57ba0ba0…`. GNU and Intel byte gates are identical with spin, poll and no flag.

**Why:** packet58aq's one-load diagnostic priced the per-token publication drain at 1.108 ms/token. The audit found the one-card port had inherited the older device layer's millisecond polling, which the two-card line removed long ago.

**Evidence:** packet58as one-load v5 bracket (08:37–08:51 UTC), 60/60 exact:
- poll A0 31.901 (warm-up, excluded);
- spin 34.577;
- poll 31.838;
- spin 34.568;
- poll 31.807.

Minimum gain is +8.58% and drift 0.096%.

**Chain:** `packet58-onecard-58as-a`, 09:23–09:58 UTC, quiet host. All seven windows passed and were exact. WS128 **34.573** (0 major faults); WS128x 34.308.

**Result:** 34.573038 tok/s class-balanced, 12/12 prompts and 1,536 tokens exact, and no new GPU fault lines (count 2). Same 128-token scope; strict512 is false; 512-token prefill and natural completion are unmeasured. This was chain attempt a, with no rerun.

The ledger work was done by Claude subagents, because Codex hit its usage limit at 09:09 UTC. Submission by the coordinator.

### Qwen3.8 Flash-Next Unsloth UD-IQ3_XXS, lab own Xe runtime, one B70, packet182c (2026-10-22)

Submitted 2026-10-22 at 10:32 UTC, after a local dry-run and a server dry-run (HTTP 200 `{"valid": true}`, 10:27:54 UTC): HTTP 201, run `cmvjejvoi03qcrf0138emu5a6`, status APPROVED. It supersedes `cmvf31py400furf01tv54rxo7` (34.573038). Receipt: `data/localmaxxing-responses/2026-10-22-packet182c-chain-a-onecard-ws128.txt`.

**Identity:** the packet58as record line (bounded spin wait, resident lookups, tile16, overlapped cache maintenance, 21.55 GB device expert cache, zero-copy misses, HC fusion, target-only, BF16 KV) plus packet176's copy-engine-free foreground token I/O (`--foreground-io kernel`). One compute-queue tail-store kernel writes `error`/`next_token` and the route rows into the pinned host slab, and one head-load kernel uploads the next token and lookup rows. No foreground copy command shares the copy engine with expert-cache fills. Engine `1b41fb4d…` is a byte copy of packet176's. All 12 outputs are identical to packet58as.

**Evidence:** packet176's bracket (+3.87%) never reached a correct chain. Chain 176-a ran the parent poll/copy line because of a flag-placement bug in `ops/onecard_chain_derive.py` (31.832, not submitted), and the bracket tree was later deleted. Packet182 re-bracketed the same binary, one-load v5, 09:33–09:46 UTC, 60/60 exact: 34.579 (A0 warm-up, excluded) / 35.951 / 34.590 / 35.955 / 34.584. Minimum gain +3.93%, drift 0.018%.

**Chain:** `packet58-onecard-182-a`, 09:47–10:21 UTC, derived by the packet182 waiter, Codex frozen from before K1a. All seven windows passed and were exact. Per-token records show kernel I/O on 1,536/1,536 tokens. WS128 **35.927** (6 major faults); WS128x 35.909 (0 major faults).

**Result:** 35.926720 tok/s class-balanced, 12/12 prompts and 1,536 tokens exact, no new GPU fault lines (count 2), TTFT median 1.89 s. Same 128-token scope; strict512 false; 512-token prefill and natural completion unmeasured. Chain attempt a, no rerun. The sealed submission tool kept old packet58aj wording (local label, scope-rule name, identity prefix, 58ah rerun paragraph) and its notes omit the spin CPU cost (owner thread about 33% of one core); disclosed here, tool unedited.

**Public list:** checked 2026-10-22 10:28 UTC by unauthenticated GET (HTTP 200, 69 runs for the model, complete, 24 single-GPU). The eight 1x Arc Pro B70 entries are all this lab's; the best was 34.573038 (`cmvf31py400furf01tv54rxo7`), which this run supersedes. No single-GPU UD-IQ3_XXS entry exists on other hardware. Faster single-GPU entries use other quantizations and hardware (Ryzen AI Max IQ4_XS 110 tok/s, R9700 IQ4_XS 63.97, CMP 170HX IQ1_S 46.05), so this is the best 1x B70 and best single-GPU UD-IQ3_XXS entry for the model, not a cross-hardware one-GPU record.

Preparation and verification by a Claude subagent; dry runs, submission and record update by the coordinator.

### Qwen3.8 Flash-Next Unsloth UD-IQ3_XXS, lab own Xe runtime, TP2, packet187 record bundle V3 (2026-10-22)

Submitted 2026-10-22 at about 18:25 UTC after a local dry-run and a server dry-run (HTTP 200 `{"valid": true}`): HTTP 201, run `cmvjvabyv040jrf01dricuz8s`, status APPROVED. It supersedes `cmve4dtir007wrf01k57sdf23` (58.798109). Receipt: `data/localmaxxing-responses/2026-10-22-packet187-record-bundle-v3-ws128.txt`.

**Identity:** bundle 8 (packet136 selection) plus V3: the target head is whole again on rank 1 (248,320 rows, no merge, no rank-0 suffix service) and rank 0 runs layers 24–25 for the verified token in the window where it used to wait for the draft (a boundary command that is never banked, never in the speculative image, and refuses unless the previous half was accepted at exactly this position and token); rank 1 starts at layer 26; plus packet153's static snapshot. Draft on rank 1, BF16 KV, 4096 capacity, unchanged full target verification, draft prefix 80,128 rows. Binary `693cc194…` is packet186's, reused byte for byte; 78 kernel objects are packet136's unchanged.

**Evidence:**
- packet183 (S1 dense scales, −6.2 %) closed the byte-cut family; the lever synthesis found the rank-0 suffix-head service σ = 0.40 ms tying rank 0 into every emission.
- packet185 measured the attribution on lane B (five fresh loads): un-split cost on rank 1 0.222 ms, decoupled B − A 0.851 ms; both V3 kill thresholds met.
- packet186 screen on lane B: one-load U/V3/U/V3/U 57.832/60.573/57.802/60.533/57.840, fresh split-head controls 58.595/58.441; every view 13/13 exact, identical draft proposals; +3.31 % over every control; rank-1 saving 0.463 ms per moved layer, boundary 1.026 ms.

**Chain:** `packet187-chain-a`, cards 0+1, 17:32–18:19 UTC, K0 → WS128 all passed, no kernel faults; endpoints idle since 16:44 UTC, stopped after the launcher's dry run, restored afterwards. WS128x 14.27/26.00 ms hit/miss cycle; WS128 14.07/25.78 ms.

**Result:** 60.659520 tok/s class-balanced (60.659520 all-prompt median, p10 58.52), TTFT median 892 ms, wall rate 42.56 tok/s, 12/12 prompts and 1,536 tokens exact, acceptance 0.783. Same 128-token scope; strict512 false; 512-token prefill and natural completion unmeasured. The prepared bundle's `ledger-entry.md` and `result-packet.md` were written before the submission and say "pending"; this entry, CURRENT.md and the threshold file carry the ID.

Preparation and verification by Claude subagents; dry runs, submission and record update by the coordinator.
### Qwen3.8 Flash-Next Unsloth UD-IQ3_XXS, lab own Xe runtime, TP2, packet190 record bundle k3x (2026-10-22)

Submitted 2026-10-22 at about 22:58 UTC after a local dry-run and a server dry-run (HTTP 200 `{"valid": true}`): HTTP 201, run `cmvk51wfn001gng01fpbfy89q`, status APPROVED. It supersedes `cmvjvabyv040jrf01dricuz8s` (60.659520, +2.78 %). Receipt: `data/localmaxxing-responses/2026-10-22-packet190-record-bundle-k3x-ws128.txt`.

**Identity:** packet187's record line (bundle 8 + full 248,320-row target head on rank 1 + packet153 static snapshot) with packet189's `k3x` selection: GDN layer 26 joins the guarded verified-token boundary on rank 0 (`rank0_layers 0-26`, `boundary rank0-k3`; rank 1 starts at QSA layer 27), `kernel_io=kernel` on both ranks (small synchronous copies as compute kernels, folded readbacks), `rank0_prepare=async`, and `boundary_export=copy` (the 20,480-byte handoff export stays on the copy-engine readback). Engine `87eec645…` (packet189; 78 packet136 parent objects relinked unchanged), gnu-host twin `a50588a9…`; memory plan `97a76116…` (rank 0 31,374,119,922 B); host floor 108,797,048,558 B + 1 GiB; arithmetic `iq3-p49-split32-v1`, BF16 KV, draft prefix 80,128, rank-1 MTP draft.

**Evidence:**
- packet188 (k3 + trims as first built) lost 0.26 %: the same lever with the export routed through a per-byte kernel; lever synthesis 3 split the boundary scopes (layer-26 kernels +0.459 ms = the rank-1 saving; export +0.540 ms for the same bytes) and priced the copy-engine export at +2.74 %.
- packet189 screen on lane B: one-load V3/k3x/V3/k3x/V3 60.615/62.242/60.444/62.225/60.498 with packet188's fresh V3 60.505; every view 13/13 exact, identical draft proposals and acceptance, drift 0.28 %; slower k3x +2.66 % over every V3 view; no kill rule fired (export 0.053 ms, boundary 1.481 ms, hit saving 0.530 ms, A trim 0.141 ms).
- packet190 admission `bracket_gate.py` re-derived both packet189 rows and packet188 row 1 from raw tokens, clocks and proposals (148 files pinned; 91 checks exact).

**Chain:** `packet190-chain-a`, cards 0+1, 22:06–22:53 UTC, K0 → WS128 all passed, no kernel faults; endpoints idle since 21:40 UTC (restore13 validations), stopped after the launcher's dry run, restored afterwards as `*-20261022-restore14`. WS128 hit/miss cycle 13.53/25.56 ms (packet187: 14.07/25.78).

**Result:** 62.345282 tok/s class-balanced (62.264891 all-prompt median, p10 60.21), TTFT median 912 ms, wall rate 43.16 tok/s, 12/12 prompts and 1,536 tokens exact, acceptance 0.787. Same 128-token scope; strict512 false; 512-token prefill and natural completion unmeasured. The prepared bundle's `ledger-entry.md` and `result-packet.md` were written before the submission and say "pending"; this entry and `scripts/packet49_record_threshold.json` carry the approved id.

### Qwen3.8 Flash-Next Unsloth UD-IQ3_XXS, lab own Xe runtime, one B70, packet58-onecard-cache23-chain (2026-10-23)

Submitted 2026-10-23 at about 02:36 UTC after a local dry-run and a server dry-run (HTTP 200 `{"valid": true}`): HTTP 201, run `cmvkcqznb002lng01fsrhjn7t`, status APPROVED. It supersedes `cmvjejvoi03qcrf0138emu5a6` (35.926720, +1.88 %). Receipt: `data/localmaxxing-responses/2026-10-23-packet58-onecard-cache23-chain-a-onecard-ws128.txt`.

**Identity:** the packet182c record line (bounded spin wait, resident lookups, tile16, overlapped cache maintenance, zero-copy misses, HC fusion, kernel foreground token I/O, target-only, BF16 KV) with the admitted device expert cache raised from 21.55 GB to **23.05 GB** (`cache_cap max23` = 23,049,601,024 B). The device plan was re-partitioned from packet182c's own lifetime receipts: driver allowance 604.8 MB measured → 671,088,640 B; bound 29,828,911,360 B; transient bounds 2,415,656,960 → 784,567,808 B (2.65× the measured live peak); host backing 100,487,123,456 B; the 30.5 GB DRM guard unchanged (loaded DRM peak 29.99 GB). Engine `083e3853…` (packet58-onecard-cache23), bound byte for byte; no compile.

**Evidence:**
- one-card lever synthesis 1 (packet182c-chain `analysis/`): the line is bound by 48 serial layer bodies; capacity was the only open lever above the screen bar (priced +0.6–0.8 %; packet58x's revisit condition satisfied by the 182c lifetime proof).
- packet58-onecard-cache23 screen on card 0 (00:57–01:10 UTC): K1a/K1b passed; one load max/max23/max/max23/max 35.892/36.546/35.929/36.569/35.925, every view 12/12 exact, drift 0.01 %, fills per token 15.449 → 13.457 (−12.9 %), no kill rule fired; +1.72 % (chain bar +2 % not met; chained under the idle-lanes rule).
- chain admission gate recomputed the five views from 330 raw files read in place.

**Chain:** `packet58-onecard-cache23-a`, card 0, 01:55–02:29 UTC, K1a, K1b, KD, W2m, WS, WS128x, WS128 all passed and exact; endpoints idle since 01:19 UTC (restore16 validations), stopped after the launcher's dry run, restored afterwards as `*-20261023-restore17`.

**Result:** 36.602512 tok/s class-balanced (37.433 all-prompt median, p10 34.75), 12/12 prompts and 1,536 tokens exact, TTFT median 1.79 s, wall rate 24.6 tok/s. Same 128-token scope; strict512 false; 512-token prefill and natural completion unmeasured. Chain attempt a, no rerun.

Preparation and verification by Claude subagents; dry runs, submission and record update by the coordinator.

### Qwen3.8 Flash-Next Unsloth UD-IQ3_XXS, lab own Xe runtime, TP2, packet195 record bundle diet (2026-10-23)

Submitted 2026-10-23 at about 07:34 UTC after a local dry-run and a server dry-run (HTTP 200 `{"valid": true}`): HTTP 201, run `cmvkniuvp003gng017f0s68rn`, status APPROVED. It supersedes `cmvk51wfn001gng01fpbfy89q` (62.345282, +2.03 %). Receipt: `data/localmaxxing-responses/2026-10-23-packet195-record-bundle-diet-ws128.txt`.

**Identity:** packet190's record line (k3x) with the exact instruction diet of the IQ2_S expert gate/up kernel (`p193diet::GateUp` replacing `p90exp::Kernel<IQ2_S,2560,WG64,wide>` at the exp-halfcache gate/up sites; same arithmetic order; bit-identical on all 384 real routes, the real rows and the random-block stress sets on both host twins and on device). Engine `b8482321…` (packet194; 25/25 inherited kernels SPIR-V-identical to the packet190 engine), gnu-host twin `5d8f3c05…`; memory plan, host floor and arithmetic unchanged (`iq3-p49-split32-v1`, BF16 KV, draft prefix 80,128, rank-1 MTP draft).

**Evidence:**
- packet192 issue-floor micro: both record expert kernels instruction-issue bound (no-load within 1–4 % of L2-warm).
- packet193 micro (card 2): exp-diet 0.784× production cold / 0.77× warm, byte-identical on every claimed stratum; the epilogue and down-kernel variants did not clear the bar.
- packet194 engine screen (lane B, 05:56–06:11 UTC): one load k3x/k3x-diet/k3x/k3x-diet/k3x 62.168/63.474/62.155/63.413/62.193, every view 13/13 exact, identical proposals and acceptance, drift 0.06 %, gate/up saving 10.8–11.8 µs per layer on both ranks; +1.96 % (chain bar +2 % missed by 0.04 points; chained under the idle-lanes rule).
- packet195 admission gate re-derived packet194's rows from raw data (126 files pinned; 78 checks exact).

**Chain:** `packet195-chain-a`, cards 0+1, 06:43–07:31 UTC, K0 → WS128 all passed, no kernel faults; endpoints idle since 06:20 UTC (restore21 validations), stopped after the launcher's dry run, restored afterwards as `*-20261023-restore22`. WS128 hit/miss cycle 13.25/24.99 ms (packet190: 13.53/25.56).

**Result:** 63.611824 tok/s class-balanced (63.611824 all-prompt median, p10 61.44), TTFT median 892 ms, wall rate 44.10 tok/s, 12/12 prompts and 1,536 tokens exact, acceptance 0.787. Same 128-token scope; strict512 false; 512-token prefill and natural completion unmeasured. The prepared bundle's `ledger-entry.md` and `result-packet.md` were written before the submission and say "pending"; this entry and `scripts/packet49_record_threshold.json` carry the approved id.

Preparation and verification by Claude subagents; dry runs, submission and record update by the coordinator.


### Qwen3.8 Flash-Next Unsloth UD-IQ3_XXS, lab own Xe runtime, one B70, packet196 one-card diet chain (2026-10-23)

Submitted at 15:56 UTC after local validation and the 15:53 UTC server dry-run (HTTP 200 `{"valid": true}`): HTTP 201, run [`cmvl5k4p9004nng01z5xtanw5`](https://www.localmaxxing.com/runs/cmvl5k4p9004nng01z5xtanw5), status APPROVED. The measured **37.59560460827345 tok/s** supersedes the matching local one-card record `cmvkcqznb002lng01fsrhjn7t` (36.60251162011413 tok/s) by **2.713182632 %**. [Submission receipt](../data/localmaxxing-responses/2026-10-23-packet196-onecard-diet-chain-a-onecard-ws128.txt).

**Identity:** the cache23 record line with the exact instruction diet of its one-card halfcache IQ2_S expert gate/up kernel (`p58ag_diet::GateUp`, `expert_gateup=diet`). Engine `537c0807…` is the qualified screen binary, reused without compilation. Target-only greedy, no draft/MTP; card 0, all 48 layers; unchanged 23,049,601,024-byte expert cache, resident lookup copies, zero-copy misses, overlapped cache maintenance, bounded spin wait, kernel foreground token I/O, BF16 KV, context 4,096 and oracle `iq3-p49-split32-v1`. This remains the quantized compressed version, separate from the official FP8 model.

**Qualification:** `packet58-onecard-diet-a`, 15:17–15:51 UTC, K1a → K1b → KD → W2m → WS → WS128x → WS128 all passed. All windows drained cleanly, no cooperative termination or new GPU faults. The earlier coordinator admission refused before creating any chain output or fault review because it misclassified an unloaded endpoint unit's `inactive` status; the corrected launcher then ran this single device chain. No device retry occurred. The [independent audit](../experiments/own-xpu-runtime/stage2/packet196-onecard-diet-chain/evidence/device-chain-independent-audit.json) recomputed WS128 from raw tokens and timestamps and checked all seven receipts and postflight inventory; [chain evidence](../experiments/own-xpu-runtime/stage2/packet196-onecard-diet-chain/evidence/card0-diet-a/) retains the originals.

**Result:** median of six prompt-class medians, each prompt using 99 inter-token intervals from generated events 1–100: **37.595605 tok/s**. All-prompt median 38.436544, p10 35.685356; median TTFT 1.736 s, wall rate 25.315351 tok/s. All twelve registered cold prompts returned 128 exact tokens each (1,536 total), with `cached_tokens=0` and no prompt/KV/response reuse. [Prepared result](../experiments/own-xpu-runtime/stage2/packet196-onecard-diet-chain/submission/prepared-a/result.json) and [result packet](../experiments/own-xpu-runtime/stage2/packet196-onecard-diet-chain/submission/prepared-a/result-packet.md).

**Scope:** owner-authorized 128-token submission; strict512 and the strict 512-cap realistic final gate remain false. WS/WS128x/WS128 provide fresh exactness repeats; this submission uses the one timed WS128, and an independent fresh whole-host timing repeat remains pending. Standard 512-token prefill and full natural completion remain unmeasured. This is an approved improvement over the pinned local ledger, not a current global-record claim.

---

### 2026-12-07 — Arcane v1.1-universal (`d616c6b781`, Wave-8Q · IGC 2.43.9 / NEO 26.44, Strict Lossless FP16 KV)

| Submission ID | Status | Model (`hfId`) | Quant | GPUs | Spec | `tokSOut` (99-interval) | `tokSTotal` | TTFT | Receipt |
|---|---|---|---|---:|---|---:|---:|---:|---|
| `cmxdev4kg00kkml011jpy8cqj` | **APPROVED** | `SergiioB/Qwen4-35B-A3B-XeBit4` | `XeBit4` | 4× B70 | DFlash-2 (`spec=7`, P2P+fused HC) | **305.94 tok/s** | 280.17 | 29.6 ms | [`data/localmaxxing-qwen4-35b-a3b-xebit4-b70-4x-tp4-v11-20261207.json`](../data/localmaxxing-qwen4-35b-a3b-xebit4-b70-4x-tp4-v11-20261207.json) |
| `cmxdex6o600koml018j9s5da9` | **APPROVED** | `unsloth/Qwen4-35B-A3B-GGUF` | `UD-Q4_K_XL` | 4× B70 | MTP=5 Adaptive (P2P+fused HC) | **262.27 tok/s** | 246.80 | 34.2 ms | [`data/localmaxxing-qwen4-35b-a3b-ud-q4kxl-b70-4x-tp4-v11-20261207.json`](../data/localmaxxing-qwen4-35b-a3b-ud-q4kxl-b70-4x-tp4-v11-20261207.json) |
| `cmxdetyfa00khml01hlqjvirm` | **APPROVED** | `SergiioB/Qwen4-35B-A3B-XeBit4` | `XeBit4` | 2× B70 | DFlash-2 (`spec=7`, P2P+fused HC) | **226.81 tok/s** | 223.45 | 31.5 ms | [`data/localmaxxing-qwen4-35b-a3b-xebit4-b70-2x-tp2-v11-20261207.json`](../data/localmaxxing-qwen4-35b-a3b-xebit4-b70-2x-tp2-v11-20261207.json) |
| `cmxdeleru00jzml01gulws9lo` | **APPROVED** | `SergiioB/Qwen4-35B-A3B-XeBit4` | `XeBit4` | 1× B70 | DFlash-2 (`spec=7`) | **213.40 tok/s** | 211.92 | 53.8 ms | [`data/localmaxxing-qwen4-35b-a3b-xebit4-b70-1x-v11-20261207.json`](../data/localmaxxing-qwen4-35b-a3b-xebit4-b70-1x-v11-20261207.json) |
| `cmxdeqhso00kbml01ikx9b2en` | **APPROVED** | `unsloth/Qwen4-35B-A3B-GGUF` | `UD-Q4_K_XL` | 1× B70 | DFlash-2 (`spec=7`) | **165.13 tok/s** | 160.34 | 53.1 ms | [`data/localmaxxing-qwen4-35b-a3b-ud-q4kxl-b70-1x-v11-20261207.json`](../data/localmaxxing-qwen4-35b-a3b-ud-q4kxl-b70-1x-v11-20261207.json) |
| `cmxdepb4200k7ml01k0ynjl36` | **APPROVED** | `unsloth/Qwen4-35B-A3B-GGUF` | `UD-Q4_K_XL` | 2× B70 | DFlash-2 (`spec=7`, P2P+fused HC) | **202.30 tok/s** | 189.83 | 38.0 ms | [`data/localmaxxing-qwen4-35b-a3b-ud-q4kxl-b70-2x-tp2-v11-20261207.json`](../data/localmaxxing-qwen4-35b-a3b-ud-q4kxl-b70-2x-tp2-v11-20261207.json) |
