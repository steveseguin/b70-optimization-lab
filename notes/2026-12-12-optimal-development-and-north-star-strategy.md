# Arcane · Optimal development and North Star strategy

12 December 2026 · Planning audit of existing B70 results. No new GPU measurements.

**Optimize time per correct answer across one shared engine.** The [North Star](2026-12-06-master-tracker-and-north-star.md) sets a 450–500+ tok/s four-card XeBit4 goal. The cold mean is already 473.41. Prose delivers 280.92 with 34.1% draft acceptance, while code delivers 573.79 with 67.1%. First measure how much time rejected drafts cost on each workload. Keep the full prompt mix and report the slow cases.

## Roofline audit

The [live index](../data/arcane-live-benchmarks.json) is **v1.7a**, but its release series is still **v1.6**. All 15 source hashes matched. The [sweep](../docs/release-notes/arcane-v1.6-sweep-receipts.json) used a cold process per code, math and prose prompt, context 8,192, 256 generated tokens, greedy Lossless and FP16 KV. IDs below index `receipts` from zero. Inkling has a separate run ID and its adaptive DFlash-2 log prints `mtp=7(adapt)`.

| Release lane | B70s | ID | Mean tok/s | Target steps/s | Drafts accepted / proposed | Tokens/step |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B XeBit4 · DFlash-2 ≤7 | 1 | 0 | 306.10 | 84.19 | 539/982 · 54.89% | 3.38 |
| Same | 2 | 3 | 395.93 | 109.49 | 531/986 · 53.85% | 3.27 |
| Same | 4 | 6 | 473.41 | 129.22 | 532/962 · 55.30% | 3.28 |
| Qwen4 UD-Q4_K_XL · DFlash-2 ≤7 | 1 | 9 | 252.76 | 65.37 | 554/947 · 58.50% | 3.63 |
| Qwen4 GSQ-RCO-IQ3_S · DFlash-2 ≤7 | 1 | 15 | 197.86 | 53.76 | 545/963 · 56.59% | 3.48 |
| Inkling-2-Mini UD-IQ4_XS · DFlash-2 ≤7 | 1 | 21 | 165.44 | 53.50 | 512/1,011 · 50.64% | 3.02 |
| Same | 4 | 23 | 244.19 | 78.68 | 512/1,011 · 50.64% | 3.02 |
| Qwen3.8-27B Q4_K_M · MTP3 | 1 | 25 | 54.28 | 17.03 | 518/736 · 70.38% | 3.10 |
| Same | 2 | 27 | 84.48 | 26.53 | 518/736 · 70.38% | 3.10 |
| Gemma-4 26B-A4B UD-Q8_K_XL · MTP3, reference | 1 | 29 | 122.08 | 40.16 | 505/772 · 65.41% | 2.94 |

Mean tok/s is the published arithmetic mean. Pool `prompts[].decode_tail` counts and divide steps by summed `decode_ms / 1000` for verification cycles/s, including drafting, rejection and synchronization. Prefill supplies token one, so each row has 765 subsequent tokens. For example, Qwen4 1× took 226 steps in 2.68450 s and accepted 539 drafts. Pooled rates need not multiply back to the prompt mean.

### Where bandwidth matters

The [B70 memory roof](../docs/b70-ecc-and-vram.md) is **608 GB/s per card**. For each operator compare useful bytes/time with its memory roof and operations/time with its arithmetic roof at the same precision. The receipts give effective bandwidth on specific paths. They lack whole-run DRAM counters and matched FLOP counts. Multiplying model size by speculative output rate would charge the same weight read for every accepted token and every inactive expert.

| Family | Achieved effective GB/s and scope | Decision |
|---|---|---|
| Qwen4 | [16E-A](2026-12-06-master-tracker-and-north-star.md#L589) · XeBit4 TP4 `hc_down_inject` 271.3 → **301.8**, 0.607 ms/step | Recheck sync and idle gaps before another HC kernel. Doubling cards from two to four raised cycle rate only 18%. |
| Inkling-2 | [16E-C](2026-12-06-master-tracker-and-north-star.md#L591) · K18 `PassMessages` **362–419**, only 7.5–20.7 µs/step | Profile expert and drafter time first. [17A](../docs/release-notes/arcane-v1.7a-7tu-gpumtp-k18-shortconv-receipts.json) wide K18 moved 375.07 → 378.12 aggregate tok/s. |
| Qwen3.8-27B | [13B-C](2026-12-06-master-tracker-and-north-star.md#L397) · raw Q4_K 17,408 × 5,120 **468 at M=1, 307 at M=4** | Target multi-row weight reuse. The 17A host/GPU MTP comparison was flat at 44.14/44.12 tok/s. |
| Bonsai-27B PTQ1_0 | [16W](../docs/release-notes/arcane-v1.6w-mla-bonsai-receipts.json) · plain M=1 **100.3 → 122.4** as reported using a fixed weight multiplier | Screen #336 shared attention work. Plain code reached 21.09 tok/s. The separate MTP3 three-prompt mean was 43.89 with exactness checks. |
| GLM-4.7-Flash UD-Q4_K_XL | [16A-MLA](2026-12-06-master-tracker-and-north-star.md#L562) · 47-layer FP16 attention microbenchmark, 8,192 positions, **170.4** at M=1 | [16W](../docs/release-notes/arcane-v1.6w-mla-bonsai-receipts.json) code lookup 0/5 gave 96.78/106.82 tok/s with matching IDs. Keep [16Z](../docs/release-notes/arcane-v1.6z-flashmla-multimodal-ux-receipts.json) lookup5 at 231.30 on its separate P1024 workload. |
| LFM2-VL-1.6B Q8_0 | [16S runs 34–36](../docs/release-notes/arcane-v1.6s-vit-gdn-receipts.json) · **360.0 / 273.0 / 275.0** logical weight estimates only | Plain decode 289.4 / 219.5 / 221.1 tok/s. OCR and table passed. The 1080p UI answer failed. Track vision latency and task success together. |
| Gemma-4 reference | [9T-B](2026-12-06-master-tracker-and-north-star.md#L296) · 26B global HD512 FP16 Split-K **237** | Carry the frozen reference unchanged. No Gemma work packages. |

GLM uses `47 × 8192 × 576 × 2 B / 2.603 ms` from the local 16A log `/tmp/w16a_mla/test_mla_dpas_out.txt`, line 32. LFM uses the [Q8_0 preset](../arcane/benchmarks/bench_vision.py) GGUF's 1,243,868,160 tensor bytes, including the [tied head](../arcane/src/models/lfm3_graph.hpp), once per reported output token. This excludes the projector and KV. No LFM physical bandwidth was recorded. **Bonsai and GLM lack step and acceptance counts.** Record proposed, verified, accepted, rejected, committed and elapsed time next run. LFM's plain path has no draft acceptance rate.

## Seven translation units · cut dependencies before adding objects

The [seven objects already exist](../arcane/ARCHITECTURE.md). `python3 -B tools/analyze_arcane_tu_coupling.py --json` reported source SHA-256 `ebe848dc7dc9dfc863233fdf7e3a00f07ddee1b846539c24bb80067a0ead6806`, 123,440 unique lines and 355,020 summed across TUs (**2.88×**). Qwen4 reaches 82,192 lines, Qwen35 60,573, other models 55,364, MLA MoE 52,975, LFM3 49,508, Inkling 38,276 and the CLI 16,132. The [analyzer](../tools/analyze_arcane_tu_coupling.py) follows possible literal includes. Compiler dependency files and rebuild timings decide actual cost.

**Four known couplings, zero new violations, zero unresolved includes.** Retire one edge at a time.

| Order and include path | Extraction and proof |
|---|---|
| 1 · `b70_engine.cpp → qwen4_dflash2_host.hpp` | Expose the DF2 window through host metadata. Keep graph and device code private. Check the ready banner and wide prefill hint. |
| 2 · `b70_engine.cpp → engine.hpp → model_graph.hpp → xe2_sampler.hpp` | Expose sampling parameters and mask views. Hide SYCL sampling and host schema compilation behind narrow interfaces. Check greedy, seeded and constrained rollback. |
| 3 · `qwen35_tu.cpp → qwen35_graph.hpp → qwen35_mtp.hpp → gemma4_mtp.hpp` | Extract `q40p_eligible` and `upload_q40p` into one planar loader. Compare single and stacked upload bytes and MTP continuation. |
| 4 · `qwen4_tu.cpp → qwen4_graph.hpp → qwen35_vision.hpp` | Share the Qwen encoder and M-RoPE types behind a common vision interface. Compare stills, odd frame pairs, positions and IDs on both families. |

**30 headers reach at least three TUs.** All seven see `gguf.hpp`, `safetensors.hpp`, `json_schema_mask.hpp`, `xe2_sampler.hpp`, `dispatch_m.hpp`, `model_graph.hpp`, `platform.hpp` and `model_factories.hpp`. Move inline Inkling methods into its TU and split metadata from parsing. At six, separate `device.hpp` queue/buffer declarations from uploads. At five, prioritize `xe2_gemv.hpp` (15,706 lines, dense vs MoE/I-quant), `xe2_ops.hpp` (7,667, move QSA/GDN/GQA includes to consumers) and `tp_allreduce.hpp` (wire primitives vs host scheduling). Measure clean, no-op, CLI, leaf and shared edits, peak RSS and rebuilt objects in both AOT and development builds.

## Anti-silo rules

- One executable, one `ModelGraph` contract and one factory definition per family. Keep family state private. Share loaders, kernels and transport under `arcane/include`. Extend capabilities through the same pipe and server. No parallel model runners or header-local copies of mutable process state.
- Freeze interfaces first. Assign one writer per file and affected object set, serialize overlapping headers and use one build integrator. Check both build lists, compiler dependencies, symbols, device images and CLI-only rebuilds. Require zero new cross-family edges. Remove exceptions as their tests pass.
- Gate every model, quantization and topology independently against its own unchanged target with full 16-bit KV. Screen operator bits and time first. Batch survivors into cold matched ABBA runs with at least two fresh starts per arm, distinct prompts and zero reuse. Report TTFT, p99 gaps, verified throughput, memory, failures and quality. Keep cache hits, profiles and lossy modes separate. Record negative results and reopen conditions.

## Ranked roadmap · Wave 17C through 17H

Follow the [active queue](2026-12-06-master-tracker-and-north-star.md#L747) and [backlog](2026-12-11-arcane-prioritized-backlog.md). This ordering proposes the later waves. Carry forward 17B grammar and #318/#287 only with passing receipts. Recheck #228 delayed-rank failure before publishing tokens or snapshots.

| Rank | Wave | First work and exit test |
|---:|---|---|
| 1 | 17C | Protect #317 at 2,051/2,052 visible tokens. Start #262 transactional FP16 trunk + MTP growth and DeepSeek-V4.1-Flash PP=6 inventory. In disjoint slots screen #330 integer frame selection, S3/S4 fairness, #336 packs and 1M QSA score tiling. Require byte, ID and rollback controls before integration. |
| 2 | 17D | Compare 8K occupied at 8K/256K configured using mapped bytes and p99 growth stalls. Test mixed c8/c16 starvation, queue refunds and video TTFT. Start copy-on-write only after snapshot isolation. Keep #295 non-lossless QKV separate. Retire CLI couplings 1–2. |
| 3 | 17E | Price drafts per slot on Qwen4 and Inkling. Test batched GDN updates and requested-only logits independently. Keep changes only when committed tok/s rises across the cold mix without tail regression. Retire loader coupling 3. |
| 4 | 17F | Gate per-slot QSA block IDs, ties, rewind and ragged reuse. Cross the 32,768 pooled-block selector boundary before actual 128K/1M needles. Record scratch peak and full-length recall. Retire vision coupling 4. |
| 5 | 17G | Advance PP=6 after the fit check. Use contiguous stages on cards 0–5, one context per card and bounded host staging. Match all five cuts, logits and continuation to the unsplit reference before timing fill, bubbles and drain. |
| 6 | 17H | Rerun matched cold suites and build probes. Qualify G21 B580 and B60 separately on hardware. Keep six-card and 128K entries pending until their own receipts exist. Preserve prior records and link each verdict to evidence. |
