# Qwen4 competitor kernel prototypes and mining · M7 · 2026-12-12 UTC

**Two CPU tests and the full Qwen4 G31 syntax check passed.** All three prototypes are scratch-only and default off. No GPU ran. Device 0-ULP parity, generated code, memory peaks and speed remain open. The first wide test should batch GDN spans within the dense attention limit. For cold prefill, test the BF16 router independently. For long prompts, separate the selector from the much larger score allocation.

The [Xe2 deep dive](2026-12-12-xe2-competitor-deep-dive.md) ranks the long-context allocation first and router second. The [engine gap analysis](2026-12-12-sota-engine-feature-and-kernel-gap-analysis.md) puts wide attention correctness (K01) ahead of GDN batching (K02). They cover different workloads. The counts below compare M7 with the Arcane path actually displaced on **one rank**. Outside timings stay community-reported.

| Proposed screen | Eligible work | Exact change in source work | What could erase the benefit |
| --- | --- | --- | --- |
| 17C · `B70_M7_RING=1` | Four fused slot spans at each of 30 GDN layers | 120 → 30 step submissions per verify, unchanged state payload | Longest span sizes local memory for every group. Counter traffic or occupancy can dominate. |
| 17C · `B70_M7_ROUTER=1` | BF16 256 × 2,048 router, 1,024 physical prefill rows | One launch and 8 MiB of logical partial traffic removed per call | Four times fewer producer groups and more live accumulators |
| 17D · `B70_M7_LONG_QSA=1` | Flat selection at 262,144 complete blocks | One launch either way. 10 MiB → 3 or 5 MiB of score reads per row | One group per row, histogram contention, more local memory and possible cache hits in the control |

## What ran

Host `steve-TURIND8-2L2T`, December 11 Toronto time. Rebuilt both C++ tests in temporary scratch storage with GCC 13.3.0, assertions enabled, then ran both. The requested outer lock held across overlay generation, compilation and the final eight checks. Both the CPU run and the syntax command returned **exit 0**. This is the observed output in test order.

```text
PASS QSA compact=50 overflow=90 ordered IDs=71680 exact 3/5 scans
PASS BF16 router scalar schedule logits=425728 top8 IDs and weights=13304 changed by pairwise=119696 changed by dropping residual (row 1)=2304
Intel(R) oneAPI DPC++/C++ Compiler 2026.1.1 (2026.1.1.20260724)
Target: x86_64-unknown-linux-gnu
Thread model: posix
InstalledDir: /opt/intel/oneapi/compiler/2026.1/bin/compiler
Configuration file: /opt/intel/oneapi/compiler/2026.1/bin/compiler/../icpx.cfg
arcane/include/kernels/ssm/xe2_gdn_ba_fused.hpp: OK
arcane/src/models/qwen4_tu.cpp: OK
arcane/include/kernels/dpas/xe2_gemv.hpp: OK
arcane/include/kernels/norm_hc/xe2_ops.hpp: OK
arcane/include/kernels/attention/xe2_qsa_decode.hpp: OK
arcane/include/loaders/gguf.hpp: OK
arcane/include/kernels/ssm/xe2_gdn_fused.hpp: OK
arcane/src/models/qwen4_graph.hpp: OK
PASS G31 SYCL syntax, full scratch Qwen4 TU
```

M7 supplied no standalone GDN CPU test. The syntax pass parsed the staged GDN, router and QSA paths together. It did not execute workgroups, DPAS, atomics, slab writes or a model. `driver-diagnostic.log` records an earlier option conflict and `syntax.log` ends at the compiler banner. The transcript above comes from the rerun.

### Local replay and identity

Run in Bash from the lab root with the local scratch directory present. These files are outside the repository. `wire.py` rebuilds the overlay and `wiring.diff` against the sources it reads that day. The diff only contains call sites and the `run_head` extraction. The three headers must also be on the include path.

```bash
set -eo pipefail
M=/home/steve/.gemini/antigravity/brain/745ee54f-d29b-4ebf-b1dd-584ff980d2e2/scratch/swarm_m7_kernel_mining
export TMPDIR="$M"
python3 -B - "$M" <<'PY'
import pathlib,sys,subprocess,tempfile
m=pathlib.Path(sys.argv[1])
inc=pathlib.Path("arcane/include").resolve()
paths=[inc,inc/"runtime",inc/"loaders"]+[inc/"kernels"/k for k in "dpas moe attention ssm norm_hc quant sampling".split()]
with tempfile.TemporaryDirectory(dir=m) as out:
 for test in ["test_long_qsa","test_router_quarters"]:
  exe=pathlib.Path(out)/test
  subprocess.run(["g++","-std=c++20","-O2","-ffp-contract=off","-Wall","-Wextra","-Werror",*["-I"+str(p) for p in paths],test+".cpp","-o",exe],check=True,cwd=m)
  subprocess.run([exe],check=True,cwd=m)
PY
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 && flock /tmp/arcane_icpx_syntax.lock bash /home/steve/.gemini/antigravity/brain/745ee54f-d29b-4ebf-b1dd-584ff980d2e2/scratch/swarm_m7_kernel_mining/syntax.sh
```

The original scratch script re-sourced oneAPI and reopened its parent's lock. The only hand edit was to `syntax.sh` to respect `SETVARS_COMPLETED` and reuse the inherited lock descriptor, acquiring a lock itself when standalone. It retains `-fsyntax-only -fsycl-targets=intel_gpu_bmg_g31`, precise FP, contraction off, precise offload divide/sqrt, `-Werror` and the existing `-Wno-overriding-option`. No Arcane edit or diagnostic suppression was added.

The old scratch graph pin `37328a4ba1a8` had drifted before the run. The regenerated input was `c7cb88b86ec8`. The eight checks compare the live files with their hashes **at staging time**. For matching this run, check these SHA-256 prefixes separately.

| Scratch file | SHA-256 prefix | Scratch file | SHA-256 prefix |
| --- | --- | --- | --- |
| `gdn_spans.hpp` | `a107de5a2db9b820` | `wire.py` | `8c2020a06831267b` |
| `long_qsa.hpp` | `f57e771e083ce280` | `test_long_qsa.cpp` | `a4d25e825cace7bf` |
| `router_quarters.hpp` | `06cda3fad6c7b499` | `test_router_quarters.cpp` | `88b18c7c53f6d140` |
| `wiring.diff` | `0eeb464288cb8320` | `source.sha256` | `0cc2675f877dbb68` |
| `overlay/qwen4_graph.hpp` | `a2418e08dd9adb8d` | `syntax.sh` | `77c65500f2f8106d` |

## How to price a change

The [gap analysis](2026-12-12-sota-engine-feature-and-kernel-gap-analysis.md#how-to-read-the-rankings) uses 1–4 µs for each exposed submission. Its 15C-A example saved 125 µs across 30 launches including fusion effects. Fully hidden launches save zero. At a hypothetical `f` GHz, wall-clock equivalent cycles are `1,000 × f × µs`. For `D` logical bytes at an assumed `b` decimal GB/s, the equivalent is `D / (1,000 × b)` µs or `D × f / b` cycles. The examples use **2 GHz and 512 GB/s solely as unit conversions**, giving 256 B/cycle. No clocks, DRAM bytes or cycles were measured. Cache residency, instruction dependencies and overlap preclude adding these figures.

For a speculative cycle with `Y` committed tokens in `T` ms across the active slots, throughput is `1,000 × ΣY / ΣT`. If yield is unchanged and the exposed saving is `d` ms, fractional gain is `d / (T − d)`. Include proposal, target verification, rejection, commit and correction. The 16X 454.49 tok/s observation implies about 2.20 ms per emitted token on that workload. It supplies no duration for a multi-slot verification cycle.

## 1. Batch the GDN ring spans

**Wire at the existing [wide ring loop](../arcane/src/models/qwen4_graph.hpp#L7223-L7300) and [step dispatch](../arcane/src/models/qwen4_graph.hpp#L7433-L7453).** The fusion concept from tolewis/TensorFold #6769, covered in the [GDN comparison](2026-12-12-xe2-competitor-deep-dive.md#gated-deltanet), already exists in [Arcane's fused step](../arcane/include/kernels/ssm/xe2_gdn_fused.hpp). M7 changes who launches that step. `wire.py` extracts `run_head(it,h_v)` and a common `wide_gdn_args`. `gdn_spans.hpp` passes a 40 B table by value. Group `b × H_v + h` runs the existing recurrence on local head `h` for exactly the rows of span `b`.

- Require the wide speculative ring layout, an in-order queue, enabled and fusable GDN, head width 64 or 128, 2–8 configured slots, equal 2–8 slab rings, 2–64 flattened rows and at least two distinct contiguous spans. Each slot occurs once, positions advance by one within it, and its span fits the ring. Positions are zero-based 0–2,050. Replay outputs and final-only mode stay outside. Eligible `W`/`WN` can share the layout with `WM`. A single slot or ordinary wide step keeps its current path.
- `slice` advances inputs and output by first row, ring bases by `slot × slabs × snapshot_stride` and the arrival pointer by **span ordinal** × `H_k`. With multiple readers, require `B × H_k` zeroed counters for `B` spans, covered by the existing [per-slot allocation](../arcane/src/models/qwen4_graph.hpp#L4213-L4226). Preserve the last-reader reset. With one reader the pointer is null. Finish validation before clearing either active state. The original per-span loop remains the fallback.
- For `F` fresh slots, `B + 2F → 1 + 2F` commands per eligible layer including clears. `B × H_v` groups remain. Across 30 layers, four spans save 90 submissions or **0.09–0.36 ms**, equivalent to 180,000–720,000 cycles. Eight save 210 or **0.21–0.84 ms**, equivalent to 420,000–1,680,000 cycles. Count the critical rank once.
- SSM state alone reads one slab per span and writes one per row, `4 H_v S² (B + M)` bytes, unchanged. At `H_v=32, S=128, B=4, M=16` this is 40 MiB/layer before clears and convolution. SG16, GRF128, WG1024 at S=128. Local memory is `4 × (914 × longest + 256) + 4` B per group, or 4,684 / 15,652 / 30,276 B at lengths 1 / 4 / 8. Test ragged `[8,1]` for occupancy loss.

**0-ULP candidate, state proof pending.** Compare all conv taps, every FP32 slab, gated norm, XeBit4 signs and transformed outputs, counters after completion, accepted indices and the next logits. Exercise permutations, duplicate spans, zero-position reuse beside a continuing slot, wrap, all acceptance lengths and cancellation. Preserve post-dot scaling and the reduction order. The [#7483 WY path](2026-12-12-xe2-competitor-deep-dive.md#chunked-wy-and-the-rounding-boundary) reassociates and drops low × low terms. Its reported 199/320 matching positions exclude it from Lossless. A 19-distinct-tap rolling front for 16 outputs versus 64 tap references is a separate proposal.

## 2. Keep BF16 router quarters in the producer

**Wire inside [the existing BF16 branch](../arcane/src/models/qwen4_graph.hpp#L7984-L8037).** The [#7484 comparison](2026-12-12-xe2-competitor-deep-dive.md#router-and-experts) credits tolewis/TensorFold `a834609124` for local K quarters. Its MLX 257th column and BF16 route rounding stay out. `router_quarters.hpp` accepts `N=256, K=2048, M=33…2048` with dispatch width `Md≥33`, non-wide, outside wide MTP and verify. Require BF16 weights, XMX prefill and ESIMD XMX enabled, valid pointers, in-order queue, 64 B alignment for weights, output and packed planes. Keep existing decode, verify, unsupported shapes and fallback. Count actual hits on the loaded weight format.

The [control dispatch](../arcane/include/kernels/dpas/xe2_gemv.hpp#L9969-L10015) runs [split, producer and reduce](../arcane/include/kernels/dpas/xe2_gemv.hpp#L5268-L5340), then route. Keep `launch_xmx_split_x<2>` with planes of `ceil(M/16) × 16 × K` BF16 values each. The [aligned control](../arcane/include/kernels/dpas/xe2_gemv.hpp#L4427-L4600) and M7 each use one 16 × 32 output tile per ESIMD item, 2 × 2 items per group and GRF128. Reset four 8 × 16 FP32 accumulators at each quarter, visit ascending K16 tiles, high then residual, and combine `((p0+p1)+p2)+p3`. Preserve the shared gate and Arcane's separate softmax, tie break and renormalized top eight.

- Per nonempty tile, `4 quarters × 32 K16 × 2 planes × 4 DPAS = 1,024` DPAS calls on either schedule. At M=1,024 this is 512 tiles and 524,288 calls. Three FP32 adds per logit remain. The nominal sum and current tiles together hold `2 × 512 × 4 = 4,096` B/item before operands. Inspect emitted spill, private and scratch fields.
- Pre-route submissions fall 3 → 2, or 4 → 3 including routing. Producer groups fall `16 ceil(M/32) → 4 ceil(M/32)`, 512 → 128 at M=1,024. The separate `M` WG256 reducers disappear. Partial storage was `4 × M × 256 × 4 = 4,096M` B. One write and read cost `8,192M` B. At M=1,024 that is 4 MiB storage and **8 MiB traffic**, equivalent to 16.384 µs or 32,768 cycles. A pooled allocation may remain at its prior high-water mark.
- If all 40 trunk calls qualify on that chunk, 40 launches and 320 MiB of logical traffic disappear per rank. Launch exposure alone is 0.04–0.16 ms. Recheck end-to-end cold TTFT, especially for the smallest shapes where shrinking the grid can lose.

**CPU schedule matched bitwise.** `test_router_quarters.cpp` uses scalar products on both sides, independent weight addressing, exact logit bytes, write counts, tail sentinels and [the CPU route](../arcane/include/kernels/norm_hc/xe2_ops.hpp#L34-L86). It exercises M=33/47/48/63/64/127/128/129/1,024, including all-tied and halfway rows. The two changed-count fields are deliberate negative controls. Pairwise reduction changed 119,696 logits and omitting the residual changed 2,304 halfway-row logits. Both shortcuts are lossy here. On device compare the actual DPAS result, IDs, weights, shared gate, combined output and continuation. Include M=32/33, 2,048 and rejection at 2,049, misalignment and verify bypass.

## 3. Replace only the long flat QSA fallback

**Wire after [fast selection](../arcane/include/kernels/attention/xe2_qsa_decode.hpp#L1275-L1291), before the [generic selector](../arcane/include/kernels/norm_hc/xe2_ops.hpp#L6052-L6149).** `long_qsa.hpp` credits SergiioB/xe-serve v0.9.0 (`5814df85da`) and tolewis/TensorFold #7350 (`a834609124`) for coarse-to-fine selection. The [sparse attention audit](2026-12-12-xe2-competitor-deep-dive.md#sparse-attention) distinguishes their key transforms, emission order and later split dispatch. M7 is a one-workgroup adaptation. The reported xe-serve 1M microbenchmark and TensorFold's four-to-one launch change earn no Arcane speed credit.

For row `r`, `n = floor((row_pos + r + 1)/4)`. Keep `B70_QSA_FAST` and `B70_QSA_TOPK_FAST` on. Require flat 1–2,048 rows, in-order queue, valid buffers, pool 4, top 512, **first** row above 32,768 blocks, last row within stride and end ≤1,048,576 tokens. The first long length is 131,076 (position 131,075). A 131,072-token row still uses registers. Mixed fast/long ranges fall through, and trees retain logical depth. [Rank-local scoring](../arcane/src/models/qwen4_graph.hpp#L6637-L6712) uses `row_pos=pos0+m_start`, scratch from row zero and output `top_rows` offset by `512 × m_start`. Leave the gather outside selection, 2,048 bytes per sparse row per consuming peer.

- One WG256/row, SG16, GRF128. Use 32-bit counts and `x > 0 ? bits(x) : 0`. Refine 11 + 10 + 10 bits. Count keys through the entire coarse cutoff bin. If ≤2,048 survive, scatter ordered key/ID pairs during scan three and count/emit from local memory. Otherwise rescan the full row twice. No truncation. Emit each qualifying block at `prior_greater + min(prior_equal, tie_budget)`. Earlier equal IDs win and all selected IDs are interleaved in ascending order for online softmax.
- Explicit barriers fall `1 + 8 × 3 = 25` → `3 × 3 + 1 = 10` before collective internals. Dynamic local storage rises 72 → `4 × (2048 + 2048 + 2048 + 32 + 3) = 24,716` B/group. The existing FP32 scorer, residual tail and 512 int32 stores remain. Signed float ordering, passing through NaN payloads, emitting winners before ties or switching to a BF16 scorer can change consumed results.
- Control reads `40n` bytes, compact `12n`, overflow `20n`. Savings are **70% / 50% of source score reads**, with zero launches removed. At 32,769 blocks the deltas are 917,532 / 655,380 B. At 262,144 they are 7 / 5 MiB, equivalent to 14.336 / 10.240 µs or 28,672 / 20,480 cycles per selector. For ragged chunks sum each row's actual `n` and path. The compact fraction of synthetic tests gives no production hit rate.
- **No allocation change in M7.** [The graph](../arcane/src/models/qwen4_graph.hpp#L4297-L4307) still reserves `4 × prefill_mb_cap × max_blocks` B/rank. At 1M and TP1, 1,024 × 262,145 scores cost 1,073,745,920 B. A separate 128-row tile would cost 134,218,240 B, saving **939,527,680 B**. For one full chunk that changes one score/select pair to eight, **+14 launches** (14–56 µs exposed). Advance Q, absolute position and output together. Retain all IDs and gather once.

**CPU ID oracle passed.** `test_long_qsa.cpp` compares a scalar schedule with a partial sort on score then lower ID, followed by ascending ID sort. It checked 140 rows × 512 IDs, subgroup seams, one-ULP neighbors, signed zeros, negatives, infinities, NaNs, stride poison and 2,047/2,048/2,049 survivors. Check actual device ordering, downstream attention bytes, all four tails, ties spanning subgroups, TP splits, mixed lengths and tree fallback before timing. At one row the single group may underfill the GPU.

## Proposed wire order and stop conditions

1. **Wave-17C first establishes valid controls.** Recheck [#228 delayed-rank and snapshot failure](../arcane/tests/test_p2p_mailbox_and_host_cache.py), S04 timing and S03 memory accounting. Reject wide commands and speculative lookahead that cross 2,051 visible tokens before mutation until [C15–16](2026-12-11-arcane-prioritized-backlog.md#L213-L214) prove per-slot sparse parity at 2,051/2,052/2,053. K01 starts at block **513**. GDN declining a batch merely restores its loop. The M7 long selector has no per-slot indexer.
2. **17C then screens independent changes.** First verify the `run_head` extraction with flags off. Extend [GDN](../arcane/tests/test_gdn_fused_gpu.cpp) for K02, then compare only the ring flag at fixed speculative depth. Screen router quarters alone on real BF16 prefill. Start the score allocation experiment separately against unchanged selection. No claims for unreachable shapes. If batch shape changes output, run the production GEMM census before endpoint localization.
3. **Wave-17D isolates long-row selection and integration.** Extend [QSA](../arcane/tests/test_qsa_decode_gpu.cpp) on fixed storage, then cross selector on/off with tiling on/off. Compare compact and overflow distributions, p95 TTFT and p99 decoder gaps under bounded prefill. Only then vary scheduler or draft depth. Keep command replay, cache reuse and mixed arrivals in separate runs.
4. **Require evidence before adoption.** Stop a candidate on any unexplained bit, state, ordering or continuation change. Screen one card first, then relevant TP ranks. Record dispatch counts, spills, waits, peak bytes and elapsed distributions. Move exact winners to preregistered matched ABBA with at least two fresh servers per arm, full 16-bit KV, unchanged target verification, unique cold prompts, no history or restores, pinned model/build/topology and prompt/output hashes. Report drift and failures. No default changes follow from these tests.
