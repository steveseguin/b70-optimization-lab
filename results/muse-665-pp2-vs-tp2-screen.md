# Muse Glimmer 1.5 Layer-Pipeline PP2 vs Arcane TP2 Stage 1 Screen (#665)

Read-only analytical and Arcane-source topology screen comparing 2-stage layer-pipeline parallelism (`PP=2`) against Arcane's existing 2-card tensor parallelism (`TP=2`) for Muse Glimmer 1.5 30B on Intel Arc Pro B70 (`BMG-G31`).

> [!NOTE]
> This is a **Stage 1 analytical decision memo only**. Zero production kernels or model graphs were modified, and no new hardware benchmark runs are claimed.

## 1. Audited Arcane Muse Glimmer 1.5 Geometry & Actual TP2 Implementation

Audited directly from `arcane/src/models/muse_glimmer_graph.hpp` and `arcane/include/runtime/tp_allreduce.hpp`:
- **Model geometry (`muse_glimmer_graph.hpp:337-342`):** `n_layers = 52` (**39 SWA** with `swa_window = 2,048` + **13 Global Full-Attention NoPE**), `n_embd = E = 6,656`, `n_ff = 19,968`, `n_heads = 32`, `n_kv_heads = 2`, `head_dim = 128` (`Q = 4,096`, `KV = 256`), `vocab_size = 202,048`.
- **Two active TP2 communication paths in Arcane:**
  1. **Megatron TP2 (`tp_megatron_active()`, `L1234-1236`, `L3040-3098`, `L5461-5464`, `L5588-5591`, Balanced/Speed with VNNI-packed `wo_kshard`/`down_kshard`):** **2 `allreduce_sum` collectives per layer** (`104` total across 52 layers), reducing `M × 6,656` elements (`26.00 KiB/tok` in FP32, or `13.00 KiB/tok` in BF16 when `B70_MUSE_TP_BF16` is active).
  2. **Lossless / non-Megatron Row-Gather TP2 (`gather_->gather`, `L5465-5469`, `L5592-5595`):** **4 `gather` collectives per layer** (`208` total across 52 layers: `q_columns_` `4,096` + `out_columns_` `6,656` + `ff_columns_` `19,968` + `out_columns_` `6,656` = `37,376` floats = `146.00 KiB/tok` FP32 per layer).
- **Direct P2P transport (`tp_allreduce.hpp:5-14`):** `B70_TP_P2P=1` (default on) uses Level Zero IPC peer-read with a single barrier and exact 0-ULP IEEE-754 `p0[i] + p1[i]` reduction; `B70_MUSE_HEAD_SPLIT=1` (`muse_glimmer_graph.hpp:3016`) already splits the `202,048 × 6,656` LM head across TP ranks.

## 2. Exchange Volume, Synchronization Count & Pipeline Bubble Comparison

Compare 2-stage `PP=2` (`L0..25` on Card 0, `L26..51` on Card 1; **1 FP32 activation boundary transfer** of `M × 6,656 × 4 B = 26.00 KiB/tok`) against Arcane's TP2 paths:

| Metric | PP2 (52-Layer Split `26 + 26`, FP32 Boundary) | Arcane Megatron TP2 (`2 AR/layer`, FP32 / BF16) | Arcane Lossless Row-Gather TP2 (`4 gathers/layer`, FP32) |
| --- | ---: | ---: | ---: |
| Cross-card syncs per forward chunk | **1** | 104 | 208 |
| Exchange bytes @ `M=1` (decode) | **26.00 KiB** | 2.64 MiB / 1.32 MiB | 7.41 MiB |
| Exchange bytes @ `P=4,096` (prefill) | **104.00 MiB** | 10.56 GiB / 5.28 GiB | 29.66 GiB |
| Exchange bytes @ `P=16,384` (prefill) | **416.00 MiB** | 42.25 GiB / 21.125 GiB | 118.63 GiB |
| Decode (`M=1`) weight-BW parallelism | **1× (strictly serial — 50% idle)** | **~2× parallel GDDR6 read** | **~2× parallel GDDR6 read** |
| KV cache per card (`2` KV heads total) | Half layers (`26` layers × `2` heads) = **50%** | All layers (`52` layers × `1` head) = **50%** | All layers (`52` layers × `1` head) = **50%** |
| DFlash-2 tap & vision placement | Vision on Stage 0; LM head + DF2 on Stage 1 (cross-stage tap complexity) | `B70_MUSE_HEAD_SPLIT=1`; vision/DF2 on rank 0 (mitigated by `#655`/`#671`) | Same as Megatron TP2 |

### Micro-Batch Pipeline Bubble Formula (`P = 2` Stages)

For `P = 2` equal-work stages and `M_micro` causal micro-batches (`chunk = 256` tokens), the theoretical pipeline bubble fraction is `(P - 1) / (M_micro + P - 1) = 1 / (M_micro + 1)`:

| Workload (`chunk = 256`) | Micro-Batches `M_micro` | Ideal Fill/Drain Bubble `1 / (M_micro + 1)` | Ideal Upper-Bound Speedup vs 1× Card | Practical Caveat |
| --- | ---: | ---: | ---: | --- |
| Decode `M=1` or DFlash-2 verify (`M<=16`) | `1` | **50.0%** | **<= 1.00× (regression)** | Serialized across 2 cards + 1 cross-card hop; loses TP2's ~1.6–1.8× decode BW scaling |
| Short prompt `P=512` | `2` | **33.3%** | `<= 1.33×` | Severe bubble + stage imbalance |
| Medium prompt `P=2,048` | `8` | **11.1%** | `<= 1.78×` | Causal global-attention `O(t^2)` skew across micro-batches degrades balance |
| Long prompt `P=4,096` | `16` | **5.88%** | `<= 1.88×` | Still trails overlapped TP2 once TP2 hides exchange latency |
| Very long prompt `P=16,384` | `64` | **1.54%** | `<= 1.97×` | High causal-attention skew across the 13 global layers; `2× independent TP1 replicas` beats PP2 for multi-request throughput |

## 3. External Comparator & Dec 26 Reversal (`xe-serve #493` vs `#502`)

External Muse Glimmer 1.5 EXL3 4bpw / INT8-prefill receipts on `2× Arc Pro B70` (different weight format & INT8 wire — NOT directly comparable to Arcane GGUF or FP32 lossless equivalence, but decisive on the topology question):

| Comparator Receipt | Prompt Length | `1× B70` (tok/s) | `TP2` (tok/s) | `PP2` (tok/s) | Winner |
| --- | ---: | ---: | ---: | ---: | --- |
| Dec 25 (`xe-serve #493`, `0950f1b2`, un-overlapped TP2) | `P4,605` | 2,946.7 | 3,909.7 | 4,151.0 | PP2 (`+6.2%`) |
| Dec 25 (`xe-serve #493`, `0950f1b2`, un-overlapped TP2) | `P17,889` | 2,858.4 | 3,909.4 | 4,793.2 | PP2 (`+22.6%`) |
| **Dec 26 reversal (`xe-serve #502`, `a7a22804`, overlapped TP2)** | **`P4,757`** | **3,409.8** | **5,808.7** | **4,548.1** | **Improved TP2 (`+27.7%` vs PP2!)** |
| **Dec 26 reversal (`xe-serve #502`, `a7a22804`, overlapped TP2)** | **`P15,029`** | — | **5,494.3** | **5,127.2** | **Improved TP2 (`+7.2%` vs PP2!)** |

**Key architectural lesson:** PP2's Dec 25 advantage was an artifact of un-overlapped TP2 communication and GRF-mode transitions. Once TP2 overlapped early norm/unpack compute with late BCS peer copies and reduced GRF transitions (`xe-serve #502`), **improved TP2 beat PP2 at BOTH medium (`+27.7%`) and long (`+7.2%`) prompts** while ALSO keeping full 2-card bandwidth scaling on decode!

## 4. Honest GO / NO-GO Decision

| Criterion | Verdict | Rationale |
| --- | --- | --- |
| Implement `PP=2` in Arcane for speed | **NO-GO / DEFER** | Reversed externally by overlapped TP2 (`+27.7%` at `P4.7K`, `+7.2%` at `P15K`), inflicts a `50%` bubble / serial decode regression at `M=1` and DFlash-2 verify (`M<=16`), adds cross-stage DFlash-2 tap complexity, and provides zero KV capacity advantage over TP2 (`50%`/card in both). |
| Multi-request long-prefill concurrency on 2× B70 | **PREFER 2× TP1 REPLICAS** | Two independent TP1 replicas pay `0%` bubble and `0` cross-card bytes per request when batch/concurrency >= 2. |
| Single-request 2× B70 speed priority | **PRIORITIZE TP2 OVERLAP (`#593`, `#653`) & CORE PREFILL KERNELS** | Overlap row-lane TP exchanges (`#593`), bounded L2 prefetch during exchange windows (`#653`), and Arcane's `FA2-128 exact` / Megatron prefill improvements without sacrificing decode throughput. Revisit PP2 only if a future measured Arcane critical-path or non-P2P capacity profile proves a gap that improved TP2 cannot close. |
