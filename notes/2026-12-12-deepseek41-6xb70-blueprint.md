# DeepSeek-V4.1-Flash-1017 on six Arc Pro B70s

**2026-12-12 · Arcane bring-up proposal · one text sequence, lossless, FP16 KV.** Keep the backbone on cards 0–5 and fetch only the requested Engram rows from NVMe. Start with the target alone. The byte counts and CPU checks below are verified. Placement, GPU gates and DSpark execution are planned.

## What is on disk

Read GGUF v3 headers under `/mnt/fast-ai/llm-models/DeepSeek-V4.1-Flash-1017-GGUF/`. The Unsloth `UD-IQ2_XXS/DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00001-of-00006.gguf` header has **96 KVs**, architecture `deepseek41`, and no tensors. Shards 1–6 contain **0 / 385 / 312 / 256 / 89 / 1** tensors, **1,043 unique** (`split.tensors.count=1043`). Each later shard has three split KVs. Dimensions below follow GGUF order, fastest first.

**279.834 GiB total = backbone 153.945 GiB (experts 146.107 GiB, MLA 4.718 GiB) + Engram Q5_K 125.889 GiB on NVMe.** Payload excludes headers and alignment.

| Tensor set | Count | Bytes |
|---|---:|---:|
| `blk.i.ffn_{gate,up,down}_exps.weight` | 120 | 156,881,387,520 |
| `blk.i.attn_{q_a,q_b,kv,output_a,output_b}.weight` | 200 | 5,066,405,888 |
| Other resident weights including shared experts, HC, indexers, Engram projections and I/O | 722 | 3,349,801,408 |
| Backbone subtotal | 1,042 | 165,297,594,816 |
| `per_layer_token_embd.weight` | 1 | 135,172,021,600 |
| Total | 1,043 | 300,469,616,416 |

[CPU oracle](../arcane/tests/test_deepseek41_engram_cpu.cpp) (`ondisk::check_shard1`, `ondisk::test_split_gguf`) passed **309,082 checks**, no skips, with `g++ -O2 -std=c++20 -Wall -Wextra -Werror`. Independently parsed all seven headers including the draft and summed descriptor sizes. Neither check reads weights. Graph references below are from `/home/steve/src/llama.cpp-dsv41-20261108` at `7d7f0287530b`, primarily `src/models/deepseek41.cpp`, `deepseek4.cpp` and `src/llama-kv-cache-dsv4.{h,cpp}`.

## Placement and expert exchange

Six 32 GiB cards give **192 GiB** nominal. EP=6 assigns rank `r` experts `[64r,64r+64)` in **every** one of 40 blocks, exactly 26,146,897,920 bytes per rank. Give each block one owner for everything else, including attention, router, shared expert and HC. This avoids splitting 64 query heads or eight output groups six ways. Mean weight load is 25.658 GiB per card.

| Card | Owned blocks | Extra weights | Weights GiB | Left GiB |
|---:|---|---|---:|---:|
| 0 | 0–7 | — | 25.862 | 6.138 |
| 1 | 8–13 | — | 25.399 | 6.601 |
| 2 | 14–19 | — | 25.519 | 6.481 |
| 3 | 20–27 | — | 25.706 | 6.294 |
| 4 | 28–31 | `token_embd.weight` → card 0 | 25.538 | 6.462 |
| 5 | 32–39 | `output_norm.weight`, `output.weight` | 25.920 | 6.080 |

These are sums at stored precision. Send the embedding once before replication. At each owner change pass four FP32 streams and four lagged pre-mix weights per token. Only source 20 needs remote cache mirrors. Budget their bytes below, then charge all padding, scratch, staging, repacks and runtime allocations against **live** free VRAM.

* **Routing.** Gate/up banks are `[5120,2304,384]`, down is `[2304,5120,384]`. The 120 banks comprise 45 IQ2_S, 33 IQ2_XXS, 20 IQ1_S, 15 IQ3_XXS, six IQ2_XS and one Q2_K. Slice dimension 2 by actual block bytes. Keep all 384 routes available. With FP32 `ffn_gate_inp.weight` logits, gating function 4 gives `s = sqrt(softplus(logits))`. Select six by `s + exp_probs_b.bias` (the embedding path uses `exp_probs_b_vl.bias`). Weight each by `(s_i / (sum_selected(s) + 1e-20)) * 1.5`. Both routed and single shared branches use `SiLU(min(gate,10)) * clamp(up,-10,10)` before down projection. See `src/llama-graph.cpp::build_moe_ffn` and `ggml/src/ggml-cpu/ops.cpp::ggml_compute_forward_swiglu_clamp_f32`.
* **Combine.** Dispatch the normalized 5,120-float input once per participating rank with token, slot, local expert and weight. Return one weighted down vector per slot. Fold slots 0 through 5 in order on the owner, add the shared expert once, then run HC post. Preserve multiple hits on one rank and empty ranks. For replicated consumers, broadcast the ordered sum to finish the all-reduce. Owner-only consumers need just the reduction. Rank-local pre-sums change rounding.
* **P2P transport.** Start with bounded double-buffered pageable host staging. Test Level Zero IPC peer reads for each directed edge, using per-context imports, producer-ready and reader-done fences before phase reuse. Use identical FP32 slot order on both paths. [TPAllReduce](../arcane/include/runtime/tp_allreduce.hpp) fixes `TP_MAX_RANKS=4` and specializes its trees. Implement EP6 separately. Log unsupported edges and use the staged path there. A device fault aborts the run.

## Engram at blocks 1 and 14

The CPU test pairs `engram::hash_token_llama` and `engram::hash_core` with `engram::RefState::forward` to check `llama_model_deepseek41::engram_hash`. Module `e=0,1` follows `deepseek41.ple.layers=[1,14]`. Map 129,280 raw IDs onto 99,092 compressed IDs via `deepseek41.engram.token_map`. Read current then three predecessors, newest first (`prev[3-s]` for shift `s=1..3`). At `pos-s < 0`, a missing cell, an image embedding or an out-of-map ID, the llama path marks DEAD (`-1`). Fill that shift and all older shifts with `token_map[2]=2`. Image positions get zero Engram contribution. Retain history through chunk boundaries and rewind it on rejection. EOS has no special cut, unlike Qwen4's `ple_compute_ngram_rows`.

~~~text
m = ple.layer_multipliers[4*e : 4*e+4]
rolling = uint64(t[0]) * m[0]
for o in 1..3
    rolling ^= uint64(t[o]) * m[o]
    for h in 0..7
        col = (o-1)*8 + h
        k = 24*e + col
        row[e,col] = int32(rolling % ple.head_vocab_sizes[k] + ple.head_offsets[k])
~~~

Validate eight odd multipliers with products below 2⁶³. The 48 moduli are successive primes starting at 16,000,057 (first prime ≥16,000,000) through 16,000,889. Offsets are exclusive prefix sums **across both modules**. `ple.ngram_size=4` and `ple.heads_per_ngram=8` give 24 rows per module across orders 2/3/4. Their ranges span 384,006,168 + 384,016,682 = 768,022,850 rows. The test's 12-position fixture yields `fnv1a=0ce23ef711e441be`.

* **I/O.** Shard 6 holds `[256,768022850]` Q5_K, type 13, one 176-byte block per row. Use checked 64-bit `shard_data_start + tensor.offset + 176*row` (here `192 + 0 + 176*row`). Own the file descriptor beyond loader lifetime. Hash both modules up front, deduplicate within the batch and issue concurrent `pread()` via [MappedFile::read_at](../arcane/include/runtime/platform.hpp) into final pageable staging slots. Retry EINTR and short reads. Fail on EOF. This is zero-copy only between the reader and the staging consumer. Buffered reads and host-to-device transfers still copy data. No table preload, pinning or full-table upload.
* **Overlap.** At most 48 × 176 = 8,448 requested bytes per text token before filesystem amplification. Prefetch block 1 during embedding and block 0. Overlap block 14 reads with earlier blocks. Use two bounded buffers, fence reuse, discard stale request generations and restore column order before dequantization. Measure wait at both consumers.
* **Injection.** Before attention HC, concatenate 24 dequantized rows and apply `blk.{1,14}.engram_kv.weight` (two Q6_K `[6144,25600]`) to obtain four keys then one shared value. With the corresponding F32 `engram_gate.weight [5120,4]`, compute per stream `d = sum(RMS(x) * RMS(key) * gate_weight) / sqrt(5120)`. Add `keep * sigmoid(sign(d) * sqrt(max(abs(d),1e-6))) * value` to that stream, with positive sign at zero (`build_engram`).

## One target block

**Single-pass Hyper-Connections (HC).** Replicate the embedding four times. For attention and FFN separately, `hc_{attn,ffn}_{fn,scale,base}.weight` have shapes `[20480,24]`, `[3]`, `[24]` respectively (240 tensors). `deepseek4.cpp::build_hc_mixes` computes `fn · (x_flat * r)` with `r = rsqrt(mean(x_flat²) + 1e-20)`. CPU `hc::hc_mixes` computes `(fn · x_flat) * r`. Pin the evaluation order when checking bits. Apply one scale per segment and a bias per element to the 4/4/16 outputs.

1. `pre = sigmoid(a) + ε`, `post = 2*sigmoid(b)`, HC ε = **1e-6**. Interpret the last 16 as `C[src,dst]`. Apply stable softmax over destinations, add ε elementwise, then divide each column by its sum plus ε. Repeat row then column normalization **19** more times, always dividing by sum plus ε. This is 20 iterations total.
2. In `deepseek41.cpp::graph::graph`, collapse as `Σ_s pre_prev[s]*x[s]` with the **previous sublayer's** pre vector, then apply the sublayer RMSNorm. First attention takes copy 0. FFN uses this block's attention pre. Next attention uses this block's FFN pre. Each sublayer uses its **own** post and C for `out[d] = post[d]*f + Σ_s C[s,d]*residual[s]`.
3. Collapse the last block with its FFN pre, apply output RMSNorm and project to 129,280 logits. There is no HC head. The 20,480-wide state collapses to 5,120.

**Attention.** In `build_attention41`, project Q through rank 1,280, RMSNorm, then 64 × 512 with no per-head Q norm. Project and RMS-normalize one 512-wide vector used as both K and V. Rotate the last 64 lanes. Ratio 0 uses RoPE base 10,000. Other ratios use 160,000 and YaRN (factor 16, original 65,536, β 32/1, magnitude cancelled by `models.h::dsv4_rope_attn_factor`). Attend with scale `1/sqrt(512)` and `attn_sinks.weight`. Undo RoPE on the result. Reshape `attn_output_a.weight [4096,8192]` into eight 4,096→1,024 groups, concatenate and apply `attn_output_b.weight [8192,5120]`.

| Trunk blocks | Ratio and cache | KV source | Lightning top-k source |
|---|---|---|---|
| 0–1 | 0, window only | — | — |
| 2–7 / 8–13 / 14–19 | 2, CSA | 2 / 8 / 14 | same as KV |
| 20–39 | 1, HCA | 20 | 20 / 24 / 28 / 32 / 36, four blocks each |

* **Compressed KV.** Every layer retains a causal 128-token raw window. Only four sources build non-overlapping groups. For ratio 2, pool `attn_compressor_kv` channelwise by softmax of `attn_compressor_gate` over the pair. Ratio 1 uses a single row with zero gate logits. Normalize with `attn_compressor_norm`. Apply `indexer.attn_k` then `indexer.k_norm` to this unrotated latent. Rotate latent and index key at the group's first position. Store K-only `[512 latent | 128 index K]` at full 16-bit precision. V4.1 has no separate LID compressor. The final three zero entries of the 43 ratios are outside the trunk.
* **Visibility.** Follow `llama_kv_cache_dsv4_context::comp_plan`. At position p persist FP32 KV/score state at `p % ratio`, commit on `(p+1) % ratio == 0` to row `p / ratio` with position `p+1-ratio`. Mask beyond `n_visible=floor((p+1)/ratio)` even if `n_kv` is padded. Snapshot before overwrites, restore before reads. Mirror only newly completed source-20 rows to cards 4 and 5, forward its candidate IDs and refill mirrors after restore.
* **Lightning / NSA selection.** Eight indexers project normalized rank-1,280 Q via `indexer.attn_q_b` to 32 × 128 and rotate its last 64 lanes per head. For each row score `Σ_h ReLU(q_h·k) * (indexer.proj(cur)_h / sqrt(32*128)) + mask`. At 20 also max-pool masked scores in blocks of eight, pad with −∞, add `1e30` to block `(n_visible-1)/8` when nonempty and keep up to 2,048 blocks. Sources 24/28/32/36 rescore inside that set. Each source takes up to 512 rows and shares IDs with its consumers. Gather in increasing row order, preserving visibility masks. Use one softmax over window plus selected latents with sinks. Check against dense masked attention, including no visible rows.

At context T the logical source payload is `1280*(3*ceil(T/2)+T)` bytes plus `2*1280*T` for mirrors. At the header limit of 1,048,576 this is 0.625 GiB per card 0–2 and 1.25 GiB per card 3–5. Raw windows add 5 MiB total before batch padding. This is a storage bound only. Tile scores and bound query chunks before attempting long contexts.

## Optional DSpark draft

`dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf` is a separate **dflash** v3 file, 57 KVs, 78 tensors, 7,976,914,240 file bytes and **7.424 GiB additional payload**. Its 42 F32, 25 Q8_0, nine MXFP4 expert banks and two BF16 tensors require mixed decoding. `deepseek41.cpp::build_arch_graph` rejects decoder MTP. Use Arcane's verification interface with a dedicated draft loader. The token lists and merges match. The chat templates differ. Render once with the target.

* Follow `src/models/dflash.cpp::graph_dsv41`. Concatenate HC means of target **inputs** to layers 37/38/39, apply `fc.weight [15360,5120]` and `enc.output_norm.weight`, then inject each stage's normalized, rotated KV into its ring. The three 5,120-wide stages use single-pass HC, ratios `[0,0,0]`, 128 routed experts, top three plus one shared. Borrow the target embedding and output projection. Place stages on cards 1/2/3, non-block draft tensors on 4 and shard each stage's experts 22/22/21/21/21/21. At the combined weight peak on card 5, `32 − 27.024 − 1.25 − 0.5 ≈ 3.226 GiB` remains for raw windows, scratch and overhead after the full-length mirror and proposed free margin.
* `dflash.block_size=5`, `sample_from_anchor=true`, `has_confidence_head=true`. Feed anchor plus four noise IDs 128799. Every query sees the anchor's 128 preceding positions and the entire block. Sample from slot 0 for up to **five** proposals (`common/speculative.cpp`). Add `W2 · W1[prev]` to each draft logit vector (`markov_w1.weight`, `markov_w2.weight`, both BF16 `[256,129280]`). Seed with the anchor and advance by draft argmax. `conf_proj.weight [5376,1]` scores the pre-norm collapse plus Markov vector. Confidence can shorten a proposal. Only the unchanged target accepts tokens.
* Verify anchor plus proposals in up to six causal rows. Commit the anchor and matching prefix. Emit the accepted proposals and the target correction or bonus subject to stop/context limits. Restore raw ring overwrites, compressed visibility, compressor state, mirrors, Engram history, taps, draft rings and sampler state to that prefix. Rewinding a position counter alone loses state.

## Bring-up gates

Paths below are relative to `arcane/` unless indicated. New headers are proposals. [MlaMoeGraph](../arcane/src/models/mla_moe_graph.hpp) provides allocation, expert slicing and verification patterns. Its absorbed 512+64 KV, TP 1/2/4 and residual reducer are incompatible with this graph.

| Wave | Implementation | Required evidence before advancing |
|---|---|---|
| **Wave-17F** | In `include/loaders/gguf.hpp` retain the large token map and float clamp arrays currently skipped by `read_or_skip_array`. Validate all splits. Add `src/models/deepseek41_engram.hpp` and `include/kernels/norm_hc/xe2_dsv41_hc.hpp`. | Repeat CPU checks with no `SKIPPED`. Match all row IDs across chunk, DEAD and rollback fixtures. Compare first/last and sampled Q5_K rows against independent reads and dequantization. Test actual 5,120-wide HC on one card against the CPU bounds, then require 0 ULP against fixed-order FP32 controls. |
| **Wave-17G** | Add `src/models/deepseek41_graph.hpp`, `include/kernels/attention/xe2_dsv41.hpp`, `include/kernels/moe/xe2_dsv41.hpp` and `include/runtime/dsv41_ep.hpp`. Wire the target factory in `src/models/model_factories.hpp`, `src/models/mla_moe_tu.cpp` and `src/engine.hpp`. | Screen all seven observed gate/up/down type combinations and every projection shape on one card. Check layer traces, routes, IDs, masks and all five owner handoffs. Compare staged EP6 with P2P at 0 ULP, including six hits on one card. Require exact greedy tokens against the same-weight target across chunk splits, window wrap, pair boundaries and 512/16,384-row selection thresholds. |
| **Wave-17H** | Add MXFP4 sizing (32 values/17 bytes) to `include/loaders/gguf.hpp`, draft kernels and `src/models/deepseek41_dspark.hpp`. Route an explicit sidecar via `tools/b70_engine.cpp` and `src/engine.hpp`. Keep draft off by default. | Verify each draft stage, all acceptance lengths 0–5, EOS, rollback across ring wrap and next-step state against target-only replay. Require identical output IDs and committed state. Measure cold prefill, decode, acceptance, NVMe wait and peak memory on at least two fresh launches per arm. No speed claim from diagnostics. |

**Every wave.** Preserve the seven translation units in [CMakeLists.txt](../arcane/CMakeLists.txt) and [scripts/build.sh](../arcane/scripts/build.sh), with `-fsycl-device-code-split=per_source`. Only `mla_moe_tu.cpp` includes the new graph and instantiates its kernels. Keep the factory declaration host-only. Verify that touching a private kernel header rebuilds only `mla_moe_tu.o` before relinking. Run `python3 tools/analyze_arcane_tu_coupling.py --check` from the repo root, rebuild G31 and inspect every zebin's `.ze_info` for **zero register spills**. Recheck existing MLA lanes.

On the [15 GiB host](../archive/own-xpu-runtime-legacy/notes/2026-11-09-dsv41-device-load-host-memory.md), use one `DeviceContext` per physical card. Preflight all six BDFs and free bytes before loading. Recheck staged allocations with at least 512 MiB free per card after the full plan. Require zero host spill or eviction and zero new GPU faults. Track `MemAvailable`, device residency and the kernel journal. On a fault, reset, timeout or coredump, stop launches, preserve evidence and follow the [bounded health probe](../docs/local-ops.md). Drain queues and release cards after testing.
