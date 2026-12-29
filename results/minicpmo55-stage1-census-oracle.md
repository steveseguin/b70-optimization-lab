# MiniCPM-o 5.5 Stage 1 — Download, Tensor Census & Pinned `llama.cpp-omni` Oracle

- **Date:** 2026-12-29 (UTC)
- **Models:** `models: opus=W73D2 kimi=W75M1 astra=W74 carbon=W75M1`
- **Playbook:** `playbook: no-change(MiniCPM-o 5.5 Stage 1 download, header-only census, and external llama.cpp-omni SYCL oracle)`
- **License / Source:** Apache-2.0 (`openbmb/MiniCPM-o-5_5-gguf` + `openbmb/MiniCPM-o-5_5` configs)
- **Oracle:** `OpenBMB/llama.cpp-omni` @ `0f7114f0cbe46ae487f6befe2ccd38afaff20ff2` (SYCL on Card 4 `0000:a3:00.0`, `PRE_FAULTS=0 POST_FAULTS=0 DIFF=0`)

## 1. Verified 10-GGUF Bundle (`24,663,487,616` B = `22.9697 GiB`)

| File | Bytes | GiB | LFS SHA-256 |
| --- | ---: | ---: | --- |
| `MiniCPM-o-5_5-Q4_K_M.gguf` | `21166323776` | 19.7127 | `20988ab7be8e2236c7d6fd3eed3647bb2ff240d09a8c02a3c0e94f63d194389b` |
| `vision/MiniCPM-o-5_5-vision-F16.gguf` | `1106898496` | 1.0309 | `f7db92342114362372ad502159ff1ed2f457c04d2de0145a48ad57bfed8c7d6b` |
| `audio/MiniCPM-o-5_5-audio-F16.gguf` | `630791392` | 0.5875 | `b7e0f0c105a0acfd4da33c858c50e69a2bb57f68f81d8fdf89f26cd386f45cef` |
| `tts/MiniCPM-o-5_5-tts-F16.gguf` | `837197888` | 0.7797 | `124ecc2d496e5cd44a694bb47db9fbc2247d73be987e77ce979591f9be03f521` |
| `tts/MiniCPM-o-5_5-projector-F16.gguf` | `4331808` | 0.0040 | `3e60e7ecb957016c24c502f23358af95127116e6010445439ef063176f7353fd` |
| `token2wav-gguf/encoder.gguf` | `151338848` | 0.1409 | `b8184d7a78d5bc40ae88aee946fdec898f4dd07f10fc966258dc951dc5db93b8` |
| `token2wav-gguf/flow_matching.gguf` | `458250144` | 0.4268 | `f8d710a1bd986f2a4e8e826df42580f10b7f700150a653c4f6534d0bb8b00ad7` |
| `token2wav-gguf/flow_extra.gguf` | `13663232` | 0.0127 | `df73ff4e43f7b1f96b8ffcf546c5d0fc49fa177c3d9f6d5c4b9acfe9e61c4905` |
| `token2wav-gguf/causal_hift.gguf` | `83079104` | 0.0774 | `9bbba4ea8d102c6c31d20d889c054c3845eb99c5180959acd8b5f234a8415a73` |
| `token2wav-gguf/prompt_cache.gguf` | `211612928` | 0.1971 | `419aeed1da6d65e37453b93e3f71637176ac3fc04900f59151b8dd0aa6ed3486` |

`/mnt/fast-ai` remaining free space after download: `109 GiB` (no `BF16` or `Q8_0` downloaded).

## 2. Tensor & Tokenizer Census Summary

- **Thinker (`MiniCPM-o-5_5-Q4_K_M.gguf`):** GGUF v3, `general.architecture="qwen35moe"`, `733` tensors (`F32=301`, `Q4_K=371`, `Q6_K=61`), **`0` unrecognized LLM tensors**, **no embedded MTP tensors**.
- **Shape / Layout:** `40` layers (`30` GDN `linear_attention` + `10` gated `full_attention` at interval 4), `hidden=2048`, `head_dim=256`, `16` Q / `2` KV heads, `256` experts (`top-8`, `moe_ff=512`, `shexp_ff=512`), `rope_dim=64`, `rope_theta=1e7`, `mrope_section=[11,11,10]`.
- **Embeddings / Head:** `token_embd.weight` `Q4_K [2048, 248168]`, **untied `output.weight` `Q6_K [2048, 248168]`**.
- **Tokenizer / Chat Template:** `model=gpt2`, `pre=qwen35`, `chat_template.jinja` byte-identical to GGUF (`7,643` B). Key IDs: `<|im_start|>=248045` (BOS, NOT prepended by template), `<|im_end|>=248046` (EOS), `<|endoftext|>=248044` (PAD), `<think>=248068`, `</think>=248069`, `<|tts_bos|>=248100`, `<|tts_eos|>=248101`.
- **Stage 2 diff vs `Qwen35Graph` (Carbon Pro read-only scout):** almost drop-in! Only 3 tiny additions needed before baseline: (1) `output.weight` shape assertion guard, (2) optional post-`output_norm` hidden-state tap hook on `ModelGraphBase` / `Qwen35Graph` (matching `llama_get_embeddings_ith` for Stage 4B TTS), and (3) fine-grained `B70_PROF=1` GDN/MoE spans. Note `n_embd <= 2048` disables `MOE_DENSE_DPAS` and `MOE_KQUANT_DPAS` by default (`qwen35_graph.hpp:375-378`) — prime Stage 3 A/B levers. Multi-turn `<think>\n\n</think>\n\n` assistant-history wrapper differs on `pre=qwen35` (check in Stage 2).
- **Auxiliary Omni GGUFs:** `vision-F16` (`arch=clip`, 27L, `insert_layer_id=6` window merger, 14px patches), `audio-F16` (`arch=whisper`, 24L, `d=1024`, `audio_pool_step=5`), `tts-F16` (`arch=llama`, 20L, `d=768`), `projector-F16` (`arch=minicpmo-projector`), plus 5 `token2wav` F32 GGUFs (`upsample_encoder_v2`, `flow_matching`, `flow_extra`, `causal_hift`, `t2w_prompt_cache`).

## 3. Frozen `OpenBMB/llama.cpp-omni` (`0f7114f0`) Reference Oracle (Card 4 `0000:a3:00.0`)

- **SYCL memory footprint (`n_ctx=8192, kv=f16, flash_attn=off`):** `19,902.66 MiB` weights + `62.81 MiB` GDN recurrent state + `492.70 MiB` compute buffer (`272.65 MiB` CPU mapped).
- **Host RAM (`mmap=true`):** `peak_rss_kb=13,445,492` (`12.82 GiB`), `swap_delta=+2.18 GiB` — confirming why Arcane's `16 MiB`-staged streaming loader is preferred on this `15 GiB` RAM host.
- **Oracle fixtures:** `/mnt/fast-ai/ext/mco55-oracle-0f7114f0/fixtures/` (`oracle_summary.json` SHA-256 `7e35119ac92ef1deb7fa8409c5af6689fadf1483a5af35ea583895807d7dfa8a` + 8 `*.logits.f32` + 8 `*.emb.f32`).

| Case | Prompt tok | Gen tok | Prefill ms | Decode ms | Decode tok/s | Top-1 (logit) | `emb_l2` |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `code_nothink` | 31 | 64 | 5683.93 | 1154.86 | 54.55 | `71093` (24.2191) | 100.1049 |
| `math_nothink` | 35 | 64 | 235.40 | 783.19 | 80.44 | `1206` (25.4194) | 113.6705 |
| `prose_nothink` | 24 | 64 | 151.57 | 784.30 | 80.33 | `32` (27.9594) | 107.9024 |
| `code_think` | 23 | 64 | 142.57 | 777.07 | 81.07 | `1596` (26.7200) | 115.2442 |
| `math_think` | 28 | 64 | 157.12 | 776.94 | 81.09 | `1596` (27.3386) | 110.8818 |
| `prose_think` | 22 | 64 | 145.47 | 780.59 | 80.71 | `5170` (22.0088) | 102.6357 |
| `multiturn_t1` | 31 | 32 | 176.29 | 382.82 | 80.98 | `2064` (21.9501) | 118.5382 |
| `multiturn_t2` | 31 | 48 | 169.53 | 579.53 | 81.10 | `7525` (23.8253) | 105.5329 |

*All 8 cases verified coherent (`code_nothink` `is_prime`, `math_nothink` `3x+7=22`, `math_think` Fermat's Little Theorem, `multiturn_t2` recalls `42 * 2 = 84` and `Ottawa` across live GDN+KV state). Note: `multiturn_t1` emits `<|im_end|>` early and continues to 32 tokens — Stage 2 replays exact `t1.gen_ids` for state transition parity.*

Machine-readable receipt: [`results/minicpmo55-stage1-census-oracle.json`](minicpmo55-stage1-census-oracle.json).
