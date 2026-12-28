# Windows Xe-LPG Desktop chat on the Core Ultra 7 265K

<!-- campaign-closeout -->

- models: Codex for implementation, measurement and review
- playbook: no-change(the existing exact-token and paired timing rules cover these tests)

## Question and identity

Which model is responsive in Arcane Desktop on this PC after it has loaded? Windows 11, Intel Graphics 8086:7d67, 64 compute units, driver 32.0.101.9261, oneAPI 2026.2.1. The lab base was `451c96d1d9` including Muse Wave 2AN and DeepSeek Wave 48. The separate Windows worker and Desktop were built locally. The primary app and prior Xe1 worker were left in place.

## Outcome

Use Gemma 4 E4B Q8_0 for quick text and Gemma 4 12B Q8_0 with its matching projector for images. The private Qwen4-35B-A3B UD-Q4_K_XL test worker is a promising option for short text conversations. Its load cost and limited history still matter. Do not infer longer context performance from these tests.

Desktop timings use the real WPF chat and worker pipe. Each run starts a new process. The four text turns share a loaded worker across two short conversations. The clock for a reply starts at Send. It stops at the first nonblank answer observed in the UI chat history, sampled about every 15 ms. This excludes hidden reasoning from the displayed answer and includes time spent waiting for it. It does not measure the monitor's paint time. OS file and compiler caches were not flushed. All replies use greedy generation and FP16 KV.

| Local worker | Load (s) | First text on fresh questions (s) | First text on follow-ups (s) | Answers |
| --- | ---: | ---: | ---: | --- |
| Gemma E4B, two Wave 2AN runs | 3.78–7.77 | 1.03–1.07 | 0.84–1.07 | 8/8 |
| Gemma 12B, Wave 2AN | 9.43 | 3.87 | 3.74–3.75 | 4/4 |
| Qwen4-35B, isolated Xe1 preview | 18.20 | 1.20–1.26 | 0.87–0.90 | 4/4 |

Qwen4 reused 39 and 38 prompt tokens on the two follow-ups. Its separate CPU-reference replay matched all seven no-thinking templates and 95/95 greedy IDs from 11 prompts, including EOS. Repeating the longest prompt restored all 101 tokens, taking 8.92 ms versus 2933.93 ms for its original prefill, with the same five output IDs. Normal follow-ups only reuse part of a conversation.

## Writing and Python

A second Desktop smoke run changed only the two conversations and the reply budget (128). Each model started once. The [receipt](../../data/2026-12-27-xe1-focused-chat.json) records exact prompts, outputs and timings. The two models wrote identical Python for stable deduplication. The inspected function matched the expected output for eight lists, including empty input, duplicates and Unicode. Both models remembered the three-item result and the cause of a shipping delay. Both added detail about Friday that the question left open. E4B said shipping and Qwen4 said delivery. Neither response is evidence of general accuracy.

| Model | Fresh load (s) | Customer note, first / done (s) | Python, first / done (s) | Python follow-up, first / done (s) |
| --- | ---: | ---: | ---: | ---: |
| E4B | 5.41 | 1.89 / 4.99 | 1.78 / 8.89 | 1.60 / 2.76 |
| Qwen4 | 9.52 | 2.18 / 4.67 | 1.73 / 6.66 | 1.25 / 2.17 |

The Qwen4 worker had just been used in the switch test. Load times varied between trials. This single pair of tasks illustrates responsiveness without establishing a general speed ranking.

## What worked

- Desktop `6c96923` remembers only image token counts through weak keys per local worker. Before the change the red image answered “Red” but the follow-up was reduced to 20 prompt tokens and “Bleu”. With the change the same 384×384 image yielded “Red” then “Rouge” in two builds. The follow-up had 125 prompt tokens. First visible answers on Wave 2AN took 11.37 and 13.20 s. Both red and blue also passed separately. Registering an image again after reset is required.
- The standard worker built and passed UTF-8 tokenizer startup without the development PATH, small Qwen2.5 and Qwen3 exact ID checks, 17 Muse dispatch checks, Muse arithmetic and the Desktop suite (744 checks). The image-aware follow-up and timing tests are in Desktop `144e769`. The initial handoff check was too strict for Qwen3-0.6B, which wrote the correct equation. The revised handoff test accepts that exact equation or the bare answer and verifies both processes exit. Desktop `3742888` sets thinking to Off only when the replacement worker supports that option. Explicit Off was rejected on Gemma, which requires Auto. The final packaged switch from a streaming Qwen4 answer to E4B returned 63.
- The isolated worker uses a private copy of the staged Xe1 graph. It reuses the engine, tokenizer and pipe with native no-thinking chat. The private CLI accepts the Desktop text command only, card 0, FP16 KV, temperature zero and the two named UD-Q4_K_XL shards. The context is capped at 512. The replay verifies both file hashes. All 48 selected GPU images compiled offline for arl-s without matrix operations. The whole executable still contains other kernels. The offline result only covers the selected set.
- The host prefix cache is active. Runtime allocation reported 24,294,183,536 bytes including 129,484,912 bytes of scratch and 10,485,760 bytes of FP16 KV. The 11.52 GB embedding shard remains mapped separately. The standard Xe-LPG worker still rejects Qwen4. The private worker rejected alternate models, cards, KV types, nonzero temperature, drafting, vision and extra slots.

## Earlier tuning and stopping point

The broad run stopped at the user's change of priority. It completed 109 control/candidate/candidate/control blocks (436 fresh processes, 4.88 measured hours). Greedy IDs matched throughout each completed block. The next block had only one control and was excluded. A sequence reference truncated at 192 IDs was rerun with a 320-token allowance, preserving the prefix and completing in 196 IDs. The 14 identical-control Muse checks covered 56 process launches. Median wall time was 45.37 s, including 4.74 s load and 19.77 s prompt processing, with 4.13 generated tokens/s. These are CLI measurements. Hidden model tokens can delay the first visible answer.

On Wave 2AM the two-row prompt tiles won both comparisons in four of four completed blocks. DFlash-2 at depth two won both comparisons in three of three blocks (median wall speedup 1.17×). Drafting remains a CLI-only test for Muse. For Qwen4, a pipelined 32 MiB staging buffer won both comparisons in three of three blocks against the serial 16 MiB control. Its median paired wall speedup was 1.035×. Its benefit is loading. Median decode was about 9.9 tokens/s on both sides. The preview uses this staging choice only in its scratch copy.

## What failed or remains uncertain

A 512-token limit is restrictive. Keep the preview separate until longer contexts, cache behavior and the full set of reachable device code are verified. The independent reference uses the pinned serial FP32 CPU path. The earlier stock CPU comparison differed on capitalization and remains recorded. No shared kernel, Linux target, G31 build flag, DeepSeek implementation or standard model admission changed for this experiment. No physical B70 was measured here. Preserve the B70 hardware gate for any future change to that path.

## Evidence and patches

[Raw timing rows, settings, image hashes and completed blocks](../../data/2026-12-27-xe1-focused-chat.json) accompany the [private worker patch](../../arcane/tests/qwen4_xe1_chat.patch) and [earlier controls](2026-12-27-optimization-closeout.md). In a Windows oneAPI and VS x64 shell, use a fresh staged Xe-LPG build with compile commands, an unused scratch path and the pinned first GGUF shard. Confirm that `ocloc` is on PATH.

```powershell
python -B arcane/tests/build_xe_lpg_qwen4_chat.py --build-dir $build --output-dir $scratch
python -B arcane/tests/check_xe_lpg_qwen4_chat.py "$scratch/arcane.exe" $firstShard
& "$desktop/build/Smoke.exe" --local-latency "$scratch/arcane.exe" $firstShard
& "$desktop/build/Smoke.exe" --local-handoff "$scratch/arcane.exe" $firstShard "$build/arcane.exe" $e4b
```

## When to revisit

Test longer chats against independent reference outputs before increasing the cap. For image chat, measure how much time is spent re-encoding versus prefill before considering any reuse of projector output. Keep image IDs scoped to the worker's registration lifetime.
