# Arcane v2.12 on one B70 · Inkling-2-Mini and Muse-Glimmer-1.5

Both models recovered the defect on the cold turn and recalled it on T3. The four follow-ups reused **98.92–99.33%** of their prompt tokens. All six streams returned HTTP 200, finished with `stop` and reached `[DONE]`. This tests prefix reuse in one conversation per model. It establishes neither release speed nor exact output parity.

2027-01-01T22:26:11.392909+00:00 · steve-TURIND8-2L2T · Intel Arc Pro B70 32 GiB · card 0 · `0000:03:00.0` · [JSON receipt](arcane-v212-inkling-muse-1xb70-turind8.json)

- models: Inkling-2-Mini UD-IQ4_XS with Q8_0 DFlash-2 draft, then Muse-Glimmer-1.5 30B INT4 Q4_K with Q4_K DFlash draft
- playbook: no-change(existing cache and streaming diagnostics, no new optimization or hardware limit)

## Three turns per model

Both ran sequentially in balanced mode with a 32,768-token context, temperature 0, thinking disabled and a 256-token output cap. Inkling used FP16 KV, explicit depth 7 and 1,536 MiB each for host cache and snapshots. Muse used **compressed Q8_0 KV**, a 4,096 MiB host cache and native depth 15 without a depth override. Both health responses reported `dflash2`.

| Turn | Prompt | Cached | Reuse | Output | TTFT (s) | Wall (s) | VRAM (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Inkling T1 | 8986 | 0 | 0.0% | 201 | 7.6576 | 7.8000 | 20.448 |
| Inkling T2 | 9084 | 8986 | 98.92% | 111 | 0.7239 | 0.8940 | 20.448 |
| Inkling T3 | 9148 | 9084 | 99.3% | 210 | 1.4976 | 1.6703 | 20.463 |
| Muse T1 | 8984 | 0 | 0.0% | 132 | 4.9896 | 5.0629 | 16.332 |
| Muse T2 | 9076 | 8984 | 98.99% | 101 | 0.5427 | 0.6162 | 16.332 |
| Muse T3 | 9137 | 9076 | 99.33% | 77 | 0.4605 | 0.5657 | 16.332 |

Inkling restored 8,986 and 9,084 positions from snapshots. Muse restored 8,984 and 9,076 from its host cache. The T1-to-follow-up TTFT ratios were 10.58× and 5.11× for Inkling, 9.19× and 10.84× for Muse. Each turn asked a different question.

The harness checked for both the defect ID and symbol on T1 and either on T3. Both T3 previews contain `ERR-32K-7419-ORBIT` and `evict_oldest_slot_32k`. T2 returned code without an execution test. The JSON `ok` flags measure stream completion.

## Why the stream rates look high

DFlash-2 can deliver several verified tokens together. Inkling T1 logged 42 checks plus two plain steps for 201 output tokens. Muse T1 logged 11 steps for 132 tokens. The server prediction interval exceeded the time left after first visible text on every turn. Some prediction work therefore preceded that text. The trace cannot identify where any buffering occurred.

Rates are in tokens/s. SSE and server rates are copied directly. The last two columns use the recorded times and round to two decimals.

| Turn | SSE `decode_tps` | Server `timings.predicted_per_second` | Prediction (ms) | Implied text span (ms) | Wall − TTFT (ms) | After TTFT | Whole turn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Inkling T1 | 1688.7 | 206.6108 | 972.8436 | 118.434 | 142.4 | 1411.52 | 25.77 |
| Inkling T2 | 647.0 | 212.9882 | 521.1557 | 170.015 | 170.1 | 652.56 | 124.16 |
| Inkling T3 | 1407.51 | 158.2394 | 1327.1031 | 148.489 | 172.7 | 1215.98 | 125.73 |
| Muse T1 | 1787.1 | 335.3286 | 393.6438 | 73.303 | 73.3 | 1800.82 | 26.07 |
| Muse T2 | 1359.88 | 250.6534 | 402.9468 | 73.536 | 73.5 | 1374.15 | 163.91 |
| Muse T3 | 722.54 | 212.9944 | 361.5118 | 105.184 | 105.2 | 731.94 | 136.11 |

- **SSE** measures `(ct − 1) / (last − first)` between the first and last events carrying content or reasoning. Here `ct` counts completion tokens. The spans above are inferred from rounded rates because event timestamps were not saved. All exceed the runner’s 50 ms fallback threshold.
- **Server** uses the prediction interval, approximately `1000 × predicted_n / predicted_ms`. The raw fields round independently.
- **After TTFT** uses `ct / (wall_s − ttft_s)`. It counts the first token and includes any time from the last text to stream completion. On Inkling T1 the text span was about 118.4 ms within 142.4 ms after first text. That explains much of the gap between 1688.7 and 1411.52.
- **Whole turn** uses `ct / wall_s`, including prompt processing. Muse T1 delivered a short 1787.1 tokens/s burst while the server reported 335.3286 tokens/s and the full request averaged 26.07 tokens/s. The burst cannot establish sustained generation speed.

## v2.11 context

The [Inkling baseline](arcane-v211-desktop-presets-1xb70-turind8.json) uses `part2_inkling2_mini_hc1536_snap1536.openai_24k_3turn`. Its cold prompt was about 25K tokens versus 9K here. The [Muse baseline](arcane-v211-muse-glimmer-64k-1xb70-turind8.json) uses `openai_60k_3turn` with **56,797 versus 8,984** cold prompt tokens and 65,536 versus 32,768 context capacity. The older follow-ups tested AST work and tool calling. These workload differences prevent attributing latency changes to the release.

| Turn | v2.11 prompt | v2.12 prompt | v2.11 reuse | v2.12 reuse | v2.11 TTFT (ms) | v2.12 TTFT (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Inkling T1 | 25,453 | 8,986 | 0.0% | 0.0% | 21220.22 | 7657.6000 |
| Inkling T2 | 25,601 | 9,084 | 99.42% | 98.92% | 1537.27 | 723.9000 |
| Inkling T3 | 25,937 | 9,148 | 98.7% | 99.3% | 1208.14 | 1497.6000 |
| Muse T1 | 56,797 | 8,984 | 0.0% | 0.0% | 34494.79 | 4989.6000 |
| Muse T2 | 56,943 | 9,076 | 99.74% | 98.99% | 620.75 | 542.7000 |
| Muse T3 | 57,208 | 9,137 | 99.54% | 99.33% | 718.8 | 460.5000 |

## Release and runtime isolation

- Release commit `d502c7272d6becd2882fe5ecfbc081457f0dcccb`
- Server commit `98db822a3a95296b612c26a25dbeba20b263de70`
- `arcane-v2.12-universal-bmg_g31-ubuntu2404-x86_64.tar.gz` SHA-256 `9ae5d718db43b1794b8182b1e1537cabf2fc93870f3a6dfb84d8505cd9499795`
- `bin/arcane` SHA-256 `2b5f617c154cc520025471d692ed1dbd584de324c8814cae9b8d2f770879f63b`
- RUNPATH `[$ORIGIN/../lib]`. Direct `env -i` execution without `LD_LIBRARY_PATH` returned `Arcane v2.12-universal` for `--version`. The `ldd` check found 0 missing and 0 oneAPI dependencies.

Both `python3 -I -B universal_server.py` parents received a clean `env -i` equivalent with **no LD_LIBRARY_PATH**. The server added `LD_LIBRARY_PATH=<PKG>/lib` for each engine child. Process environment readings confirm the distinction.

| Model | Load (s) | Ready VRAM (GiB) | Ready engine RSS (MiB) | Part elapsed (s) | SIGTERM to exit (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Inkling | 56.05 | 20.031 | 296.2 | 69.02 | 0.564 |
| Muse | 7.54 | 16.21 | 159.0 | 16.48 | 0.664 |

Total process time was 87.69 s. Both servers exited with code 0, released their ports and left no orphans. The journal fault delta was 0. Independent dmesg data was unavailable (`dmesg_fault_delta: null`).
