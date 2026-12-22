# inkling-564 · balanced · ABBA

TTFT ≤ 30000 ms and mean ITL ≤ 100 ms. Rates use burst wall time. Prefill excludes reported cached tokens.
Cards 0, replicas 1, context 8192. TOTAL_NEW_GPU_FAULTS=0.

Model `/mnt/fast-ai/llm-models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ4_XS.gguf` (15733755232 bytes). Binary SHA-256 `6f1e5a5575bfa600c57b3424ce0f96ed57f8749041fbb7a459f302d33149617f`. Kernel 7.0.0-38-generic.

## B70_INK_WIDE_KV_Q4 · 32 slots · ~2048 · independent · ABBA

|Arm|Requested → effective KV|Correct (Wilson 95%)|Correct/min SLO|TTFT p50/p95 ms|ITL p50/p95 ms|Output tok/s|Prefill tok/s|Peak GiB by card|
|---|---|---|---|---|---|---|---|---|
|A|q8_0 → q8_0|27/64 (30.9%–54.4%)|0.00|32285.45/33842.87|46.94/65.90|120.64|1411.73|{'0': 25.125282287597656}|
|B|q8_0 → q4|26/64 (29.5%–52.9%)|0.00|32258.87/33692.29|44.63/56.71|122.76|1424.02|{'0': 22.119491577148438}|

|Family|Both pass|A only|B only|Both fail|McNemar p|
|---|---|---|---|---|---|
|all|24|3|2|35|1|
|json|0|0|0|16|1|
|code|1|2|1|12|1|
|retrieval|16|0|0|0|1|
|exact|7|1|1|7|1|
|ring_replay|0|0|0|6|1|

- json A 0/16 (0.0%–19.4%), errors {'json_parse': 16}
- json B 0/16 (0.0%–19.4%), errors {'json_parse': 16}
- code A 3/16 (6.6%–43.0%), errors {'code_format': 13}
- code B 2/16 (3.5%–36.0%), errors {'code_format': 14}
- retrieval A 16/16 (80.6%–100.0%), errors {}
- retrieval B 16/16 (80.6%–100.0%), errors {}
- exact A 8/16 (28.0%–72.0%), errors {'wrong_answer': 8}
- exact B 8/16 (28.0%–72.0%), errors {'wrong_answer': 8}
- ring_replay A 0/6 (0.0%–39.0%), errors {'wrong_answer': 6}
- ring_replay B 0/6 (0.0%–39.0%), errors {'wrong_answer': 6}
- SKIPPED process-local snapshots, no #563 CPU gate supplied
- A card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`
- B card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`
- B card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`
- A card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`

## B70_INK_WIDE_KV_Q4 · 32 slots · ~4096 · independent · ABBA

|Arm|Requested → effective KV|Correct (Wilson 95%)|Correct/min SLO|TTFT p50/p95 ms|ITL p50/p95 ms|Output tok/s|Prefill tok/s|Peak GiB by card|
|---|---|---|---|---|---|---|---|---|
|A|q8_0 → q8_0|23/64 (25.3%–48.2%)|0.00|64265.45/66354.38|50.70/77.27|67.57|1574.86|{'0': 25.12527847290039}|
|B|q8_0 → q4|27/64 (30.9%–54.4%)|0.00|64063.35/65933.35|49.75/66.17|67.97|1589.64|{'0': 22.11949920654297}|

|Family|Both pass|A only|B only|Both fail|McNemar p|
|---|---|---|---|---|---|
|all|23|0|4|37|0.125|
|json|0|0|0|16|1|
|code|0|0|2|14|0.5|
|retrieval|16|0|0|0|1|
|exact|7|0|2|7|0.5|
|ring_replay|0|0|0|6|1|

- json A 0/16 (0.0%–19.4%), errors {'json_parse': 16}
- json B 0/16 (0.0%–19.4%), errors {'json_parse': 16}
- code A 0/16 (0.0%–19.4%), errors {'code_format': 16}
- code B 2/16 (3.5%–36.0%), errors {'code_format': 14}
- retrieval A 16/16 (80.6%–100.0%), errors {}
- retrieval B 16/16 (80.6%–100.0%), errors {}
- exact A 7/16 (23.1%–66.8%), errors {'wrong_answer': 9}
- exact B 9/16 (33.2%–76.9%), errors {'wrong_answer': 7}
- ring_replay A 0/6 (0.0%–39.0%), errors {'wrong_answer': 6}
- ring_replay B 0/6 (0.0%–39.0%), errors {'wrong_answer': 6}
- SKIPPED process-local snapshots, no #563 CPU gate supplied
- A card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`
- B card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`
- B card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`
- A card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`

