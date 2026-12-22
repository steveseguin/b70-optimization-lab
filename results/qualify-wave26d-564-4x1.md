# inkling-564 · balanced · ABBA

TTFT ≤ 30000 ms and mean ITL ≤ 100 ms. Rates use burst wall time. Prefill excludes reported cached tokens.
Cards 0,1,2,3, replicas 4, context 8192. TOTAL_NEW_GPU_FAULTS=0.

Model `/mnt/fast-ai/llm-models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ4_XS.gguf` (15733755232 bytes). Binary SHA-256 `6f1e5a5575bfa600c57b3424ce0f96ed57f8749041fbb7a459f302d33149617f`. Kernel 7.0.0-38-generic.

## B70_INK_WIDE_KV_Q4 · 32 slots · ~2048 · independent · ABBA

|Arm|Requested → effective KV|Correct (Wilson 95%)|Correct/min SLO|TTFT p50/p95 ms|ITL p50/p95 ms|Output tok/s|Prefill tok/s|Peak GiB by card|
|---|---|---|---|---|---|---|---|---|
|A|q8_0 → q8_0|26/64 (29.5%–52.9%)|57.01|8538.99/9023.13|23.73/26.77|362.36|4256.94|{'0': 25.124977111816406, '1': 25.124980926513672, '2': 25.124988555908203, '3': 25.124984741210938}|
|B|q8_0 → q4|28/64 (32.3%–55.9%)|62.62|8538.85/9005.52|23.90/26.97|373.36|4341.99|{'0': 22.11919403076172, '1': 22.11920166015625, '2': 22.119182586669922, '3': 22.119182586669922}|

|Family|Both pass|A only|B only|Both fail|McNemar p|
|---|---|---|---|---|---|
|all|24|2|4|34|0.6875|
|json|0|0|0|16|1|
|code|0|2|3|11|1|
|retrieval|16|0|0|0|1|
|exact|8|0|1|7|1|

- json A 0/16 (0.0%–19.4%), errors {'json_parse': 16}
- json B 0/16 (0.0%–19.4%), errors {'json_parse': 16}
- code A 2/16 (3.5%–36.0%), errors {'code_format': 14}
- code B 3/16 (6.6%–43.0%), errors {'code_format': 13}
- retrieval A 16/16 (80.6%–100.0%), errors {}
- retrieval B 16/16 (80.6%–100.0%), errors {}
- exact A 8/16 (28.0%–72.0%), errors {'wrong_answer': 8}
- exact B 9/16 (33.2%–76.9%), errors {'wrong_answer': 7}
- SKIPPED process-local snapshots, no #563 CPU gate supplied
- A card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`
- A card 1 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`
- A card 2 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`
- A card 3 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`
- B card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`
- B card 1 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`
- B card 2 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`
- B card 3 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`
- B card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`
- B card 1 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`
- B card 2 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`
- B card 3 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`
- A card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`
- A card 1 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`
- A card 2 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`
- A card 3 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`

## B70_INK_WIDE_KV_Q4 · 32 slots · ~2048 · shared_prefix · ABBA

|Arm|Requested → effective KV|Correct (Wilson 95%)|Correct/min SLO|TTFT p50/p95 ms|ITL p50/p95 ms|Output tok/s|Prefill tok/s|Peak GiB by card|
|---|---|---|---|---|---|---|---|---|
|A|q8_0 → q8_0|23/64 (25.3%–48.2%)|58.40|4393.71/7352.34|27.50/43.02|462.93|2603.15|{'0': 25.12497329711914, '1': 25.124977111816406, '2': 25.12497329711914, '3': 25.12497329711914}|
|B|q8_0 → q4|23/64 (25.3%–48.2%)|63.84|4918.96/6140.71|28.38/40.59|503.95|2681.79|{'0': 22.11920166015625, '1': 22.119190216064453, '2': 22.119182586669922, '3': 22.119190216064453}|

|Family|Both pass|A only|B only|Both fail|McNemar p|
|---|---|---|---|---|---|
|all|21|2|2|39|1|
|json|0|0|0|16|1|
|code|0|0|0|16|1|
|retrieval|16|0|0|0|1|
|exact|5|2|2|7|1|

- json A 0/16 (0.0%–19.4%), errors {'json_parse': 16}
- json B 0/16 (0.0%–19.4%), errors {'json_parse': 16}
- code A 0/16 (0.0%–19.4%), errors {'code_format': 16}
- code B 0/16 (0.0%–19.4%), errors {'code_format': 16}
- retrieval A 16/16 (80.6%–100.0%), errors {}
- retrieval B 16/16 (80.6%–100.0%), errors {}
- exact A 7/16 (23.1%–66.8%), errors {'wrong_answer': 9}
- exact B 7/16 (23.1%–66.8%), errors {'wrong_answer': 9}
- SKIPPED process-local snapshots, no #563 CPU gate supplied
- A card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`
- A card 1 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`
- A card 2 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`
- A card 3 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`
- B card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`
- B card 1 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`
- B card 2 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`
- B card 3 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`
- B card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`
- B card 1 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`
- B card 2 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`
- B card 3 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`
- A card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`
- A card 1 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`
- A card 2 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`
- A card 3 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'mode_change_rejected': True}`

