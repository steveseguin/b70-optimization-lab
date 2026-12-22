# qwen4-566 · balanced · ABBA

TTFT ≤ 30000 ms and mean ITL ≤ 100 ms. Rates use burst wall time. Prefill excludes reported cached tokens.
Cards 0, replicas 1, context 8192. TOTAL_NEW_GPU_FAULTS=0.

Model `/mnt/fast-ai/llm-models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (65680023840 bytes). Binary SHA-256 `6f1e5a5575bfa600c57b3424ce0f96ed57f8749041fbb7a459f302d33149617f`. Kernel 7.0.0-38-generic.

## B70_QWEN4_WIDE_FAST · 16 slots · ~512 · independent · ABBA

|Arm|Requested → effective KV|Correct (Wilson 95%)|Correct/min SLO|TTFT p50/p95 ms|ITL p50/p95 ms|Output tok/s|Prefill tok/s|Peak GiB by card|
|---|---|---|---|---|---|---|---|---|
|A|q8_0 → q8_0|27/64 (30.9%–54.4%)|83.29|2489.47/2966.46|31.84/60.81|132.03|1852.01|{'0': 24.65705108642578}|
|B|q8_0 → q8_0|27/64 (30.9%–54.4%)|82.34|2484.02/2935.73|32.36/62.51|130.62|1830.81|{'0': 24.657024383544922}|

|Family|Both pass|A only|B only|Both fail|McNemar p|
|---|---|---|---|---|---|
|all|27|0|0|37|1|
|json|0|0|0|16|1|
|code|16|0|0|0|1|
|retrieval|10|0|0|6|1|
|exact|1|0|0|15|1|

- json A 0/16 (0.0%–19.4%), errors {'json_parse': 16}
- json B 0/16 (0.0%–19.4%), errors {'json_parse': 16}
- code A 16/16 (80.6%–100.0%), errors {}
- code B 16/16 (80.6%–100.0%), errors {}
- retrieval A 10/16 (38.6%–81.5%), errors {'wrong_answer': 6}
- retrieval B 10/16 (38.6%–81.5%), errors {'wrong_answer': 6}
- exact A 1/16 (1.1%–28.3%), errors {'wrong_answer': 15}
- exact B 1/16 (1.1%–28.3%), errors {'wrong_answer': 15}
- A card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'cross_mode_restored': 0, 'round_trip_ok': True}`
- A card 0 widths [15, 16, 1], 0 differing token IDs.
- B card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'cross_mode_restored': 0, 'round_trip_ok': True}`
- B card 0 widths [15, 16, 1], 0 differing token IDs.
- B card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'cross_mode_restored': 0, 'round_trip_ok': True}`
- B card 0 widths [15, 16, 1], 0 differing token IDs.
- A card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'cross_mode_restored': 0, 'round_trip_ok': True}`
- A card 0 widths [15, 16, 1], 0 differing token IDs.

## B70_QWEN4_WIDE_FAST · 16 slots · ~2048 · independent · ABBA

|Arm|Requested → effective KV|Correct (Wilson 95%)|Correct/min SLO|TTFT p50/p95 ms|ITL p50/p95 ms|Output tok/s|Prefill tok/s|Peak GiB by card|
|---|---|---|---|---|---|---|---|---|
|A|q8_0 → q8_0|27/64 (30.9%–54.4%)|34.10|8865.55/9557.05|40.91/93.99|50.82|3179.74|{'0': 24.657024383544922}|
|B|q8_0 → q8_0|27/64 (30.9%–54.4%)|35.57|8869.37/9553.18|40.84/99.63|51.22|3193.64|{'0': 24.657073974609375}|

|Family|Both pass|A only|B only|Both fail|McNemar p|
|---|---|---|---|---|---|
|all|27|0|0|37|1|
|json|0|0|0|16|1|
|code|16|0|0|0|1|
|retrieval|10|0|0|6|1|
|exact|1|0|0|15|1|

- json A 0/16 (0.0%–19.4%), errors {'json_parse': 16}
- json B 0/16 (0.0%–19.4%), errors {'json_parse': 16}
- code A 16/16 (80.6%–100.0%), errors {}
- code B 16/16 (80.6%–100.0%), errors {}
- retrieval A 10/16 (38.6%–81.5%), errors {'wrong_answer': 6}
- retrieval B 10/16 (38.6%–81.5%), errors {'wrong_answer': 6}
- exact A 1/16 (1.1%–28.3%), errors {'wrong_answer': 15}
- exact B 1/16 (1.1%–28.3%), errors {'wrong_answer': 15}
- A card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'cross_mode_restored': 0, 'round_trip_ok': True}`
- A card 0 widths [15, 16, 1], 0 differing token IDs.
- B card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'cross_mode_restored': 0, 'round_trip_ok': True}`
- B card 0 widths [15, 16, 1], 0 differing token IDs.
- B card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'cross_mode_restored': 0, 'round_trip_ok': True}`
- B card 0 widths [15, 16, 1], 0 differing token IDs.
- A card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': False, 'cross_mode_restored': 0, 'round_trip_ok': True}`
- A card 0 widths [15, 16, 1], 0 differing token IDs.

## B70_QWEN4_WIDE_FAST · 32 slots · ~512 · independent · ABBA

|Arm|Requested → effective KV|Correct (Wilson 95%)|Correct/min SLO|TTFT p50/p95 ms|ITL p50/p95 ms|Output tok/s|Prefill tok/s|Peak GiB by card|
|---|---|---|---|---|---|---|---|---|
|A|q8_0 → q8_0|27/64 (30.9%–54.4%)|92.87|5073.12/6067.46|48.54/76.53|147.61|2064.95|{'0': 26.36467742919922}|
|B|q8_0 → q8_0|27/64 (30.9%–54.4%)|96.38|5085.72/5994.20|43.57/66.16|152.90|2143.17|{'0': 26.364852905273438}|

|Family|Both pass|A only|B only|Both fail|McNemar p|
|---|---|---|---|---|---|
|all|27|0|0|37|1|
|json|0|0|0|16|1|
|code|16|0|0|0|1|
|retrieval|10|0|0|6|1|
|exact|1|0|0|15|1|

- json A 0/16 (0.0%–19.4%), errors {'json_parse': 16}
- json B 0/16 (0.0%–19.4%), errors {'json_parse': 16}
- code A 16/16 (80.6%–100.0%), errors {}
- code B 16/16 (80.6%–100.0%), errors {}
- retrieval A 10/16 (38.6%–81.5%), errors {'wrong_answer': 6}
- retrieval B 10/16 (38.6%–81.5%), errors {'wrong_answer': 6}
- exact A 1/16 (1.1%–28.3%), errors {'wrong_answer': 15}
- exact B 1/16 (1.1%–28.3%), errors {'wrong_answer': 15}
- A card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'cross_mode_restored': 0, 'round_trip_ok': True}`
- A card 0 widths [31, 32, 1], 1 differing token IDs.
- B card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'cross_mode_restored': 0, 'round_trip_ok': True}`
- B card 0 widths [31, 32, 1], 2 differing token IDs.
- B card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'cross_mode_restored': 0, 'round_trip_ok': True}`
- B card 0 widths [31, 32, 1], 2 differing token IDs.
- A card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': False, 'cross_mode_restored': 0, 'round_trip_ok': True}`
- A card 0 widths [31, 32, 1], 1 differing token IDs.

## B70_QWEN4_WIDE_FAST · 32 slots · ~2048 · independent · ABBA

|Arm|Requested → effective KV|Correct (Wilson 95%)|Correct/min SLO|TTFT p50/p95 ms|ITL p50/p95 ms|Output tok/s|Prefill tok/s|Peak GiB by card|
|---|---|---|---|---|---|---|---|---|
|A|q8_0 → q8_0|27/64 (30.9%–54.4%)|25.92|17793.75/19303.39|72.04/111.74|53.55|3307.80|{'0': 26.364673614501953}|
|B|q8_0 → q8_0|27/64 (30.9%–54.4%)|33.22|17784.54/19224.04|62.03/104.26|53.82|3355.97|{'0': 26.364856719970703}|

|Family|Both pass|A only|B only|Both fail|McNemar p|
|---|---|---|---|---|---|
|all|27|0|0|37|1|
|json|0|0|0|16|1|
|code|16|0|0|0|1|
|retrieval|10|0|0|6|1|
|exact|1|0|0|15|1|

- json A 0/16 (0.0%–19.4%), errors {'json_parse': 16}
- json B 0/16 (0.0%–19.4%), errors {'json_parse': 16}
- code A 16/16 (80.6%–100.0%), errors {}
- code B 16/16 (80.6%–100.0%), errors {}
- retrieval A 10/16 (38.6%–81.5%), errors {'wrong_answer': 6}
- retrieval B 10/16 (38.6%–81.5%), errors {'wrong_answer': 6}
- exact A 1/16 (1.1%–28.3%), errors {'wrong_answer': 15}
- exact B 1/16 (1.1%–28.3%), errors {'wrong_answer': 15}
- A card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'cross_mode_restored': 0, 'round_trip_ok': True}`
- A card 0 widths [31, 32, 1], 1 differing token IDs.
- B card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'cross_mode_restored': 0, 'round_trip_ok': True}`
- B card 0 widths [31, 32, 1], 2 differing token IDs.
- B card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'cross_mode_restored': 0, 'round_trip_ok': True}`
- B card 0 widths [31, 32, 1], 2 differing token IDs.
- A card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'cross_mode_restored': 0, 'round_trip_ok': True}`
- A card 0 widths [31, 32, 1], 1 differing token IDs.

## B70_QWEN4_PREFILL_FAST · 16 slots · ~512 · independent · ABBA

|Arm|Requested → effective KV|Correct (Wilson 95%)|Correct/min SLO|TTFT p50/p95 ms|ITL p50/p95 ms|Output tok/s|Prefill tok/s|Peak GiB by card|
|---|---|---|---|---|---|---|---|---|
|A|q8_0 → q8_0|27/64 (30.9%–54.4%)|83.10|2485.44/2952.61|31.52/62.10|131.83|1847.84|{'0': 24.657024383544922}|
|B|q8_0 → q8_0|28/64 (32.3%–55.9%)|99.95|1962.16/2433.24|33.26/67.36|143.02|2142.99|{'0': 24.657207489013672}|

|Family|Both pass|A only|B only|Both fail|McNemar p|
|---|---|---|---|---|---|
|all|26|1|2|35|1|
|json|0|0|0|16|1|
|code|16|0|0|0|1|
|retrieval|9|1|2|4|1|
|exact|1|0|0|15|1|

- json A 0/16 (0.0%–19.4%), errors {'json_parse': 16}
- json B 0/16 (0.0%–19.4%), errors {'json_parse': 16}
- code A 16/16 (80.6%–100.0%), errors {}
- code B 16/16 (80.6%–100.0%), errors {}
- retrieval A 10/16 (38.6%–81.5%), errors {'wrong_answer': 6}
- retrieval B 11/16 (44.4%–85.8%), errors {'wrong_answer': 5}
- exact A 1/16 (1.1%–28.3%), errors {'wrong_answer': 15}
- exact B 1/16 (1.1%–28.3%), errors {'wrong_answer': 15}
- A card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'cross_mode_restored': 0, 'round_trip_ok': True}`
- A card 0 widths [15, 16, 1], 0 differing token IDs.
- B card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'cross_mode_restored': 0, 'round_trip_ok': True}`
- B card 0 widths [15, 16, 1], 0 differing token IDs.
- B card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'cross_mode_restored': 0, 'round_trip_ok': True}`
- B card 0 widths [15, 16, 1], 0 differing token IDs.
- A card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'cross_mode_restored': 0, 'round_trip_ok': True}`
- A card 0 widths [15, 16, 1], 0 differing token IDs.

## B70_QWEN4_PREFILL_FAST · 16 slots · ~2048 · independent · ABBA

|Arm|Requested → effective KV|Correct (Wilson 95%)|Correct/min SLO|TTFT p50/p95 ms|ITL p50/p95 ms|Output tok/s|Prefill tok/s|Peak GiB by card|
|---|---|---|---|---|---|---|---|---|
|A|q8_0 → q8_0|27/64 (30.9%–54.4%)|35.23|8817.54/9504.57|44.35/97.19|51.63|3163.80|{'0': 24.657081604003906}|
|B|q8_0 → q8_0|27/64 (30.9%–54.4%)|42.01|6644.35/7340.23|42.30/95.16|66.85|3771.71|{'0': 24.657207489013672}|

|Family|Both pass|A only|B only|Both fail|McNemar p|
|---|---|---|---|---|---|
|all|25|2|2|35|1|
|json|0|0|0|16|1|
|code|16|0|0|0|1|
|retrieval|9|1|2|4|1|
|exact|0|1|0|15|1|

- json A 0/16 (0.0%–19.4%), errors {'json_parse': 16}
- json B 0/16 (0.0%–19.4%), errors {'json_parse': 16}
- code A 16/16 (80.6%–100.0%), errors {}
- code B 16/16 (80.6%–100.0%), errors {}
- retrieval A 10/16 (38.6%–81.5%), errors {'wrong_answer': 6}
- retrieval B 11/16 (44.4%–85.8%), errors {'wrong_answer': 5}
- exact A 1/16 (1.1%–28.3%), errors {'wrong_answer': 15}
- exact B 0/16 (0.0%–19.4%), errors {'wrong_answer': 16}
- A card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'cross_mode_restored': 0, 'round_trip_ok': True}`
- A card 0 widths [15, 16, 1], 0 differing token IDs.
- B card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'cross_mode_restored': 0, 'round_trip_ok': True}`
- B card 0 widths [15, 16, 1], 0 differing token IDs.
- B card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'cross_mode_restored': 0, 'round_trip_ok': True}`
- B card 0 widths [15, 16, 1], 0 differing token IDs.
- A card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'cross_mode_restored': 0, 'round_trip_ok': True}`
- A card 0 widths [15, 16, 1], 0 differing token IDs.

## B70_QWEN4_PREFILL_FAST · 32 slots · ~512 · independent · ABBA

|Arm|Requested → effective KV|Correct (Wilson 95%)|Correct/min SLO|TTFT p50/p95 ms|ITL p50/p95 ms|Output tok/s|Prefill tok/s|Peak GiB by card|
|---|---|---|---|---|---|---|---|---|
|A|q8_0 → q8_0|27/64 (30.9%–54.4%)|97.05|5079.68/6002.13|42.74/67.73|153.96|2157.97|{'0': 26.364849090576172}|
|B|q8_0 → q8_0|28/64 (32.3%–55.9%)|115.88|4025.83/4919.61|42.47/65.90|164.03|2484.76|{'0': 26.364852905273438}|

|Family|Both pass|A only|B only|Both fail|McNemar p|
|---|---|---|---|---|---|
|all|26|1|2|35|1|
|json|0|0|0|16|1|
|code|16|0|0|0|1|
|retrieval|9|1|2|4|1|
|exact|1|0|0|15|1|

- json A 0/16 (0.0%–19.4%), errors {'json_parse': 16}
- json B 0/16 (0.0%–19.4%), errors {'json_parse': 16}
- code A 16/16 (80.6%–100.0%), errors {}
- code B 16/16 (80.6%–100.0%), errors {}
- retrieval A 10/16 (38.6%–81.5%), errors {'wrong_answer': 6}
- retrieval B 11/16 (44.4%–85.8%), errors {'wrong_answer': 5}
- exact A 1/16 (1.1%–28.3%), errors {'wrong_answer': 15}
- exact B 1/16 (1.1%–28.3%), errors {'wrong_answer': 15}
- A card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'cross_mode_restored': 0, 'round_trip_ok': True}`
- A card 0 widths [31, 32, 1], 2 differing token IDs.
- B card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'cross_mode_restored': 0, 'round_trip_ok': True}`
- B card 0 widths [31, 32, 1], 2 differing token IDs.
- B card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': False, 'cross_mode_restored': 0, 'round_trip_ok': True}`
- B card 0 widths [31, 32, 1], 2 differing token IDs.
- A card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'cross_mode_restored': 0, 'round_trip_ok': True}`
- A card 0 widths [31, 32, 1], 2 differing token IDs.

## B70_QWEN4_PREFILL_FAST · 32 slots · ~2048 · independent · ABBA

|Arm|Requested → effective KV|Correct (Wilson 95%)|Correct/min SLO|TTFT p50/p95 ms|ITL p50/p95 ms|Output tok/s|Prefill tok/s|Peak GiB by card|
|---|---|---|---|---|---|---|---|---|
|A|q8_0 → q8_0|27/64 (30.9%–54.4%)|36.02|17804.86/19241.60|59.19/103.76|54.52|3359.09|{'0': 26.364856719970703}|
|B|q8_0 → q8_0|27/64 (30.9%–54.4%)|37.56|13470.84/14897.73|64.58/102.74|73.29|4138.69|{'0': 26.364852905273438}|

|Family|Both pass|A only|B only|Both fail|McNemar p|
|---|---|---|---|---|---|
|all|25|2|2|35|1|
|json|0|0|0|16|1|
|code|16|0|0|0|1|
|retrieval|9|1|2|4|1|
|exact|0|1|0|15|1|

- json A 0/16 (0.0%–19.4%), errors {'json_parse': 16}
- json B 0/16 (0.0%–19.4%), errors {'json_parse': 16}
- code A 16/16 (80.6%–100.0%), errors {}
- code B 16/16 (80.6%–100.0%), errors {}
- retrieval A 10/16 (38.6%–81.5%), errors {'wrong_answer': 6}
- retrieval B 11/16 (44.4%–85.8%), errors {'wrong_answer': 5}
- exact A 1/16 (1.1%–28.3%), errors {'wrong_answer': 15}
- exact B 0/16 (0.0%–19.4%), errors {'wrong_answer': 16}
- A card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'cross_mode_restored': 0, 'round_trip_ok': True}`
- A card 0 widths [31, 32, 1], 2 differing token IDs.
- B card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'cross_mode_restored': 0, 'round_trip_ok': True}`
- B card 0 widths [31, 32, 1], 2 differing token IDs.
- B card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'cross_mode_restored': 0, 'round_trip_ok': True}`
- B card 0 widths [31, 32, 1], 2 differing token IDs.
- A card 0 prefix checks `{'cold': 0, 'target': 64, 'restored': 64, 'continuation_ok': True, 'cross_mode_restored': 0, 'round_trip_ok': True}`
- A card 0 widths [31, 32, 1], 2 differing token IDs.

- prefix continuation or mode switch failed
- ragged token mismatch
- ragged token mismatch
- ragged token mismatch
- ragged token mismatch
- prefix continuation or mode switch failed
- ragged token mismatch
- ragged token mismatch
- ragged token mismatch
- ragged token mismatch
- ragged token mismatch
- ragged token mismatch
- ragged token mismatch
- prefix continuation or mode switch failed
- ragged token mismatch
- ragged token mismatch
- ragged token mismatch
- ragged token mismatch
- ragged token mismatch
