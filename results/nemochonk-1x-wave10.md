# Wave-NC10 — `NemoChonk-Nano-95B-A7B-Preview` `UD-Q4_K_XL` `0-ULP` `MqaV2Kernel` (`+14.09%`) + Per-Position Draft-Dropping MTP (`long_p1024`: `48.42 → 63.97 tok/s` / `+32.11%`; `golden_france`: `68.09 → 70.73 tok/s` / `+3.88%`, `TOTAL_NEW_GPU_FAULTS=0`)

- **Host / Device:** `steve-b70s` (`1× Intel Arc Pro B70`, 32 GiB GDDR6, Card 0 `0000:43:00.0`), `icpx 2026.3.0`, `ocloc 26.44.40734.11`
- **Base / Binary SHA-256:** base `d7acdecb2a` · dual-installed `b70_engine` SHA-256 `774fc3ef80c9ca3d4b0cf5f2c5abe55f80bcacf2640b70f3730e7ddf78a0777c` (baseline `c74a3fdfb54fb5374939e67b7e4af3eaa130af8529ac832f46105cd6cdb9ceb1`)
- **Result JSON:** [results/nemochonk-1x-wave10.json](nemochonk-1x-wave10.json) · Prior wave: [results/nemochonk-1x-wave9.md](nemochonk-1x-wave9.md)
- **Scope / Disjointness:** strictly `nemochonk_tu.o` + tests + playbook (`arcane/src/models/nemochonk_{ops,graph}.hpp`, `arcane/tests/{test_nemochonk_nc10_cpu.cpp,bench_nemochonk_nc10_abba.py}`, `playbook/PATTERNS.md`) — **zero edits** to `arcane/include/**`, `deepseek41_*.hpp`, `mla_moe_tu.o`, or `b70_engine.cpp`.
- models: opus=task-27464 kimi=task-27465 astra=task-27509(xhigh) carbon=5cb57c23(scout)+f1a6e646(audit)
- playbook: updated(playbook/PATTERNS.md)

## Headline Live Card-0 Results (`PREWARM=ram`, `ram_integrity=1`, `--kv f16 --mode lossless --ctx 4096 --spec 3`, `B70_PROF=0`)

Every run matched exact full-line `TOKENS` SHA-256 (`long_p1024`: `2ff286e126fae3afe6f607800bb42d20e0f49aee96aa09e27a7927ab05a3bfbb`; `golden_france`: `46ccaa3797d7d17ecd1cd49aaa3711ba3186fa8953e24fa203b8061757253e1f`), `FINAL_PASS=1`, and `TOTAL_NEW_GPU_FAULTS=0`.

| Prompt | Run | `MQA_V2` | `TAU_CONT` | `TAU_VERIFY` | Prefill (`ms` / `tok/s`) | Decode (`ms` / `tok/s`) | `ms/step` | Δ vs Base | Accept | `pcie_h2d_MiB` | Faults |
|---|---|---:|---|---|---:|---:|---:|---:|---|---:|---:|
| `long_p1024` | `mqa0` | `0` | `0` | `0` | `5305.92` / `214.5` | `2622.63` / `48.42` | `35.93` | baseline | `54/215 (25.1%)` | `39942.60` | `0` |
| `long_p1024` | **`mqa1`** | **`1`** | `0` | `0` | `5221.91` / `217.9` | `2299.06` / **`55.24`** | **`31.49`** | **`+14.09%`** | `54/215 (25.1%)` | `39942.60` | `0` |
| `long_p1024` | `sweep1` | `1` | `0,0,0` | `0,0,3.5` | `5225.90` / `217.8` | `2143.66` / `59.24` | `28.97` | `+22.35%` | `53/164 (32.3%)` | `39043.70` | `0` |
| `long_p1024` | **`sweep0`** | **`1`** | **`1.8,1.8,0`** | **`0,0,2.5`** | **`5185.02` / `219.5`** | **`1985.24` / `63.97`** | **`26.12`** | **`+32.11%`** | **`51/124 (41.1%)`** | **`38326.50`** | `0` |
| `golden_france` | `sweep0` | `1` | `0` | `0` | `314.16` / `19.1` | `1865.09` / `68.09` | `38.06` | baseline | `78/146 (53.4%)` | `17451.60` | `0` |
| `golden_france` | **`sweep1`** | **`1`** | **`1.8,1.8,0`** | **`0,0,2.5`** | `317.43` / `18.9` | **`1795.50` / `70.73`** | **`32.06`** | **`+3.88%`** | **`71/107 (66.4%)`** | **`16291.30`** | `0` |

## What Shipped & Default Settings

- **Track B — `0-ULP` `MqaV2Kernel` (`B70_NEMOCHONK_MQA_V2=1` default, `=0` rollback):** Shared-KV `2`/`4`-head groups (`256` lanes; `H=2` for `M <= 8` in `<= 16 KiB` SLM, `H=4` for `M > 8` in `<= 32 KiB` SLM) with **16-row batched `V` loads** accumulated in exact original `t = 0..n-1` order (zero subgroup shuffles, zero runtime-indexed local arrays, zero `getenv` in `nemochonk_ops.hpp`). Standalone Card-0 microbenchmark: **`590/590` `0-ULP` bit-exact**, `spills=0 priv=0 tb=0`, **`6.7×–8.4×` faster** at `pos 1137` (`M=4`: `225.0/442.4 → 33.1/54.6 µs`), **`6.6×–7.4×`** at `pos 512 M=64`, **`6.8×–7.4×`** at `pos 3000 M=64`.
- **Track A — Per-Position Draft-Dropping MTP (`B70_NEMOCHONK_MTP_TAU_CONT=0`, `B70_NEMOCHONK_MTP_TAU_VERIFY=0` opt-in defaults; `CONF_TAU` backward-compatible):** Drops low-confidence tail drafts outright before target verification (`drafts = i` on `margin < tau_verify[i]`), with guarded `if (drafts > 0)` `q.memcpy` and `t.margin` allocation folded into `alloc_shadow()`'s OOM `give_up` path (`0 B` extra default VRAM). Kept default `0` pending broader multi-prompt OOD sweep.

## Gates, `.ze_info` & Dual Audits

- **Step-0 `B70_PROF=1` (`long_p1024`, `40.61 tok/s`, `2ff286e1…`, `faults=0`):** `mqa` decode `4.069 ms/step` (`11.03%`, `32.0` launches = `8` attn + `24` KV appends), `mqa` prefill `5.454 ms/step`, `mtp_draft` `3.607 ms/step` (up from `2.168` on `golden_france`).
- **Static / CPU / Build / `.ze_info`:** `test_nemochonk_nc10_cpu` (ASan+UBSan `-Werror`) **`273/273 PASS`** · `test_nemochonk_ops_cpu` **`1,493,877/1,493,877 PASS`** · `test_nemochonk_nc8_cpu` **`347/347 PASS`** · `test_nemochonk_nc9_cpu` **`61,704/61,704 PASS`** · `bench_nemochonk_nc10_abba.py --self-test` **`92/92 PASS`** · `arcane_kernel_gate.py env-check --no-allowlist` **`ok=true` (`66/0`)** · `.ze_info --baseline` **`images=71, kernels=6426 (+2 MqaV2Kernel<2/4>), spills=19, private_kernels=17, thread_buffer_kernels=42, new_or_changed=[]`**.
- **Dual read-only audits (standard mode Astra `xhigh` — no fast mode; all findings folded):** **Carbon Pro (`f1a6e646`)** `PASS (0 P0 / 0 P1 / 5 P2)` · **Codex Astra 6.3 `xhigh` (`task-27509`)** `FAIL (0 P0 / 3 P1 / 9 P2)` (production `MqaV2Kernel` + Track A clean across `170` cases / `130,560` FP32 values; all `3` harness P1s — `accept=0/0`, effective `mode=`/`kv=`/`mtp=` banner checks, continuous campaign fault baseline — and clean P2s folded and verified).
