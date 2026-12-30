# Wave-NC9 — `NemoChonk-Nano-95B-A7B-Preview` `UD-Q4_K_XL` Cross-Layer Lookahead Ablation (`LOOKAHEAD=0` Default) & Margin-Gated MTP (`tau=1.8`: `70.74 tok/s`, `+2.94%`, `-6.0%` PCIe, `0-ULP` Exact, `TOTAL_NEW_GPU_FAULTS=0`)

- **Host / Device:** `steve-b70s` (`1× Intel Arc Pro B70`, 32 GiB GDDR6, Card 0 `0000:43:00.0`), `icpx 2026.3.0`, `ocloc 26.44.40734.11`
- **Base / Binary SHA-256:** base `97d0987a44` · dual-installed `b70_engine` SHA-256 `c74a3fdfb54fb5374939e67b7e4af3eaa130af8529ac832f46105cd6cdb9ceb1` (baseline `6719ccf7091cb09bee647c57fd73a1293859fad7dc5412d5c1e86709755161f2`)
- **Result JSON:** [results/nemochonk-1x-wave9.json](nemochonk-1x-wave9.json) · Prior wave: [results/nemochonk-1x-wave8.md](nemochonk-1x-wave8.md)
- **Scope / Disjointness:** strictly `nemochonk_tu.o` + tests + playbook (`arcane/src/models/nemochonk_{graph,ops,q8_fast}.hpp`, `arcane/tests/{test_nemochonk_q8_fast_gpu.cpp,test_nemochonk_nc9_cpu.cpp,bench_nemochonk_nc9_abba.py}`, `playbook/{ANTI-PATTERNS,PATTERNS}.md`) — **zero edits** to `arcane/include/**`, `deepseek41_*.hpp`, `mla_moe_tu.o`, or `b70_engine.cpp`.
- models: opus=task-27204 kimi=task-27205 astra=task-27229(xhigh) carbon=de36c54b(scout)+2bfa5d5e(audit)+5cb57c23(nc10-scout)
- playbook: updated(playbook/ANTI-PATTERNS.md, playbook/PATTERNS.md)

## Headline Results (`PREWARM=ram`, `ram_integrity=1`, `--kv f16 --mode lossless --ctx 4096 --spec 3`)

All runs matched exact full-line `TOKENS` SHA-256 (`golden_france`: `46ccaa3797d7d17ecd1cd49aaa3711ba3186fa8953e24fa203b8061757253e1f`; `long_p1024`: `2ff286e126fae3afe6f607800bb42d20e0f49aee96aa09e27a7927ab05a3bfbb`) with `TOTAL_NEW_GPU_FAULTS=0`.

| Run | `PROF` | `LA` | `K` | `tau` | Prefill (`ms`) | Decode (`ms` / `tok/s`) | Δ vs `la0` | Steps | Accept | Misses | `pcie_h2d_MiB` | Lookahead (`hits/pref`, `wasted`) | Faults |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---:|
| `la0` (pre-flip) | `0` | `0` | `0` | `0.0` | `324.89` | `1848.14` / **`68.72`** | baseline | `49` | `78/146 (53.4%)` | `5475` | `17451.6` | `—` | `0` |
| `la1_k4` (pre-flip) | `0` | `1` | `4` | `0.0` | `311.62` | `1857.31` / `68.38` | `-0.49%` | `49` | `78/146 (53.4%)` | `5475` | `19701.9` (`+12.9%`) | `1348/2054 (65.6%)`, `706` | `0` |
| `prof_la1_k4` | `1` | `1` | `4` | `0.0` | `341.87` | `2193.25` / `57.90` | profiled | `49` | `78/146 (53.4%)` | `5475` | `19701.9` | `1348/2054 (65.6%)`, `706` | `0` |
| `la1_k1` (pre-flip) | `0` | `1` | `1` | `0.0` | `315.01` | `1826.10` / `69.55` | `+1.21%` | `49` | `78/146 (53.4%)` | `5475` | `18133.7` (`+3.9%`) | `534/748 (71.4%)`, `214` | `0` |
| **`la0_tau18`** | `0` | `0` | `0` | `1.8` | `315.44` | `1795.28` / **`70.74`** | **`+2.94%`** | `54` | **`73/117 (62.4%)`** | **`5146`** | **`16402.9` (`-6.0%`)** | `—` | `0` |
| `nc9_default_smoke` (installed `c74a3fdf`) | `0` | `0` | `0` | `0.0` | `317.36` | `1847.07` / **`68.76`** | `+0.06%` | `49` | `78/146 (53.4%)` | `5475` | `17451.6` | `—` | `0` |

## Default Decisions

- **`B70_NEMOCHONK_LOOKAHEAD=0` default** (opt-in `B70_NEMOCHONK_LOOKAHEAD=1`, default `B70_NEMOCHONK_LOOKAHEAD_K=1`): `K=4` regressed `-0.49%` (`+2250.3 MiB` PCIe, `0.946 ms/step` `lookahead` GPU overhead, `0.934 ms/step` `la_ids`); `K=1` only gained `+1.21%` on a single run (`+682.1 MiB` PCIe). Recorded in `playbook/ANTI-PATTERNS.md`.
- **`B70_NEMOCHONK_MTP_CONF_TAU=0.0` default** for NC9: scalar `tau=1.8` already delivered **`70.74 tok/s` (`+2.94%`, `-1048.7 MiB` PCIe, `0-ULP`)** on `golden_france`, and Wave-NC10 immediately upgrades it to per-position `(tau_continue[i], tau_verify[i])` + draft-dropping MTP (targeting `long_p1024` where `pos=2` accepts only `2.82%` with `5.9×` margin separation). Recorded in `playbook/PATTERNS.md`.

## Key `prof_la1_k4` (`B70_PROF=1`) & Step-0 Diagnostic Findings

- `prof_la1_k4`: `wall=38.270 ms/step`, `gpu_span=38.151`, `gpu_busy=28.611 (75.0%)`, `idle_gaps=9.540`, `launches=943.0/step`; top buckets `dense_q8_gemm 6.619`, `moe_down 3.619`, `gdp_prep_rec 3.122`, `hc 2.855`, `moe_up 2.855`, `mtp_draft 2.168`, `head 2.021`, `shexp 1.867`, `lookahead 0.946`, `moe_pack_xetile16 0.918`, `router_route 0.813`, `mqa 0.270`; host `h2d_submit 20.240`, `h2d_wait 9.470`, `routed_wait 3.758`, `h2d_ids 3.680`, `la_ids 0.934`.
- Step-0 `diag_golden_france` (`62.09 tok/s`, `0` evictions, `mean_cos=0.9923`, `cold_miss@1=81.02%`, `@4=70.13%`): margins `pos=0: 79.59% (5.03 vs 1.34)`, `pos=1: 51.02% (3.31 vs 1.45)`, `pos=2: 29.17% (5.77 vs 2.25)`.
- Step-0 `diag_long_p1024` (`1138` prompt, `PREFILL 5536.77 ms / 205.5 tok/s`, `DECODE 42.63 tok/s`, `5415` evictions, `91.11%` hit rate, `39942.6 MiB` PCIe): margins `pos=0: 51.39% (3.64 vs 1.17)`, `pos=1: 20.83% (2.32 vs 0.92)`, **`pos=2: 2.82% (2/71, 10.14 vs 1.72 — 5.9× separation)`**.

## Gates, `.ze_info` & Dual Audits

- **Static / CPU / GPU:** `test_nemochonk_ops_cpu` `1,493,877/1,493,877 PASS` · `test_nemochonk_nc8_cpu` `347/347 PASS` · `test_nemochonk_nc9_cpu` (ASan+UBSan `-Werror`) `61,704/61,704 PASS` · `bench_nemochonk_nc9_abba.py --self-test` `36/36 PASS` · `test_nemochonk_q8_fast_gpu --skip-bench` **`6,247/6,247 PASS`** (`60` kernels `0/0/0` spills/priv/tb, `GPU_FAULTS=0`, includes `BandArgmaxKernel<true>` margin checks) · `arcane_kernel_gate.py env-check --no-allowlist` **`ok=true` (`66/0`)**.
- **`.ze_info --baseline`:** `images=71, kernels=6424 (+1 BandArgmaxKernel<true>), spills=19, private_kernels=17, thread_buffer_kernels=42, new_or_changed=[]` (`0` new spills).
- **Dual read-only audits (all clean P2s folded):** **Carbon Pro (`2bfa5d5e`)** `PASS (0 P0 / 0 P1 / 9 P2)` · **Codex Astra 6.3 `xhigh` (`task-27229`)** `FAIL (0 P0 / 0 P1 / 7 P2)` (templated `BandArgmaxKernel<bool WANT_MARGIN>`, bounds/alignment guards, `drop_lookahead()` stats, `-0.0` normalization).
