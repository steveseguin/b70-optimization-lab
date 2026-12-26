# Issue `#644` Live Qualification — `B70_DSV41_Q8P_INT8_XMX=0` vs `=1` (`6× B70 EP=6`, DeepSeek-V4.1-Flash-1214)

- **Date (UTC):** 2026-12-26
- **Binary SHA-256:** `bb80167470c884553c18990896b54c8614c0e7f7904b93f96ca504ebb722a83c` (Wave-29M)
- **Setup:** `6× Arc Pro B70 EP=6`, `UD-IQ2_XXS` + `--ple engram-MXFP8.gguf_file` + `dspark-Q8_0.gguf`, `ctx=16384`, `kv=f16`, `mode=balanced`, `B70_HOST_CACHE_MB=0`, `NEO 26.44`, `B70_DSV41_MLA_Q_HF=1` (both arms).
- **Control design:** Randomized-free paired arms changing only `B70_DSV41_Q8P_INT8_XMX` (`0` vs `1`) across both `--spec 5` (DSpark `k=5`) and serial no-drafter control (`--spec`/`--draft` omitted).
- **Safety / Faults:** `rc=0` and `warn_count=0` on all 4 arms; **`gpu_faults=0`** (`since 2026-12-25 20:50:34`).

## Verdict

- **No downstream correctness or math regression observed:** **`16/16` held-out task checks PASS** (`4/4` on every arm: Pell `(3,2)` & `(17,12)`, exact arithmetic `1591 / 505 / 143`, executable Python `is_balanced` unit tests, and exact JSON schema equality).
- **Exact speculative-vs-serial parity holds in both modes:** **`off(spec5 == spec0) = 7/7`** and **`on(spec5 == spec0) = 7/7`**.
- **Decode speed difference is trajectory-dependent DSpark acceptance, not target slowdown:** serial target decode (`spec=0`) is identical (`39.11–39.71 tok/s`) across both arms. On this post-Wave-29M binary, `B70_DSV41_Q8P_INT8_XMX=1` improves both prefill (`P2048 +13.7%`, `P4096 +15.2%`) and speculative decode (`canon_code +50.2%`, `canon_math +29.5%`, `heldout_pell_full +11.1%`, overall DSpark acceptance `60.4% → 67.6%`, `3.74 → 4.01 tok/step`), and `heldout_json` stops cleanly at `29` tokens instead of `128`.
- **Note on `#644` scope:** Tested on the current post-Wave-29M unified binary (not pinned W28B `4f2c3199...` with later passes disabled) and single-slot `slots=1`; broader W28B-pinned/W28C+/multi-slot HTTP items in `#644` remain separately tracked, so `#644` is left open with this live receipt.

## Results (`spec=5` DSpark `k=5`)

| Task / Metric | `q8p_int8_xmx=0` (`spec5_off`) | `q8p_int8_xmx=1` (`spec5_on`) | Delta / Parity |
|---|---:|---:|---|
| `canon_code` (tok/s, out) | `59.89` (`64` tok) | **`89.93`** (`192` tok) | `+50.2%`, `off≠on`, `5==0` exact both |
| `canon_math` (tok/s, out) | `102.95` (`192` tok) | **`133.37`** (`192` tok) | `+29.5%`, `off≠on`, `5==0` exact both |
| `canon_prose` (tok/s, out) | `77.76` (`192` tok) | `77.79` (`192` tok) | `0.0%`, **`off==on` exact**, `5==0` exact both |
| `heldout_pell_full` (`ok`, tok/s, out) | `PASS`, `117.51` (`512`) | `PASS`, **`130.55`** (`512`) | `+11.1%`, `off≠on`, `5==0` exact both |
| `heldout_arith` (`ok`, tok/s, out) | `PASS`, `108.04` (`209`) | `PASS`, `104.30` (`256`) | `-3.5%`, `off≠on`, `5==0` exact both |
| `heldout_python` (`ok`, tok/s, out) | `PASS`, `149.66` (`87`) | `PASS`, **`157.11`** (`86`) | `+5.0%`, `off≠on`, `5==0` exact both |
| `heldout_json` (`ok`, tok/s, out) | `PASS`, `96.51` (`128`) | `PASS`, `83.35` (`29`) | stops cleanly at `29` tok, `5==0` exact both |
| **`P2048` prefill** | `1,689.25` (`1212.37 ms`) | **`1,920.74`** (`1066.26 ms`) | **`+13.7%` (`-146.11 ms`)** |
| **`P4096` prefill** | `1,808.39` (`2265.00 ms`) | **`2,082.46`** (`1966.90 ms`) | **`+15.2%` (`-298.10 ms`)** |
| **DSpark stats** | `374` steps, `1697` drafted, `1025` acc (`60.4%`), `3.74 tok/step`, `draft 1.869s` (`5.00 ms/step`), `verify 11.913s` (`31.85 ms/step`) | **`367` steps, `1632` drafted, `1104` acc (`67.6%`), `4.01 tok/step`, `draft 1.829s` (`4.98 ms/step`), `verify 11.614s` (`31.65 ms/step`)** | **`+7.2 pp` accept, `+0.27 tok/step`** |

## Serial Target Control (`spec=0`, `--spec`/`--draft` omitted)

| Task / Metric | `q8p_int8_xmx=0` (`spec0_off`) | `q8p_int8_xmx=1` (`spec0_on`) |
|---|---:|---:|
| `canon_code` / `math` / `prose` | `39.52` / `39.34` / `39.67` tok/s | `39.60` / `39.52` / `39.61` tok/s |
| `heldout_pell_full` (`ok`, tok/s) | `PASS`, `39.48` (`512`) | `PASS`, `39.11` (`512`) |
| `heldout_arith` (`ok`, tok/s) | `PASS`, `39.26` (`209`) | `PASS`, `39.46` (`256`) |
| `heldout_python` (`ok`, tok/s) | `PASS`, `39.47` (`87`) | `PASS`, `39.43` (`86`) |
| `heldout_json` (`ok`, tok/s) | `PASS`, `39.56` (`128`) | `PASS`, `39.71` (`29`) |
| `P2048` / `P4096` prefill | `1,703.42` / `1,811.45` tok/s | **`1,920.62` / `2,084.90` tok/s** |

*(Also notable for Tier 1 `#638`: Rank-5 DSpark `draft_s` is **`4.98 ms/step`** vs `verify 31.65 ms/step` = **`13.6%` of decode wall**, above the `>= 3–4 ms/step` threshold to investigate splitting DSpark dense stages off Rank 5.)*
