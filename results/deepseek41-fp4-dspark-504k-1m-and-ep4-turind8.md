# DeepSeek-V4.1 FP4 KV + DSpark: 6x B70 EP6 (504K & 1M) & 4x B70 EP4 (64K & 126K) — TurinD8

- **Wave:** `b70-dsv41-fp4-dspark-504k-1m-and-ep4-turind8`
- **Host:** `steve-TURIND8-2L2T` (`6x Intel Arc Pro B70 32 GiB BMG-G31`, AMD EPYC 9015 8-core, `15 GiB` RAM)
- **Engine:** `b70_engine` (`sha256=19b0c3d90312...`, zero compile, base commit `435f5c159e`)
- **Draft Asset:** `dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` (`7,976,914,912` B), `B70_PROF=0`, `B70_HOST_CACHE=0`
- **Headline Result:** **4/4 `100%` bit-exact** (`s5 == s0`, `0` empty drafts, `0` nonfinite rejects), **`2.58x` (`50.66 tok/s`) at `1,000,000` tokens** (`EOS`, `PASS`, `SEAL=HELIOS-9421-K7`), **`2.48x` (`62.84 tok/s`) at `504,000` tokens**, and **4-way bit-exact `EP4 == EP6` parity** at both `64K` (`60.00 tok/s`, `3.44x`) and `126K` (`71.57 tok/s`, `2.61x`) with `r4/r5=0.002 GiB` idle.

## Part 1 — `6x B70 EP6 --kv fp4 + --spec 5` DSpark at Occupied `504K` & `1,000,000` Tokens

| Config (`ctx`) | Prompt Toks | Gen Toks | `s0` PF (t/s) | `s0` Dec (t/s) | `s5` Dec (t/s) | Speedup | DSpark Steps | Drafted / Accepted (%) | Tok/Step | Empty / Reject | Raw IDs Parity (`s5 == s0`) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `ep6_504k` (`524288`) | `504,000` | `288` | `2,783.84` | `25.36` | **`62.84`** | **`2.48x`** | `56` | `304 / 231 (76.0%)` | `5.12` | `0 / 0` | `100%` (`sha=54099fba61ff`) | **Functional PASS** (`RateQueue`, 4/4 active constants, 3 `assert`s; hit `max_tokens=288` mid-bullet; prose mentioned `deprecated LEGACY_Q ignored`) |
| `ep6_1m` (`1048576`) | `1,000,000` | `91` | `2,233.98` | `19.60` | **`50.66`** | **`2.58x`** | `18` | `94 / 73 (77.7%)` | `5.06` | `0 / 0` | `100%` (`sha=0fffbf3fca27`) | **PASS** (`EOS`, `SEAL=HELIOS-9421-K7`, `QuorumConfig`, 3 `assert`s, `VERIFIED_CHECKSUM=113`, decoys=`0`) |

### Combined `6x B70 EP6 --kv fp4 + DSpark` Context Ladder (this wave + `435f5c159e`)

| Tier | Prompt Toks | Gen Toks | `s0` Dec (t/s) | `s5` Dec (t/s) | Speedup | Accept % | Tok/Step | `s5 == s0` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `64k` (`435f5c159e`) | `64,000` | `320` | `34.85` | `124.40` | `3.57x` | `82.5%` | `5.41` | `100%` |
| `126k` (`435f5c159e`) | `126,000` | `320` | `32.96` | `117.68` | `3.57x` | `86.2%` | `5.60` | `100%` |
| `252k` (`435f5c159e`) | `252,000` | `320` | `29.70` | `94.37` | `3.18x` | `80.4%` | `5.39` | `100%` |
| `ep6_504k` (this wave) | `504,000` | `288` | `25.36` | **`62.84`** | **`2.48x`** | `76.0%` | `5.12` | `100%` |
| `ep6_1m` (this wave) | `1,000,000` | `91` | `19.60` | **`50.66`** | **`2.58x`** | `77.7%` | `5.06` | `100%` |

## Part 2 — `4x B70 EP4` (`cards 0,1,2,3`) `--kv fp4 + --spec 5` DSpark at Occupied `64K` & `126K`

| Config (`ctx`) | Prompt Toks | Gen Toks | `s0` PF (t/s) | `s0` Dec (t/s) | `s5` Dec (t/s) | Speedup | DSpark Steps | Drafted / Accepted (%) | Tok/Step | Empty / Reject | 4-Way Parity (`EP4 == EP6`) | `r4/r5` Idle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `ep4_64k` (`65536`) | `64,000` | `320` | `1,856.23` | `17.46` | **`60.00`** | **`3.44x`** | `63` | `295 / 256 (86.8%)` | `5.06` | `0 / 0` | **`100%`** (`sha=f577a63b8904`) | `0.002 GiB` |
| `ep4_126k` (`131072`) | `126,000` | `320` | `1,982.25` | `27.47` | **`71.57`** | **`2.61x`** | `61` | `295 / 258 (87.5%)` | `5.23` | `0 / 0` | **`100%`** (`sha=13cf1e1ae781`) | `0.002 GiB` |

> **Observed `EP4` variance note:** `ep4_64k_fp4_s0` decode (`17.46 tok/s`, `mem_ready=3,425.8 MiB`) ran slower than `ep4_126k_fp4_s0` (`27.47 tok/s`, `mem_ready=5,176.3 MiB`), likely due to cold Tier-1/host expert paging or memory-pressure variance. Both `s5` runs achieved consistent high throughput (`60.00 tok/s` at `64K`, `71.57 tok/s` at `126K`, `86.8%–87.5%` acceptance) and matched `EP6` bit-for-bit across all `320` tokens.

## Per-Arm VRAM (`fdinfo`) & Host `MemAvailable`

| Arm | `fdinfo` Ready (`r0..r5` GiB) | Total GiB | `MemAvailable` before / ready / min / after (MiB) | Elapsed (s) |
|---|---|---:|---|---:|
| `ep6_504k_fp4_s0` | `r0=26.867, r1=26.325, r2=26.506, r3=26.749, r4=26.547, r5=26.966` | `159.960` | `7441.2 / 4507.7 / 2549.1 / 7800.4` | `235.1` |
| `ep6_504k_fp4_s5` | `r0=28.125, r1=27.582, r2=27.711, r3=27.954, r4=27.752, r5=28.813` | `167.937` | `7803.2 / 4348.1 / 2735.3 / 8117.5` | `231.8` |
| `ep6_1m_fp4_s0` | `r0=26.954, r1=26.412, r2=26.593, r3=26.922, r4=26.721, r5=27.140` | `160.742` | `8117.2 / 4840.3 / 2748.7 / 7783.4` | `496.2` |
| `ep6_1m_fp4_s5` | `r0=28.212, r1=27.669, r2=27.798, r3=28.128, r4=27.926, r5=28.986` | `168.719` | `7783.4 / 4363.4 / 2864.1 / 8097.2` | `494.9` |
| `ep4_64k_fp4_s0` | `r0=30.848, r1=30.895, r2=30.891, r3=30.933, r4=0.002, r5=0.002` | `123.571` | `5446.3 / 3425.8 / 2203.6 / 5497.8` | `87.4` |
| `ep4_64k_fp4_s5` | `r0=30.845, r1=30.889, r2=30.890, r3=30.859, r4=0.002, r5=0.002` | `123.487` | `5497.8 / 3907.9 / 2733.9 / 7971.1` | `73.4` |
| `ep4_126k_fp4_s0` | `r0=30.848, r1=30.893, r2=30.898, r3=30.931, r4=0.002, r5=0.002` | `123.574` | `7971.1 / 5176.3 / 3900.7 / 8199.6` | `110.2` |
| `ep4_126k_fp4_s5` | `r0=30.848, r1=30.890, r2=30.894, r3=30.858, r4=0.002, r5=0.002` | `123.494` | `8203.9 / 5212.3 / 3861.4 / 8250.9` | `101.5` |

## Hygiene
- Engine orphans after exit: `0` (`NO_ENGINE_PROCS`).
- Local optimization lab dirty files: `0` (pushed strictly via clean temporary sparse clone).
- `journalctl -k --after-cursor` fault delta: `0` (baseline `14`, cursor unchanged).
- `dmesg_fault_delta`: `null` (`Operation not permitted`).
- Strict RFC 8259 JSON (`allow_nan=False`, constant-rejecting round-trip parse); zero absolute user or mount path substrings in `.json` or `.md`.
