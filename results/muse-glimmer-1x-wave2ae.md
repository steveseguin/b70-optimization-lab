# Muse Glimmer 1.5 30B (`1× Arc Pro B70`) — Wave-2AE Receipt

- **Date (UTC):** 2026-12-27
- **Host / GPU:** `steve-b70s`, `1× Intel Arc Pro B70` (BMG-G31, `0000:43:00.0`, card 0, `32 GiB` GDDR6, `117 GiB` RAM)
- **Model:** `unsloth/Muse-Glimmer-1.5-30B-GGUF` (`UD-Q5_K_XL` + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M`)
- **Base HEAD:** `6c1f03b61e` (Wave-2AD)
- **Dual-installed binary sha256:** `bd634b41a1418e0c349923ac2e8c012ecb7ce004f719c5c89023e59fab3d132b` (`258M`, `BUILD_RC=0`, `1281s`; baseline `c11f9b2644e49d955335e99734092fb6df7fcaf5d9e8964f0f0c229de0a436f3`)
- **Scope:** Strictly 8 wave files (`muse_glimmer_dflash_host.hpp`, `muse_glimmer_exact_team.hpp`, `muse_glimmer_graph.hpp`, `test_muse_2l_exact_prefill_gpu.cpp`, `test_muse_2ae_policy_bypass_cpu.cpp`, `results/muse-glimmer-1x-wave2ae.{json,md}`, `CURRENT.md`). Zero edits outside `muse_tu.o`.

```text
models: opus=w2ae-exactteam-q6xhint+graph-wiring kimi=k3.2-flash(stepk+pl-bypass-cpu+receipts) astra=high-audit(2AE) carbon=scout(2AE)+audit(2AE)
playbook: no-change(created in dedicated post-2AE docs commit)
```

---

## 1. Build, `.ze_info`, Audits & Tests

- **`.ze_info --baseline` (`/tmp/wave2ae_zeinfo_diff.json`):** `images=64`, `kernels=6020 (+2)`, `spills=19 (+0)`, `private_kernels=17 (+0)`, `thread_buffer_kernels=42 (+0)`, **`new_or_changed=[]`**.
- **XE-LPG:** `XE_LPG_SYN_OK` (`icpx -fsycl -fsyntax-only -DB70_XE_LPG`).
- **Dual Read-Only Audits (ALL P1 + clean P2 folded):**
  - **Codex Astra 6.3 `high` (`/tmp/w2ae_astra_audit.log`):** `0 P0, 1 P1, 6 P2`.
  - **Carbon Pro (`5298ca5c`):** `PASS_WITH_FIXES`, `0 P0, 2 P1, 7 P2`.
  - **Folded:** `StepKCalib::score_k()` survival product (`surv *= p_acc[j][b]`), individual `draft_ms`/`verify_ms >= 0` finite checks, smoothed `c` propagation, `cur_in_cands` hysteresis, `ema_rate` float clamp before `int(...)`, counter saturation, transactional `head_`/`prev_` allocation (`swap` together), `out.count < 1` empty-hit guard without state mutation, `stay_len <= enter_len`, `apply_spec_policy()` mode/DDTree/gear eligibility, explicit `--spec` bypass cap.
- **Verification Suites:**
  - `test_muse_2ae_policy_bypass_cpu`: **`519/519 PASS`** (`0.027 us/probe` on 64K history, 0 warnings).
  - `test_muse_2o_ddtree_graft_cpu`: **`3082/3082 PASS`**.
  - `test_muse_2l_exact_prefill_gpu` (`/tmp/w2ae_2l_ze.json`): `22` kernels, `0/0/0` spills/private/thread-buffers; **`7604/7604 PASS`** (`65,076,160` NaN checks) across all 4 env configs (default, `B70_MUSE_EXACT_TEAM_Q5_V3=0`, `B70_MUSE_EXACT_TEAM_V3=0`, `B70_MUSE_EXACT_TEAM_V2=0`).

---

## 2. Live Card-0 Verification (`WAVE2AE_LIVE_ALL_PASS`, `TOTAL_NEW_GPU_FAULTS=0`, `DMESG_NEW_FAULTS=0`)

### Track A — ExactTeam `Q6_K` `XHint` Fix & `B70_MUSE_EXACT_TEAM_Q5_V3` (`--mode lossless --kv f16`, `5/5` golden SHAs exact)

| Case | `v3_0` (V2) | `v3_1_q5_1` (default) | `v3_1_q5_0` (`Q5_V3=0`) |
|---|---:|---:|---:|
| `P2048_prose` | `2602.70 ms` (`786.88 tok/s`) | `2556.64 ms` (`801.15 tok/s`, `+1.81%`) | **`2551.36 ms` (`802.71 tok/s`, `+2.01%`)** |
| `P4096_prose` | `5199.88 ms` (`787.74 tok/s`) | `5167.05 ms` (`792.72 tok/s`, `+0.63%`) | **`5106.26 ms` (`802.15 tok/s`, `+1.83%`, `-93.6 ms`)** |

**Exact `P4096_prose` buckets (ms/chunk):**
- `gate_up`: `144.716` → `146.273` → `145.570`
- `down`: `94.355` → `93.874` → **`92.785`**
- `qkv_gate`: `43.719` → `41.620` → **`40.486`**
- `wo`: `18.248` → `16.723` → **`16.254`**
- `attention`: `12.043` → `12.563` → `12.229`

**Wave-2AF instant win flagged:** flipping `team_q5_v3()` default to `0` delivers an immediate **`+1.2%`** (`792.72 → 802.15 tok/s`) on `P4096_prose` with zero kernel changes!

### Track B — `WindowBypassPolicy` & `StepKCalib` (both opt-in default `0`)

- **`WindowBypassPolicy` (`B70_MUSE_PL_BYPASS=1`, `3966`-tok copy prompt, Lossless):**
  - **`100% 0-ULP` bit-identical** (`9291a16f7cf8` == `9291a16f7cf8`).
  - `93.64 → 93.87 tok/s`, **`bypass=13/191/183`** (95.8% accept rate; 13 of 20 steps completely skipped the drafter!).
- **`StepKCalib` (`B70_MUSE_STEPK_CALIB=1`):**
  - Live measured `stepk_ms` across gears `{3, 7, 15}` = **`46.47 / 46.38 / 46.90 ms`** (only `+1.3%` wall cost for 5× more proposals on DRAM-bound `UD-Q5_K_XL`).
  - Balanced (`code`/`math`/`prose`): `stepk0` `97.88 / 185.71 / 59.80` vs `stepk1` `84.56 / 172.80 / 62.16` (got stuck at `K=7` for `56/58` steps on `code`).
  - Speed (`code`/`math`/`prose`): `stepk0` `94.58 / 172.88 / 61.86` vs `stepk1` `85.90 / 173.06 / 61.91`.
  - **Decision:** keep `B70_MUSE_STEPK_CALIB=0` default (`K=15` dominates on `UD-Q5_K_XL`).

### Regressions & Safety

- `df2_spd_k3 / k7 / k15` (`math`): `68.33 / 114.44 / 178.94 tok/s`.
- `df2_ll_s15` (`math_g128`): `41873888adcf` (`86.67 tok/s`).
- `q8_p32k` (`HYBRID_KV=1, HOST_EMBED=1`, `q8_0` lossy KV): `495989c4e978` (`1770.4 tok/s`).
- Safety: `O mode 0/1/0/2/0` ×5 all `14e42e803951`, `code64=874876ba89b7`, `cli_391=true`.
