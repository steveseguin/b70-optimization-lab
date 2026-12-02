# Inkling-2-Mini UD-IQ4_XS — Own Xe Runtime Measurements (2026-12-02, Mega-Win #56)

Measured on host `steve-TURIND8-2L2T` (6× Intel Arc Pro B70 32 GiB, Intel oneAPI 2026.1, Linux, `xe` driver) at production commits **`ba7e2d95ad` (`ink_run`, Mega-Win #56)**, **`ad89ab4faf` (`server.py`, Win #48)**, and **`586f898204` (`ink_run_multi`, Win #43)** — **`ZERO_CANDIDATE_SPILLS` (all new kernels `0 B priv & 0 B spill` in production `zeinfo` audit), `15/15 check-exact.sh` (`426/426` s5 & p300 dumps, `51,214,848 B` haiku logits bit-identical, `code` `108.46 tok/s`, `haiku` `103.63 tok/s`, `4 seqs` `184.6 tok/s`), `11/11` `1×`/`TP=2`/`TP=4` `0-ULP` parity (`Win56 == Baseline == All-3-Off == Win55`, `Plain == DF2 == DSpark` on `TP=2` & `TP=4`), `183/183` pre-GPU static audits incl. Opus #169, `ZERO_GPU_FAULTS`**:
- **`ink_run` (Mega-Win #56, `ba7e2d95ad`):** `/home/steve/inkling-serve/bin/ink_run`, SHA-256 `3de10438be984da7acafc241017afbe4e3196828147c194108fb5999146e4b1c` (`138 MiB`, rollbacks `ink_run.win55` + `ink_run.win19`) — combines 3 clean-sweep `0-ULP` levers on top of Wins #34–#55: **Win #56A** (`src/df2_inj_gemv.hpp`, `INK_DF2_INJ_GEMV=1`) register-only `Q8PR2Il4K<M>` (`M ∈ [4..8]`, `1,024 B → 0 B` private stack, eliminating `102.50 MB` private traffic per `M=8` DFlash2 injection; `116/116` FMA & NO_FMA exact); **Win #56B** (`src/xmx_slm_gu_1bar.hpp`, `INK_SLM_GU_1BAR=1`) 1-barrier dual-branch SLM `XSmall3SlmGu1BarK` for `scnt <= 4` inside `4,608 B` SLM (`−405,504` WG barriers/step on `1×B70`; `84/84` FMA & NO_FMA exact); and **Win #56C** (`src/mix_live_nopriv.hpp`, `INK_MIX_NOPRIV=1`) zero-C-array `MixLiveNoPrivK` (`7,680 B → 0 B` private stack across all 16 kernels, `−4.43 MB/step`, `mix_out −35.6%`, `mix_norm −16.9%`; `54/54` FMA & NO_FMA exact).
- **`server.py` (Win #48, `ad89ab4faf`):** `/home/steve/inkling-serve/server.py`, SHA-256 `b7dd2a150567ed634578835474704fa172be72b282f1ae1e57272be0d837aeb7` — native `"tp4": true, "cards": [[0, 1, 2, 3]]` + `@@TP4` handshake and quad-card lock in `scripts/on-card.sh`.
- **`ink_run_multi` (Win #43, `586f898204`):** `/home/steve/inkling-serve/bin/ink_run_multi`, SHA-256 `1b03b1665edfe7007e851108423d36e2a9c8b80d5ee44d317024a157d0d44cd6` — unchanged (`#ifndef INK_WIDE_MULTI` isolated, `0 B` impact).

Step-by-step build and usage guide (including `4×B70 TP=4` up to 2M ctx, `2×B70 TP=2` up to 1M ctx, and DFlash2 vs DSpark selection): [`experiments/own-xpu-runtime/inkling2/QUICKSTART.md`](../../experiments/own-xpu-runtime/inkling2/QUICKSTART.md).

## 1. Realistic Cold 12-Prompt Suite (`1×B70`, `2×B70 TP=2`, & `4×B70 TP=4`, OpenAI `/v1/chat/completions`, 512-Token Cap)

Eight fresh OpenAI-compatible server processes (`serve/server.py` + `ink_run`, `ctx_tiers=[65536]`, `INK_SERVE_SNAP=0`, empty cache library, `--model inkling-2-mini-chat`, `--return-token-ids`, `--require-natural-eos`, `--max-tokens 512`) — six `1×B70` servers (2 Plain, 2 DSpark, **2 Mega-Win #56 DFlash2 servers**), **1 Mega-Win #56 `2×B70 TP=2` server**, and **1 Mega-Win #56 `4×B70 TP=4` server (`ba7e2d95ad`, `0.0%` idle CPU)** — **setting ALL-TIME RECORDS ON EVERY TOPOLOGY (FIRST 250+ `4×B70` CB100 / FIRST 200+ full / FIRST 190+ wall, FIRST 230+ `2×B70` CB100, `181.49` `1×B70` CB100!)**. Every request verified `cached_tokens == 0` (`12/12`), `realistic_final_gate.passed == true`, and **0 GPU fault lines** in the kernel journal.

| Fresh Server | Mode | Class-Balanced 1–100 (tok/s) | Median 1–100 (tok/s) | Full After-TTFT Median (tok/s) | Wall Median (tok/s) | Median TTFT (ms) | Evidence |
|---|---|---:|---:|---:|---:|---:|---|
| Server 1 (card 0) | Plain 1× B70 (Win #35) | **103.67** | 103.67 | 102.84 | 98.36 | 223.5 | [realistic-plain-server1-c0.json](realistic-plain-server1-c0.json) |
| Server 2 (card 2) | Plain 1× B70 (Win #35) | **102.94** | 102.95 | 102.30 | 97.88 | 223.3 | [realistic-plain-server2-c2.json](realistic-plain-server2-c2.json) |
| Server 1 (card 1) | DSpark (`INK_SPEC=7`, Win #35) 1× B70 | **138.59** | 139.37 | 122.73 | 116.31 | 225.3 | [realistic-dspark-server1-c1.json](realistic-dspark-server1-c1.json) |
| Server 2 (card 3) | DSpark (`INK_SPEC=7`, Win #35) 1× B70 | **141.44** | 142.20 | 125.10 | 118.59 | 224.7 | [realistic-dspark-server2-c3.json](realistic-dspark-server2-c3.json) |
| **Server 1 (card 1)** | **DFlash2 (`INK_SPEC=7`, Mega-Win #56) 1× B70** (`6.56 s` boot) | **178.16** | **179.59** | **146.37** | **137.01** | **229.0** | [realistic-dflash2-server1-c1.json](realistic-dflash2-server1-c1.json) ([health](health-dflash2-c1.json)) |
| **Server 2 (card 3)** | **DFlash2 (`INK_SPEC=7`, Mega-Win #56) 1× B70** (`6.55 s` boot) | **181.49** | **182.73** | **149.46** | **139.74** | **226.2** | [realistic-dflash2-server2-c3.json](realistic-dflash2-server2-c3.json) |
| **TP=2 Server (cards 0+1)** | **DFlash2 (`INK_TP2=0,1`, Mega-Win #56) 2× B70 TP=2** (`13.53 s` boot) | **230.52** | **224.57** | **178.84** | **166.98** | **166.7** | [realistic-dflash2-tp2-c01.json](realistic-dflash2-tp2-c01.json) ([health](health-dflash2-tp2-c01.json)) |
| **TP=4 Server (cards 0–3)** | **DFlash2 (`INK_TP4=0,1,2,3`, Mega-Win #56) 4× B70 TP=4** (`17.70 s` boot) | **253.09** | **258.92** | **201.34** | **190.32** | **138.0** | [realistic-dflash2-tp4-c0123.json](realistic-dflash2-tp4-c0123.json) ([health](health-dflash2-tp4-c0123.json)) |

**Exactness & invariance notes:**
- **`1×B70` (6 servers, 100% bit-identical):** All **12/12 prompts × 512 generated tokens (6,144 tokens per server)** produced **100% identical `token_ids` and `output_sha256`** across Plain, DSpark, **Mega-Win #56 DFlash2** (Server 2 c3 **NEW `1×B70` REALISTIC RECORDS: `181.49` CB100 / `182.73` med100 / `149.46` full / `139.74` wall**, `226.2 ms` TTFT, `6.55 s` boot; Server 1 c1 **NEW `1×B70 c1` RECORDS: `178.16` CB100 / `179.59` med100 / `146.37` full / `137.01` wall**, `229.0 ms` TTFT, `6.56 s` boot), and all prior `1×B70` baselines.
- **`2×B70 TP=2` & `4×B70 TP=4` (opt-in `INK_TP2` / `INK_TP4`):** `0-ULP` batch-invariant within each TP topology (`11/11` `Win56 == Baseline == All-3-Off == Win55`, `Plain == DF2 == DSpark` on both `TP=2` & `TP=4`; `haiku 64t` vs `1×B70`: `mean = 2.79e-4` TP=2 / `3.18e-4` TP=4, `65/65` greedy IDs identical). Mega-Win #56 sets **NEW ALL-TIME RECORDS** on BOTH **`4×B70 TP=4`** (**`253.09` CB100 [FIRST 250+!], `258.92` med100, `201.34` full [FIRST 200+!], `190.32` wall [FIRST 190+!]**, `138.0 ms` TTFT, `0.0%` idle CPU) and **`2×B70 TP=2`** (**`230.52` CB100 [FIRST 230+!], `224.57` med100, `178.84` full, `166.98` wall**, `166.7 ms` TTFT).

## 2. Uncached Reading-Rate & TTFT Probe (`1,933` Input Tokens, `cached_tokens == 0`)

Captured on Batch 1 servers (`INK_SERVE_SNAP=0`, empty cache library, `text_identical == true`, [prefill-512-probe.json](prefill-512-probe.json)):

| Mode | Prompt Tokens | Cached Tokens | Wall TTFT (s) | Reading Rate (prompt / TTFT) | Engine Read Rate (tok/s) |
|---|---:|---:|---:|---:|---:|
| Plain (card 0) | 1,933 | 0 | 1.1432 | **1,690.8 tok/s** | **1,729.0 tok/s** |
| DSpark (card 1) | 1,933 | 0 | 1.2204 | **1,584.0 tok/s** | **1,596.2 tok/s** |

## 3. Verified LocalMaxxing Submissions (`lmx v0.1.69`, `verifiedRun: true`, `78/78` APPROVED)

All 78 canonical benchmark runs submitted against `serve/server.py` (`INK_SERVE_SNAP=0`, `engineName: "custom"`) passed LocalMaxxing verification (`status: APPROVED`, `verifiedRun: true`, `issues: []`). *(Mega-Win #56 smashes the all-time **`2×B70 TP=2 reasoning-v1`** record at **`253.9 tok/s`** — **FIRST EVER 250+ `2×B70`!** — alongside `271.9` `4×B70` `reasoning-v1` and `198.2` `1×B70 c3` on both `reasoning-v1` & `code-v1`; earlier peak runs are retained below.)*

| Configuration | Commit | Canonical Prompt | Output (tok/s) | Prefill (tok/s) | TTFT (ms) | Spec Stats / Submission ID |
|---|---|---|---:|---:|---:|---|
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #56)** | `ba7e2d95ad` | `reasoning-v1` (1024t) | **271.9** | 1,130.6 | 261.82 | `tokSTotal 327.5` · `cmx5dbjp5008do901gmtf83ly` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #56)** | `ba7e2d95ad` | `code-v1` (1024t) | **242.0** | 1,011.2 | 240.89 | `tokSTotal 283.9` · `cmx5dbxgz008go901tyrg9a4u` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #56)** | `ba7e2d95ad` | `reasoning-v1` (1024t) | **253.9** | 999.1 | 294.84 | **NEW ALL-TIME `2×B70 TP=2` RECORD — FIRST 250+ (`tokSTotal 304.7`)!** · `cmx5d9n5d0086o901grw3lstu` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #56)** | `ba7e2d95ad` | `code-v1` (1024t) | **241.3** | 875.8 | 275.19 | `tokSTotal 279.9` · `cmx5da1w00089o901fvszwsh3` |
| **1× B70 (c3) · DFlash2 (`INK_SPEC=7`, Mega-Win #56)** | `ba7e2d95ad` | `reasoning-v1` (1024t) | **198.2** | 792.4 | 371.64 | `tokSTotal 238.1` · `cmx5d7l39007yo901uefyftkx` |
| **1× B70 (c3) · DFlash2 (`INK_SPEC=7`, Mega-Win #56)** | `ba7e2d95ad` | `code-v1` (1024t) | **198.2** | 688.1 | 350.75 | `tokSTotal 229.3` · `cmx5d840f0081o9012wew3mcv` |
| **1× B70 (c1) · DFlash2 (`INK_SPEC=7`, Mega-Win #56)** | `ba7e2d95ad` | `reasoning-v1` (1024t) | **186.7** | 774.5 | 380.44 | `tokSTotal 225.2` · `cmx5d5f39007ro901kqn2iuzu` |
| **1× B70 (c1) · DFlash2 (`INK_SPEC=7`, Mega-Win #56)** | `ba7e2d95ad` | `code-v1` (1024t) | **181.9** | 680.8 | 357.63 | `tokSTotal 212.3` · `cmx5d5xem007uo901uo0rqekr` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #55)** | `9720f0f6c9` | `reasoning-v1` (1024t) | **277.4** | 1,128.3 | 259.69 | **NEW ALL-TIME 1024t DECODE RECORD (`+6.7` vs Win #48 `270.7`, `tokSTotal 334.5`)!** · `cmx5b37jh0063o901kx5s9mkt` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #55)** | `9720f0f6c9` | `code-v1` (1024t) | **261.8** | 1,029.0 | 238.74 | `tokSTotal 305.3` · `cmx5b3kqc0066o901kdqqe5g5` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #55)** | `9720f0f6c9` | `reasoning-v1` (1024t) | **249.3** | 998.9 | 294.28 | **NEW ALL-TIME `2×B70 TP=2 reasoning-v1` RECORD (`tokSTotal 299.8`)!** · `cmx5b1avr005wo9012n691st7` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #55)** | `9720f0f6c9` | `code-v1` (1024t) | **242.2** | 878.6 | 275.23 | `tokSTotal 281.5` · `cmx5b1pha005zo901ey64nhnc` |
| **1× B70 (c3) · DFlash2 (`INK_SPEC=7`, Mega-Win #55)** | `9720f0f6c9` | `reasoning-v1` (1024t) | **196.1** | 795.5 | 372.08 | `tokSTotal 236.0` · `cmx5az7vt005po901jlfrwjoc` |
| **1× B70 (c3) · DFlash2 (`INK_SPEC=7`, Mega-Win #55)** | `9720f0f6c9` | `code-v1` (1024t) | **172.5** | 685.2 | **349.99** | **NEW `1×B70 code-v1` TTFT RECORD (`tokSTotal 201.4`)!** · `cmx5azqtj005so901ihroo5m7` |
| **1× B70 (c1) · DFlash2 (`INK_SPEC=7`, Mega-Win #55)** | `9720f0f6c9` | `reasoning-v1` (1024t) | **190.2** | 776.9 | 379.69 | `tokSTotal 229.0` · `cmx5ax1ob005io901ktbqq3xq` |
| **1× B70 (c1) · DFlash2 (`INK_SPEC=7`, Mega-Win #55)** | `9720f0f6c9` | `code-v1` (1024t) | **172.3** | 675.0 | 354.79 | `tokSTotal 200.9` · `cmx5axkzy005lo901z3f8unlr` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #54)** | `ddd54face1` | `reasoning-v1` (1024t) | **263.0** | 1,126.1 | 260.35 | `tokSTotal 317.1` · `cmx56mgl90051o901r9d991zh` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #54)** | `ddd54face1` | `code-v1` (1024t) | **252.1** | **1,031.4** | 239.49 | **NEW ALL-TIME `code-v1` PREFILL RECORD (`tokSTotal 294.8`)!** · `cmx56mtbi0054o901692zou4v` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #54)** | `ddd54face1` | `reasoning-v1` (1024t) | **242.3** | 1,004.8 | 293.58 | `tokSTotal 292.1` · `cmx56kieb004uo9019c0g4ckm` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #54)** | `ddd54face1` | `code-v1` (1024t) | **233.8** | 876.5 | 276.11 | `tokSTotal 272.1` · `cmx56kx2q004xo9016mdo1zoi` |
| **1× B70 (c3) · DFlash2 (`INK_SPEC=7`, Mega-Win #54)** | `ddd54face1` | `reasoning-v1` (1024t) | **195.3** | 789.5 | 371.63 | `tokSTotal 234.9` · `cmx56ih0i004no9010cqhp9e5` |
| **1× B70 (c3) · DFlash2 (`INK_SPEC=7`, Mega-Win #54)** | `ddd54face1` | `code-v1` (1024t) | **189.9** | **689.6** | 351.00 | **NEW `1×B70 code-v1` PREFILL RECORD (`tokSTotal 220.6`)!** · `cmx56iyyc004qo9019954t26k` |
| **1× B70 (c1) · DFlash2 (`INK_SPEC=7`, Mega-Win #54)** | `ddd54face1` | `reasoning-v1` (1024t) | **192.7** | 780.9 | 380.33 | `tokSTotal 232.1` · `cmx56g9zr004go901p5ag6n85` |
| **1× B70 (c1) · DFlash2 (`INK_SPEC=7`, Mega-Win #54)** | `ddd54face1` | `code-v1` (1024t) | **182.5** | 680.3 | 358.68 | `tokSTotal 212.7` · `cmx56gszy004jo9016okpy3bx` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #53)** | `885aa4e7f9` | `code-v1` (1024t) | **268.2** | **1,030.2** | **235.70** | **NEW ALL-TIME `code-v1` 1024t (`+13.7`) & PREFILL RECORD (`tokSTotal 312.3`)!** · `cmx517bh1002zo901d6siwuga` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #53)** | `885aa4e7f9` | `reasoning-v1` (1024t) | **262.2** | **1,151.4** | **256.20** | **NEW ALL-TIME PREFILL & `reasoning-v1` TTFT RECORD (`tokSTotal 317.2`)!** · `cmx516yft002wo901l77hmqet` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #53)** | `885aa4e7f9` | `reasoning-v1` (1024t) | **244.5** | 1,008.4 | 292.39 | `tokSTotal 294.8` · `cmx5154hg002po9011lvwjzvy` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #53)** | `885aa4e7f9` | `code-v1` (1024t) | **235.8** | 887.2 | 274.25 | `+5.5` vs Win #52 (`tokSTotal 274.9`) · `cmx515k68002so901jb7ofot9` |
| **1× B70 (c3) · DFlash2 (`INK_SPEC=7`, Mega-Win #53)** | `885aa4e7f9` | `code-v1` (1024t) | **198.6** | **688.4** | **350.13** | **NEW ALL-TIME `1×B70 code-v1` 1024t (`+8.4`) & TTFT RECORD (`tokSTotal 230.1`)!** · `cmx513o8v002lo901x6x7hqvh` |
| **1× B70 (c3) · DFlash2 (`INK_SPEC=7`, Mega-Win #53)** | `885aa4e7f9` | `reasoning-v1` (1024t) | **181.7** | 794.0 | 371.95 | `tokSTotal 219.6` · `cmx51368t002io9015z6qyslv` |
| **1× B70 (c1) · DFlash2 (`INK_SPEC=7`, Mega-Win #53)** | `885aa4e7f9` | `reasoning-v1` (1024t) | **191.5** | 778.7 | 378.85 | `tokSTotal 231.1` · `cmx510ysv002bo9013js90jnr` |
| **1× B70 (c1) · DFlash2 (`INK_SPEC=7`, Mega-Win #53)** | `885aa4e7f9` | `code-v1` (1024t) | **186.1** | 675.8 | 358.09 | `+12.0` vs Win #52 c1 (`tokSTotal 216.5`) · `cmx511hu9002eo901kawzcvjt` |
| **1× B70 (c3) · DFlash2 (`INK_SPEC=7`, Mega-Win #52)** | `dde107901b` | `reasoning-v1` (1024t) | **198.7** | **798.2** | **372.25** | **NEW ALL-TIME `1×B70` 1024t RECORD (`+7.1` vs Win #51, `tokSTotal 239.2`)!** · `cmx4t48nm000foh01j43sen49` |
| **1× B70 (c3) · DFlash2 (`INK_SPEC=7`, Mega-Win #52)** | `dde107901b` | `code-v1` (1024t) | **187.9** | 679.3 | **355.43** | `tokSTotal 218.5` · `cmx4t4t1n000ioh014dqsa1fj` |
| **1× B70 (c1) · DFlash2 (`INK_SPEC=7`, Mega-Win #52)** | `dde107901b` | `code-v1` (1024t) | **174.1** | **681.5** | 356.58 | `+5.9` vs Win #51 c1 (`tokSTotal 203.3`) · `cmx4t2kv3000boh01bd8c2x5z` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #52)** | `dde107901b` | `reasoning-v1` (1024t) | **249.2** | 1,010.6 | 292.89 | **NEW ALL-TIME `2×B70 TP=2` RECORD (`+5.8` vs Win #51, `tokSTotal 299.9`)!** · `cmx4t69xp000moh01n4y2dpg1` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #52)** | `dde107901b` | `code-v1` (1024t) | **230.3** | 879.1 | **274.14** | `tokSTotal 268.2` · `cmx4t6pu7000poh01mwffud18` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #52)** | `dde107901b` | `code-v1` (1024t) | **249.7** | **1,028.9** | **235.14** | **NEW ALL-TIME `code-v1` PREFILL & TTFT RECORD (`tokSTotal 292.1`)!** · `cmx4t8i53000woh01bkwrvu9b` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #52)** | `dde107901b` | `reasoning-v1` (1024t) | **254.6** | 1,140.1 | 257.87 | `tokSTotal 308.0` · `cmx4t84vm000toh01eg4fxfhn` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #51)** | `2511afcb8e` | `code-v1` (1024t) | **254.5** | **1,023.9** | **236.60** | **ALL-TIME `code-v1` 1024t RECORD (`+22.7` vs Win #48, `tokSTotal 297.8`)!** · `cmx4ltgw70034qp01ws33ofy6` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #51)** | `2511afcb8e` | `reasoning-v1` (1024t) | **265.0** | **1,142.7** | **257.28** | **ALL-TIME PREFILL & TTFT RECORD (`tokSTotal 320.9`)!** · `cmx4lt3c90031qp015mtcicl8` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #51)** | `2511afcb8e` | `code-v1` (1024t) | **249.0** | 881.7 | 274.49 | **NEW TP=2 RECORD (`+26.8` vs Win #47, `tokSTotal 288.8`)!** · `cmx4lrk9p002xqp01d4li4rie` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #51)** | `2511afcb8e` | `reasoning-v1` (1024t) | **243.4** | **1,014.7** | **291.71** | **NEW TP=2 RECORD (`+8.0` vs Win #47, `tokSTotal 293.3`)!** · `cmx4lr5t0002uqp01fimf2tf3` |
| **1× B70 (c3) · DFlash2 (`INK_SPEC=7`, Mega-Win #51)** | `2511afcb8e` | `reasoning-v1` (1024t) | **191.6** | 786.3 | 372.19 | `tokSTotal 230.5` · `cmx4lvos00037qp01ys941b6h` |
| **1× B70 (c1) · DFlash2 (`INK_SPEC=7`, Mega-Win #51)** | `2511afcb8e` | `reasoning-v1` (1024t) | **187.8** | 778.8 | 378.30 | `tokSTotal 226.3` · `cmx4loxh6002nqp01dub0vds3` |
| **1× B70 (c1) · DFlash2 (`INK_SPEC=7`, Mega-Win #51)** | `2511afcb8e` | `code-v1` (1024t) | **168.2** | 677.9 | 356.69 | `tokSTotal 196.4` · `cmx4lph31002qqp01w3xa1jwx` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Win #49+#50A)** | `5c14b86669` | `reasoning-v1` (1024t) | **261.3** | **1,137.8** | **257.51** | `tokSTotal 315.6` · `cmx4g54q0001bqp01x92rtm6l` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Win #49+#50A)** | `5c14b86669` | `code-v1` (1024t) | **224.2** | **1,028.8** | **236.59** | **ALL-TIME CODE PREFILL RECORD (`tokSTotal 264.4`)!** · `cmx4g5ixg001eqp01ez3v0mno` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Win #49+#50A)** | `5c14b86669` | `reasoning-v1` (1024t) | **234.6** | **1,005.8** | **292.52** | `tokSTotal 283.4` · `cmx4g3ach0014qp01ga5tsz4h` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Win #49+#50A)** | `5c14b86669` | `code-v1` (1024t) | **206.4** | 889.5 | 272.06 | `tokSTotal 242.0` · `cmx4g3pwh0017qp01p4pzsxve` |
| **1× B70 · DFlash2 (`INK_SPEC=7`, Win #49+#50A)** | `5c14b86669` | `reasoning-v1` (1024t) | **185.5** | 773.6 | 378.85 | `tokSTotal 223.7` · `cmx4g1a5h000xqp014gf8agol` |
| **1× B70 · DFlash2 (`INK_SPEC=7`, Win #49+#50A)** | `5c14b86669` | `code-v1` (1024t) | **189.0** | 670.4 | 358.93 | `tokSTotal 218.8` · `cmx4g1rsq0010qp01y5gjp9c6` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Win #48)** | `ad89ab4faf` | `reasoning-v1` (1024t) | **270.7** | **1,038.8** | **283.99** | **ALL-TIME 1024t DECODE RECORD (`+15.0%` vs TP=2, `+36.9%` vs 1×B70, `tokSTotal 325.0`)!** · `cmx48hqlv00jhll01j9e872sv` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Win #48)** | `ad89ab4faf` | `code-v1` (1024t) | **231.8** | **975.5** | **246.84** | `tokSTotal 272.1` · `cmx48i4xb00jkll013jl3g61y` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Win #48)** | `ad89ab4faf` | `code-v1` (256t) | **326.3** | **973.1** | **247.66** | **ALL-TIME 256t RECORD (`tokSTotal 482.8`)!** · `cmx48g10c00ikll01itfjs9ri` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Win #48)** | `ad89ab4faf` | `reasoning-v1` (256t) | **316.5** | **1,047.9** | **281.52** | `tokSTotal 506.7` · `cmx48fw5200ihll0134m2m3l4` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Win #47)** | `10490d6e6b` | `reasoning-v1` (1024t) | **235.4** *(peak 237.5)* | **1,003.6** | **292.9** | `tokSTotal 284.7` · `cmx450whv00cpll01km2q2qtj` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Win #47)** | `10490d6e6b` | `code-v1` (1024t) | **222.2** *(peak 239.0)* | — | **272.2** | `tokSTotal 259.4` · `cmx451cbe00csll01qdeefo2f` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Win #46)** | `848861227e` | `reasoning-v1` (1024t) | **227.1** | — | — | `cmx42glxp00b2ll019qha9ljp` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Win #46)** | `848861227e` | `code-v1` (1024t) | **211.4** | — | — | `cmx42h1iy00b5ll01y11rjobg` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Win #45)** | `c2b0520c2a` | `code-v1` (1024t) | **225.1** *(peak 246.2)* | — | — | `cmx3zmwtr004wll01vpznbhue` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Win #45)** | `c2b0520c2a` | `reasoning-v1` (1024t) | **224.7** *(peak 235.1)* | — | — | `cmx3zmv7f004tll01aulw13m9` |
| **1× B70 · DFlash2 (`INK_SPEC=7`, Win #44)** | `d45cfe8a7f` | `reasoning-v1` (1024t) | **197.7** | 794.3 | 371.41 | **`+10.0` vs Win #39 · `107.4%` BW-norm eff vs #1 Blackwell RTX PRO 6000!** · `cmx3vxaw5000tll01qtgp73zm` |
| **2× B70 Split (cut 25, 1M) · DFlash2 (Win #44)** | `d45cfe8a7f` | `reasoning-v1` (1024t) | **191.7** *(peak 192.5)* | 848.8 | 348.75 | `cmx3vycra000wll01q6xnaxjs` |
| **1× B70 · DFlash2 (`INK_SPEC=7`, Win #44)** | `d45cfe8a7f` | `code-v1` (1024t) | **189.0** *(peak 191.7)* | 682.1 | 354.78 | `cmx3vwsv4000qll01lnzwjysy` |
| **1× B70 · DFlash2 (`INK_SPEC=7`, Win #44)** | `d45cfe8a7f` | `code-v1` (256t) | **230.9** *(peak 231.6)* | 686.8 | 353.51 | `cmx3vu4hz000cll01poy2r101` |
| **2× B70 Split (cut 25, 1M) · DFlash2 (Win #44)** | `d45cfe8a7f` | `reasoning-v1` (256t) | **229.5** | 854.9 | 347.42 | `cmx3vux5e000lll014arvm16m` |
| **1× B70 · DFlash2 (`INK_SPEC=7`, Win #44)** | `d45cfe8a7f` | `reasoning-v1` (256t) | **219.2** *(peak 241.3)* | 793.5 | 370.49 | `cmx3vu9hy000fll0161kzgx5o` |
| **2× B70 Split (cut 25, 1M) · DFlash2 (Win #39)** | `0cafe6a303` | `reasoning-v1` (1024t) | **191.2** | 850.5 | 348.0 | `cmx3hia1o00agny01ze2vupi6` |
| **1× B70 · DFlash2 (`INK_SPEC=7`, Win #39)** | `0cafe6a303` | `code-v1` (1024t) | **190.2** | 688.7 | 351.2 | `cmx3hcy5l007vny019r7jfya3` |
| **1× B70 · DFlash2 (`INK_SPEC=7`, Win #39)** | `0cafe6a303` | `reasoning-v1` (1024t) | **187.7** | 791.9 | 371.6 | `cmx3hdgm80089ny01s63ytlvc` |
| **1× B70 · DFlash2 (`INK_SPEC=7`, Win #36)** | `a3518b1dfb` | `code-v1` (1024t) | **181.8** *(peak 187.9)* | 684.6 | 352.0 | `78.1%` acc, `3.724` meanLen · `cmx39koeq0026ny01slozp0z3` |
| **1× B70 · DFlash2 (`INK_SPEC=7`, Win #36)** | `a3518b1dfb` | `reasoning-v1` (1024t) | **180.5** *(peak 183.7)* | 791.7 | 370.4 | `73.8%` acc, `3.657` meanLen · `cmx39l7ok0029ny01pu7mdteq` |
| **2× B70 Split (cut 25, 1M) · DFlash2 (Win #36)** | `a3518b1dfb` | `reasoning-v1` (1024t) | **171.6** *(peak 178.2)* | 845.3 | 348.1 | `74.6%` acc, `3.531` meanLen · `cmx39lxjr002cny01x32heuru` |
| **1× B70 · DSpark (`INK_SPEC=7`, Win #35)** | `53a779e27e` | `code-v1` (1024t) | **174.1** | 700.0 | 343.4 | `cmx31qg420008ny01gis9m6kb` |
| **1× B70 · DSpark (`INK_SPEC=7`, Win #35)** | `53a779e27e` | `reasoning-v1` (1024t) | **170.0** | 802.3 | 367.25 | `cmx31qgda000bny010obvsj2l` |
| **1× B70 · Plain (Win #35)** | `53a779e27e` | `reasoning-v1` (1024t) | **100.5** | 819.3 | 360.08 | `cmx31qgkc000fny01kv16x3eh` |
| **2× B70 Split (cut 25, 1M) · DSpark (Win #35)** | `53a779e27e` | `reasoning-v1` (1024t) | **159.7** | 861.1 | 342.58 | `cmx31qgrj000jny01nvcwtxmp` |

## 4. Direct Engine, `4×B70 TP=4` / `2×B70 TP=2`, Drafter Tradeoff, High-Concurrency (`c=1..64`) & Multi-Card Scaling Summary

Full chronological measurements, concurrency × context matrices (`llm-decode-bench v0.7.7`), and bit-exactness gates (`15/15` `check-exact.sh` + `426/426` tensor dumps + `183/183` pre-GPU static audits incl. Opus #169 + `11/11` `0-ULP` `1×`/TP=2/TP=4 parity + `25/25` `bench_c32.py` wide oracle `IDENTICAL` ALL PASS, `ZERO_GPU_FAULTS`) live in [`experiments/own-xpu-runtime/inkling2/QUICKSTART.md`](../../experiments/own-xpu-runtime/inkling2/QUICKSTART.md), [`experiments/own-xpu-runtime/inkling2/SCOREBOARD.md`](../../experiments/own-xpu-runtime/inkling2/SCOREBOARD.md), and [`experiments/own-xpu-runtime/inkling2/data/scoreboard.csv`](../../experiments/own-xpu-runtime/inkling2/data/scoreboard.csv):

- **Symmetric Lockstep `4× B70 TP=4` (`INK_TP4=0,1,2,3`, Win #48–Mega-Win #56 `ba7e2d95ad`, `INK_TP_NFF_SPLIT=1` + `INK_TP_DOWN_COMBINE=1` + `#56A/#56B/#56C`, zero P2P/pinned memory, `0.0%` idle CPU, `ZERO_GPU_FAULTS`):**
  - **`code 320t` (`ctx=4096`):** **`327.54 tok/s`** ABBAAB (**peak `328.78` NEW ALL-TIME RECORD >328!**, `+2.90%` vs Win #55 `318.30`; `DSpark code256` **`232.10 / pk 232.49`** `+3.05%` [Win #55 `235.24`]; `M=8` `264.16 / pk 264.66`; `M=1 code128` **`114.72 / pk 114.92`** `+5.39%` **NEW ALL-TIME M=1 RECORD!**), `9.31 / 9.04 GiB` base (`10.00 GiB` w/ DF2).
  - **`haiku 64t` (`ctx=2048`):** **`223.29 tok/s`** DFlash2 (Plain `101.10`, DSpark `162.04`), **`7.01 / 6.74 GiB` base (`7.64 GiB` w/ DF2, `23.75 GiB` free/card!)**.
  - **`long 3127t→768t` (`ctx=4096`):** **`1,524.1 tok/s`** 3K prefill, **`165.08 tok/s`** (**`pk 166.04` NEW ALL-TIME RECORD**, `+1.75%` Mega-Win #56 `BIT_EXACT`) DFlash2 / **`218.44 tok/s`** DSpark (Plain `97.86`).
  - **`36K` (`n36k`, `ctx=40960`, `ub=4096`):** **`167.49 tok/s`** decode, **`1,506.2 tok/s`** prefill (**`+36.9%` Win #49**), `10.96 / 10.00 GiB` VRAM (`20.42 GiB` free).
  - **`60K` (`n60k`, `ctx=65536`, `ub=4096`):** **`339.78 tok/s`** decode (`91.5%` accept, `6.54 tok/check`), `1,115.3+ tok/s` prefill, `11.19 / 10.22 GiB` VRAM (`20.21 GiB` free).
  - **`100K` (`n100k`, `ctx=106496`, `ub=2048`):** **`299.95 tok/s`** decode (`6.07 tok/check`), **`1,442.0 tok/s`** prefill (**`+32.9%` Win #49**, `92.15 s → 69.35 s`, **`−22.8 s` saved**!), **`8.90 / 8.01 GiB` VRAM (`22.50 GiB` free/card!)**.
  - **`1M` (`ctx=1,048,576`, `ub=512`):** **`13.63 / 13.36 GiB` VRAM (`18.01 GiB` free/card!)**.
  - **`2M` (`ctx=2,097,152`, `ub=512`):** **LIVE-VERIFIED on `4×B70 32 GB`** — **`21.73 / 21.46 GiB` base (`22.30 GiB` w/ DF2, `9.10 GiB` free/card!)**, **`214.14 tok/s`** 8t decode smoke!
- **Symmetric Lockstep `2× B70 TP=2` (`INK_TP2`, Win #47–Mega-Win #56 `ba7e2d95ad`, `INK_TP_NFF_SPLIT=1` + `INK_TP_DOWN_COMBINE=1` + `#56A/#56B/#56C`, `0.0%` idle CPU):**
  - **`code 320t` DFlash2:** **`293.71 / peak 294.19 tok/s`** (Win #55 peak; Mega-Win #56 ABBAAB **`291.76 / pk 292.43`** `+0.90%`, `BIT_EXACT`; `M=1 code128` **`113.37 / pk 113.46`** `+1.38%` [Win #55 `114.39/114.41`]; `DSp code256` **`213.62 / pk 214.48`** `+0.60%` [Win #55 `216.44`]; `M=8` `231.26 / pk 232.62`), `10.63 / 10.45 GiB` VRAM.
  - **`long 3127t→768t` DFlash2:** **`170.84 tok/s`** (**peak `171.31`**), `12.94 / 12.76 GiB` VRAM.
  - **`36K` / `60K` / `100K` / `1M`:** `36K` **`225.51 tok/s`** (`1,725.9` pref), `60K` **`202.30 tok/s`** (`1,615.0` pref), `100K` **`196.36 tok/s`** (`1,484.6` pref, `15.97 GiB`/card), and **live `1M`** (`2.45 s` load, `25.81 GiB` / `5.59 GiB` free, `159.68 tok/s`).
- **Single-card (`1× B70`) direct decode (Mega-Win #51–#56 `ba7e2d95ad`, `6.19 s` fastest `1×B70` boot):**
  - **`code 319t`–`320t` (full EOS):** Plain **`107.96 / pk 108.02 tok/s`** (c1 `+1.50%` Mega-Win #56 **NEW `1×B70` M=1 RECORD**; c3 `check-exact` **`108.46`** `code` / `103.63` `haiku`) | DSpark **189.90 tok/s** (c0; c1 `code256` `179.46`) | **DFlash2 `241.49 tok/s`** (c0 Win #51; **Mega-Win #56 c1 `238.20 / pk 238.22`** `+0.84%`, `M=8` `185.31`).
  - **`haiku`:** DSpark **132.17 tok/s** (`64t`) | **DFlash2 `186.68 tok/s`** (`haiku` c1, `180.07` `haiku64` c0).
  - **`long1900` (`< 2K`, inside SWA-2048, Win #36):** DSpark **136.90 tok/s** | **DFlash2 `149.85 tok/s`** (**`+9.5%` vs DSpark**).
  - **`long3127` (`3K → 768t`, summarizing start of doc outside SWA-2048):** **DSpark `175.67 tok/s`** (c0) vs **DFlash2 `134.85 tok/s`** (c0; c1 `127.57`). **`60K` (`n60k`):** Win #47 `kvx=3.85e-6` fix lifted `1×B70` DFlash2 **`68.7 → 168.0 tok/s` (`2.45×`)**!
  - **4-seq shared decode (`INK_SEQS=4`):** **`185.8–187.6 tok/s`** (`check-exact.sh`).
- **Single-card (`1× B70`) prompt reading:** 3K **2,015.2 tok/s**, 31K **1,742.6 tok/s**, 100K **1,207 tok/s** plain / **1,185 tok/s** DSpark, 200K **834 tok/s** plain / **825 tok/s** DSpark.
- **Lossless high-concurrency (`ink_run_multi`, `INK_SPEC=0`, Wins #37/#40/#42/#43 `586f898204`, `25/25` oracle `IDENTICAL`):**
  - **1× B70:** Direct `c=9 @ code/2K` **313.77 tok/s** / `c=9 @ 2K mixed` **400.76 tok/s**, `c=16 @ code/2K` **452.81 / peak 453.13 tok/s** (`28.32/u`), **`c=32 @ code/2K` `662.78 / peak 663.32 tok/s` (`20.73/u`)**, `c=32 @ 1600t/2K` **495.37 / peak 495.41 tok/s** (Win #42 peak `496.22`), **`c=32 @ 3000t/8K` (`INK_RING9=1`) `492.27 / peak 492.57 tok/s`**, Win #37 3K wide prefill **1,622.3 tok/s**; `lmx speed-test matrix run` verified **`596.0 tok/s`** aggregate HTTP SSE decode @ `c=32` and **`1,633 tok/s`** 4K prefill *(LocalMaxxing's matrix submission API currently accepts `vllm`/`sglang` only: `unsupported_matrix_engine: openai_proxy`)*.
  - **2× B70 Data-Parallel (`cards 0+1`, `INK_RING9=1`):** Scales Win #42/#43 `c=32` to **`~1,327 tok/s`** at `c=64 @ code/2K` (beats `2×B70 TP=2` across every ctx at high concurrency); baseline HTTP `llm-decode-bench` (`53a779e27e`) measured `c=32 @ 0` **770.4–808.4 tok/s**, `c=64 @ 0` **1,013.5–1,126.8 tok/s**, `c=32 @ 4K` **610.0–679.8 tok/s**.
  - **2× B70 Split+Wide Pipeline (`INK_SPLIT=24`, `INK_SPLIT_PIPE=1`, `cards [[0,1]]`):** `16K` prefill **2,294 tok/s**, HTTP `c=32 @ 0` **584.7–669.2 tok/s**, `c=32 @ 4K` **447.2–583.1 tok/s**, direct `c=32 @ 8K` (`262K` KV pos) **575.13 tok/s**, `c=32 @ 28K` (`917K` KV pos) **569.84 tok/s**, and `c=32 @ 32K` (**1,048,576** concurrent KV positions!) **366.21 tok/s**.
- **Six-card (`6× B70`, cuts `7,15,23,30,37`) split & shared KV:** 100K prompt **4,793.8 tok/s** plain / **4,568.2 tok/s** DSpark; 200K prompt **3,470.7 tok/s** plain / **3,390.8 tok/s** DSpark; 200K shared decode **65.14 plain / 138.69 DSpark**; **1M needle (1,042,081 tok) DSpark** prompt **891.6 tok/s**, 400t decode **68.59 tok/s** (both hidden facts exact, 0 faults).
