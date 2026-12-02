# Inkling-2-Mini UD-IQ4_XS: Own Xe Runtime on One Intel Arc Pro B70

**Candidate · expert lab replay · lossless bit-exact Xe2 SYCL/ESIMD/XMX engine · OpenAI-compatible HTTP server.**

> **New user? Start with the full step-by-step guide:** [`experiments/own-xpu-runtime/inkling2/QUICKSTART.md`](../../experiments/own-xpu-runtime/inkling2/QUICKSTART.md) (download weights, build `ink_run` & `ink_run_multi`, run 1×/2×/6× B70 CLI & OpenAI HTTP server, concurrency × context matrices).

This recipe builds and runs our standalone C++/SYCL/ESIMD/XMX runtime ([`experiments/own-xpu-runtime/inkling2/`](../../experiments/own-xpu-runtime/inkling2/)) for Unsloth's `UD-IQ4_XS` quantization of Thinking Machines' **Inkling-2-Mini** (26.2B MoE, 5.4B active/token, looped middle layers, up to 530K context on one 32 GiB B70, **live 1M context on `2× B70` (`INK_TP2`)**, **live 2M context on `4× B70` (`INK_TP4`)**, and lossless wide concurrency up to `c=32/card` at **663.32 tok/s**, `c=64` on 2×B70 DP scaling to `~1,327 tok/s`, or `c=32 @ 32K` / `1,048,576` KV positions across `2× B70`), with optional lossless **DFlash2** (Mega-Win #56, `ba7e2d95ad`, `−148.6 MB` VRAM, `kvx=3.85e-6`) or **DSpark Q8_0** speculative decoding (`INK_DRAFT=<gguf> INK_SPEC=7`, auto-detected).

## Lab Measurements, December 2, 2026 (Mega-Win #56: `ink_run` `ba7e2d95ad` + `ink_run_multi` `586f898204`)

The production binaries use commits **`ba7e2d95ad` (`ink_run`, Mega-Win #56)** — combining 3 clean-sweep `0-ULP` levers: **Win #56A** (`INK_DF2_INJ_GEMV=1`, `src/df2_inj_gemv.hpp`) register-only `Q8PR2Il4K<M>` (`1,024 B → 0 B` priv, eliminating `102.50 MB` private traffic per `M=8` DF2 injection, `116/116` FMA & NO_FMA exact), **Win #56B** (`INK_SLM_GU_1BAR=1`, `src/xmx_slm_gu_1bar.hpp`) 1-barrier dual-branch SLM `XSmall3SlmGu1BarK` (`−405,504` barriers/step on `1×B70`, `84/84` exact), and **Win #56C** (`INK_MIX_NOPRIV=1`, `src/mix_live_nopriv.hpp`) zero-C-array `MixLiveNoPrivK` (`7,680 B → 0 B` priv across all 16 kernels, `−4.43 MB/step`, `mix_out −35.6%`, `mix_norm −16.9%`, `54/54` exact) on top of Wins #34–#55 (`ZERO_CANDIDATE_SPILLS` [all new kernels `0 B priv & 0 B spill` in production `zeinfo`], `15/15 check-exact.sh` [`426/426` tensors, `51.2 MB` logits bit-identical, `108.46` c3 `code`], `11/11` `0-ULP` `1×`/`TP=2`/`TP=4` parity, `183/183` pre-GPU static audits incl. Opus #169, `ZERO_GPU_FAULTS`, installed `ink_run` SHA-256 `3de10438be984da7acafc241017afbe4e3196828147c194108fb5999146e4b1c`, `server.py` Win #48 SHA-256 `b7dd2a150567ed634578835474704fa172be72b282f1ae1e57272be0d837aeb7`) — and **`586f898204` (`ink_run_multi`, Win #43)** (`16→16` spills / `0` new spills, `25/25` oracle `IDENTICAL`, installed SHA-256 `1b03b1665edfe7007e851108423d36e2a9c8b80d5ee44d317024a157d0d44cd6`). The package still needs a clean-host rebuild and independent output verification. [Publication manifest](publication-manifest.json)

### Eight-Server Cold 12-Prompt OpenAI Suite (`cached_tokens == 0`, 512-Token Cap, 0 GPU Faults)

| Mode | Fresh Server 1 | Fresh Server 2 | Uncached Reading Probe (1,933 tok / wall TTFT) |
|---|---:|---:|---:|
| **Plain (1× B70, Win #35)** | **103.67 tok/s** (c0, 1–100 class med; 102.84 full) | **102.94 tok/s** (c2, 1–100 class med; 102.30 full) | **1,690.8 tok/s** (1,729.0 engine, TTFT 1.143 s) |
| **DSpark `INK_SPEC=7` (1× B70, Win #35)** | **138.59 tok/s** (c1, 1–100 class med; 122.73 full) | **141.44 tok/s** (c3, 1–100 class med; 125.10 full) | **1,584.0 tok/s** (1,596.2 engine, TTFT 1.220 s) |
| **DFlash2 `INK_SPEC=7` (1× B70, Mega-Win #56)** | **178.16 tok/s** (c1 **NEW c1 RECORDS**: `179.59` med100, `146.37` full, `137.01` wall, `229.0 ms` TTFT, `6.56 s` boot) | **181.49 tok/s** (c3 **NEW 1×B70 RECORDS**: `182.73` med100, `149.46` full, `139.74` wall, `226.2 ms` TTFT, `6.55 s` boot) | — |
| **DFlash2 `INK_TP2=0,1` (2× B70 TP=2, Mega-Win #56)** | **230.52 tok/s** (c0+c1 **NEW TP=2 RECORDS — FIRST 230+!**: `224.57` med100, `178.84` full, `166.98` wall, `166.7 ms` TTFT, `13.53 s` boot) | — | — |
| **DFlash2 `INK_TP4=0,1,2,3` (4× B70 TP=4, Mega-Win #56)** | **253.09 tok/s** (c0–c3 **NEW ALL-TIME TP=4 RECORDS — FIRST 250+!**: **`258.92` med100 / `201.34` full [FIRST 200+!] / `190.32` wall [FIRST 190+!]**, `138.0 ms` TTFT, `17.70 s` boot, `0.0%` idle CPU) | — | — |

### Verified LocalMaxxing Submissions (`lmx v0.1.69`, `status: APPROVED`, `verifiedRun: true`, `78/78`)

- **4× B70 TP=4 Mega-Win #56 DFlash2 (`reasoning-v1`, 1024t, `ba7e2d95ad`):** `271.9` out (`327.5` total, `1,130.6` pref, `261.82 ms` TTFT) — ID `cmx5dbjp5008do901gmtf83ly`
- **4× B70 TP=4 Mega-Win #56 DFlash2 (`code-v1`, 1024t, `ba7e2d95ad`):** `242.0` out (`283.9` total, `1,011.2` pref, `240.89 ms` TTFT) — ID `cmx5dbxgz008go901tyrg9a4u`
- **2× B70 TP=2 Mega-Win #56 DFlash2 (`reasoning-v1`, 1024t, `ba7e2d95ad`):** **`253.9 tok/s`** out (**NEW ALL-TIME `2×B70` RECORD — FIRST 250+!**, `304.7` total, `999.1` pref, `294.84 ms` TTFT) — ID `cmx5d9n5d0086o901grw3lstu`
- **2× B70 TP=2 Mega-Win #56 DFlash2 (`code-v1`, 1024t, `ba7e2d95ad`):** `241.3` out (`279.9` total, `875.8` pref, `275.19 ms` TTFT) — ID `cmx5da1w00089o901fvszwsh3`
- **1× B70 (c3) Mega-Win #56 DFlash2 (`reasoning-v1`, 1024t, `ba7e2d95ad`):** `198.2` out (`238.1` total, `792.4` pref, `371.64 ms` TTFT) — ID `cmx5d7l39007yo901uefyftkx`
- **1× B70 (c3) Mega-Win #56 DFlash2 (`code-v1`, 1024t, `ba7e2d95ad`):** `198.2` out (`229.3` total, `688.1` pref, `350.75 ms` TTFT) — ID `cmx5d840f0081o9012wew3mcv`
- **1× B70 (c1) Mega-Win #56 DFlash2 (`reasoning-v1`, 1024t, `ba7e2d95ad`):** `186.7` out (`225.2` total, `774.5` pref, `380.44 ms` TTFT) — ID `cmx5d5f39007ro901kqn2iuzu`
- **1× B70 (c1) Mega-Win #56 DFlash2 (`code-v1`, 1024t, `ba7e2d95ad`):** `181.9` out (`212.3` total, `680.8` pref, `357.63 ms` TTFT) — ID `cmx5d5xem007uo901uo0rqekr`

- **4× B70 TP=4 Mega-Win #55 DFlash2 (`reasoning-v1`, 1024t, `9720f0f6c9`):** **`277.4 tok/s`** out (**NEW ALL-TIME 1024t DECODE RECORD `+6.7` vs Win #48 `270.7`, `+12.4` vs Win #51 `265.0`!**, `334.5` total, `1,128.3` pref, `259.69 ms` TTFT) — ID `cmx5b37jh0063o901kx5s9mkt`
- **4× B70 TP=4 Mega-Win #55 DFlash2 (`code-v1`, 1024t, `9720f0f6c9`):** `261.8` out (`305.3` total, `1,029.0` pref, `238.74 ms` TTFT) — ID `cmx5b3kqc0066o901kdqqe5g5`
- **2× B70 TP=2 Mega-Win #55 DFlash2 (`reasoning-v1`, 1024t, `9720f0f6c9`):** **`249.3 tok/s`** out (**NEW ALL-TIME `2×B70 TP=2 reasoning-v1` RECORD!**, `299.8` total, `998.9` pref, `294.28 ms` TTFT) — ID `cmx5b1avr005wo9012n691st7`
- **2× B70 TP=2 Mega-Win #55 DFlash2 (`code-v1`, 1024t, `9720f0f6c9`):** `242.2` out (`281.5` total, `878.6` pref, `275.23 ms` TTFT) — ID `cmx5b1pha005zo901ey64nhnc`
- **1× B70 (c3) Mega-Win #55 DFlash2 (`reasoning-v1`, 1024t, `9720f0f6c9`):** `196.1` out (`236.0` total, `795.5` pref, `372.08 ms` TTFT) — ID `cmx5az7vt005po901jlfrwjoc`
- **1× B70 (c3) Mega-Win #55 DFlash2 (`code-v1`, 1024t, `9720f0f6c9`):** **`349.99 ms` TTFT (NEW `1×B70 code-v1` TTFT RECORD!)**, `172.5` out (`201.4` total, `685.2` pref) — ID `cmx5azqtj005so901ihroo5m7`
- **1× B70 (c1) Mega-Win #55 DFlash2 (`reasoning-v1`, 1024t, `9720f0f6c9`):** `190.2` out (`229.0` total, `776.9` pref, `379.69 ms` TTFT) — ID `cmx5ax1ob005io901ktbqq3xq`
- **1× B70 (c1) Mega-Win #55 DFlash2 (`code-v1`, 1024t, `9720f0f6c9`):** `172.3` out (`200.9` total, `675.0` pref, `354.79 ms` TTFT) — ID `cmx5axkzy005lo901z3f8unlr`

- **4× B70 TP=4 Mega-Win #54 DFlash2 (`reasoning-v1`, 1024t, `ddd54face1`):** `263.0` out (`317.1` total, `1,126.1` pref, `260.35 ms` TTFT) — ID `cmx56mgl90051o901r9d991zh`
- **4× B70 TP=4 Mega-Win #54 DFlash2 (`code-v1`, 1024t, `ddd54face1`):** **`1,031.4` prefill (NEW ALL-TIME `code-v1` PREFILL RECORD!)**, `252.1` out (`294.8` total, `239.49 ms` TTFT) — ID `cmx56mtbi0054o901692zou4v`
- **2× B70 TP=2 Mega-Win #54 DFlash2 (`reasoning-v1`, 1024t, `ddd54face1`):** `242.3` out (`292.1` total, `1,004.8` pref, `293.58 ms` TTFT) — ID `cmx56kieb004uo9019c0g4ckm`
- **2× B70 TP=2 Mega-Win #54 DFlash2 (`code-v1`, 1024t, `ddd54face1`):** `233.8` out (`272.1` total, `876.5` pref, `276.11 ms` TTFT) — ID `cmx56kx2q004xo9016mdo1zoi`
- **1× B70 (c3) Mega-Win #54 DFlash2 (`reasoning-v1`, 1024t, `ddd54face1`):** `195.3` out (`234.9` total, `789.5` pref, `371.63 ms` TTFT) — ID `cmx56ih0i004no9010cqhp9e5`
- **1× B70 (c3) Mega-Win #54 DFlash2 (`code-v1`, 1024t, `ddd54face1`):** **`689.6` prefill (NEW `1×B70 code-v1` PREFILL RECORD!)**, `189.9` out (`220.6` total, `351.00 ms` TTFT) — ID `cmx56iyyc004qo9019954t26k`
- **1× B70 (c1) Mega-Win #54 DFlash2 (`reasoning-v1`, 1024t, `ddd54face1`):** `192.7` out (`232.1` total, `780.9` pref, `380.33 ms` TTFT) — ID `cmx56g9zr004go901p5ag6n85`
- **1× B70 (c1) Mega-Win #54 DFlash2 (`code-v1`, 1024t, `ddd54face1`):** `182.5` out (`212.7` total, `680.3` pref, `358.68 ms` TTFT) — ID `cmx56gszy004jo9016okpy3bx`

- **4× B70 TP=4 Mega-Win #53 DFlash2 (`code-v1`, 1024t, `885aa4e7f9`):** **`268.2 tok/s`** out (**NEW ALL-TIME `code-v1` 1024t RECORD `+13.7` vs Win #51!**) / **`1,030.2` prefill (NEW ALL-TIME `code-v1` PREFILL RECORD!)**, `312.3` total, `235.70 ms` TTFT — ID `cmx517bh1002zo901d6siwuga`
- **4× B70 TP=4 Mega-Win #53 DFlash2 (`reasoning-v1`, 1024t, `885aa4e7f9`):** **`1,151.4` prefill (NEW ALL-TIME PREFILL RECORD!) / `256.20 ms` TTFT (NEW ALL-TIME `reasoning-v1` TTFT RECORD!)**, `262.2` out (`317.2` total) — ID `cmx516yft002wo901l77hmqet`
- **2× B70 TP=2 Mega-Win #53 DFlash2 (`reasoning-v1`, 1024t, `885aa4e7f9`):** `244.5` out (`294.8` total, `1,008.4` pref, `292.39 ms` TTFT) — ID `cmx5154hg002po9011lvwjzvy`
- **2× B70 TP=2 Mega-Win #53 DFlash2 (`code-v1`, 1024t, `885aa4e7f9`):** `235.8` out (`+5.5` vs Win #52, `274.9` total, `887.2` pref, `274.25 ms` TTFT) — ID `cmx515k68002so901jb7ofot9`
- **1× B70 (c3) Mega-Win #53 DFlash2 (`code-v1`, 1024t, `885aa4e7f9`):** **`198.6 tok/s`** out (**NEW ALL-TIME `1×B70 code-v1` 1024t RECORD `+8.4`!**) / **`350.13 ms` TTFT (NEW `1×B70 code-v1` TTFT RECORD!)**, `230.1` total, `688.4` pref — ID `cmx513o8v002lo901x6x7hqvh`
- **1× B70 (c3) Mega-Win #53 DFlash2 (`reasoning-v1`, 1024t, `885aa4e7f9`):** `181.7` out (`219.6` total, `794.0` pref, `371.95 ms` TTFT) — ID `cmx51368t002io9015z6qyslv`
- **1× B70 (c1) Mega-Win #53 DFlash2 (`reasoning-v1`, 1024t, `885aa4e7f9`):** `191.5` out (`231.1` total, `778.7` pref, `378.85 ms` TTFT) — ID `cmx510ysv002bo9013js90jnr`
- **1× B70 (c1) Mega-Win #53 DFlash2 (`code-v1`, 1024t, `885aa4e7f9`):** `186.1` out (`+12.0` vs Win #52 c1, `216.5` total, `675.8` pref, `358.09 ms` TTFT) — ID `cmx511hu9002eo901kawzcvjt`

- **1× B70 (c3) Mega-Win #52 DFlash2 (`reasoning-v1`, 1024t, `dde107901b`):** **`198.7 tok/s`** out (**NEW ALL-TIME `1×B70` 1024t RECORD `+7.1` vs Win #51!**, `239.2` total, `798.2` pref, `372.25 ms` TTFT) — ID `cmx4t48nm000foh01j43sen49`
- **1× B70 (c3) Mega-Win #52 DFlash2 (`code-v1`, 1024t, `dde107901b`):** `187.9` out (`218.5` total, `679.3` pref, `355.43 ms` TTFT) — ID `cmx4t4t1n000ioh014dqsa1fj`
- **1× B70 (c1) Mega-Win #52 DFlash2 (`code-v1`, 1024t, `dde107901b`):** `174.1` out (`+5.9` vs Win #51 c1, `203.3` total, `681.5` pref, `356.58 ms` TTFT) — ID `cmx4t2kv3000boh01bd8c2x5z`
- **2× B70 TP=2 Mega-Win #52 DFlash2 (`reasoning-v1`, 1024t, `dde107901b`):** **`249.2 tok/s`** out (**NEW ALL-TIME `2×B70 TP=2` RECORD `+5.8` vs Win #51!**, `299.9` total, `1,010.6` pref, `292.89 ms` TTFT) — ID `cmx4t69xp000moh01n4y2dpg1`
- **2× B70 TP=2 Mega-Win #52 DFlash2 (`code-v1`, 1024t, `dde107901b`):** `230.3` out (`268.2` total, `879.1` pref, `274.14 ms` TTFT) — ID `cmx4t6pu7000poh01mwffud18`
- **4× B70 TP=4 Mega-Win #52 DFlash2 (`code-v1`, 1024t, `dde107901b`):** **`1,028.9` prefill & `235.14 ms` TTFT (NEW ALL-TIME `code-v1` PREFILL & TTFT RECORD!)**, `249.7` out (`292.1` total) — ID `cmx4t8i53000woh01bkwrvu9b`
- **4× B70 TP=4 Mega-Win #52 DFlash2 (`reasoning-v1`, 1024t, `dde107901b`):** `254.6` out (`308.0` total, `1,140.1` pref, `257.87 ms` TTFT) — ID `cmx4t84vm000toh01eg4fxfhn`

- **4× B70 TP=4 Mega-Win #51 DFlash2 (`code-v1`, 1024t, `2511afcb8e`):** **`254.5 tok/s`** out (**ALL-TIME `code-v1` 1024t RECORD `+22.7` vs Win #48!**, `297.8` total, `1,023.9` pref, `236.6 ms` TTFT) — ID `cmx4ltgw70034qp01ws33ofy6`
- **4× B70 TP=4 Mega-Win #51 DFlash2 (`reasoning-v1`, 1024t, `2511afcb8e`):** **`1,142.7` prefill (ALL-TIME PREFILL RECORD!) / `257.28 ms` TTFT (ALL-TIME TTFT RECORD!)**, `265.0` out (`320.9` total) — ID `cmx4lt3c90031qp015mtcicl8`
- **2× B70 TP=2 Mega-Win #51 DFlash2 (`code-v1`, 1024t, `2511afcb8e`):** **`249.0 tok/s`** out (**NEW TP=2 RECORD `+26.8` vs Win #47!**, `288.8` total, `881.7` pref, `274.49 ms` TTFT) — ID `cmx4lrk9p002xqp01d4li4rie`
- **2× B70 TP=2 Mega-Win #51 DFlash2 (`reasoning-v1`, 1024t, `2511afcb8e`):** **`243.4 tok/s`** out (**NEW TP=2 RECORD `+8.0` vs Win #47!**, `293.3` total, `1,014.7` pref, `291.71 ms` TTFT) — ID `cmx4lr5t0002uqp01fimf2tf3`
- **1× B70 (c3) Mega-Win #51 DFlash2 (`reasoning-v1`, 1024t, `2511afcb8e`):** `191.6` out (`230.5` total, `786.3` pref, `372.19 ms` TTFT) — ID `cmx4lvos00037qp01ys941b6h`
- **1× B70 (c1) Mega-Win #51 DFlash2 (`reasoning-v1`, 1024t, `2511afcb8e`):** `187.8` out (`226.3` total, `778.8` pref, `378.30 ms` TTFT) — ID `cmx4loxh6002nqp01dub0vds3`
- **1× B70 (c1) Mega-Win #51 DFlash2 (`code-v1`, 1024t, `2511afcb8e`):** `168.2` out (`196.4` total, `677.9` pref, `356.69 ms` TTFT) — ID `cmx4lph31002qqp01w3xa1jwx`
- **4× B70 TP=4 Win #49+#50A DFlash2 (`reasoning-v1`, 1024t, `5c14b86669`):** `1,137.8` prefill / `257.51 ms` TTFT, `261.3` out (`tokSTotal 315.6`) — ID `cmx4g54q0001bqp01x92rtm6l`
- **4× B70 TP=4 Win #49+#50A DFlash2 (`code-v1`, 1024t, `5c14b86669`):** **`1,028.8` prefill (ALL-TIME CODE PREFILL RECORD!) / `236.59 ms` TTFT**, `224.2` out (`tokSTotal 264.4`) — ID `cmx4g5ixg001eqp01ez3v0mno`
- **2× B70 TP=2 Win #49+#50A DFlash2 (`reasoning-v1`, 1024t, `5c14b86669`):** `234.6` out (`1,005.8` prefill, `292.52 ms` TTFT) — ID `cmx4g3ach0014qp01ga5tsz4h`
- **2× B70 TP=2 Win #49+#50A DFlash2 (`code-v1`, 1024t, `5c14b86669`):** `206.4` out (`889.5` prefill, `272.06 ms` TTFT) — ID `cmx4g3pwh0017qp01p4pzsxve`
- **1× B70 Win #49+#50A DFlash2 (`reasoning-v1`, 1024t, `5c14b86669`):** `185.5` out (`773.6` prefill, `378.85 ms` TTFT) — ID `cmx4g1a5h000xqp014gf8agol`
- **1× B70 Win #49+#50A DFlash2 (`code-v1`, 1024t, `5c14b86669`):** `189.0` out (`670.4` prefill, `358.93 ms` TTFT) — ID `cmx4g1rsq0010qp01y5gjp9c6`
- **4× B70 TP=4 Win #48 DFlash2 (`reasoning-v1`, 1024t, `ad89ab4faf`):** **`270.7 tok/s`** out (**ALL-TIME 1024t DECODE RECORD**, `+15.0%` vs Win #47 TP=2 `235.4`, `+36.9%` vs `1×B70` `197.7`, `tokSTotal 325.0`, `1,038.8` prefill, `283.99 ms` TTFT) — ID `cmx48hqlv00jhll01j9e872sv`
- **4× B70 TP=4 Win #48 DFlash2 (`code-v1`, 1024t, `ad89ab4faf`):** **`231.8 tok/s`** out (`tokSTotal 272.1`, `975.5` prefill, `246.84 ms` TTFT) — ID `cmx48i4xb00jkll013jl3g61y`
- **4× B70 TP=4 Win #48 DFlash2 (`code-v1`, 256t, `ad89ab4faf`):** **`326.3 tok/s`** out (**ALL-TIME 256t RECORD**, `tokSTotal 482.8`, `973.1` prefill, `247.66 ms` TTFT) — ID `cmx48g10c00ikll01itfjs9ri`
- **4× B70 TP=4 Win #48 DFlash2 (`reasoning-v1`, 256t, `ad89ab4faf`):** **`316.5 tok/s`** out (`tokSTotal 506.7`, `1,047.9` prefill, `281.52 ms` TTFT) — ID `cmx48fw5200ihll0134m2m3l4`
- **2× B70 TP=2 Win #47 DFlash2 (`reasoning-v1`, 1024t, `10490d6e6b`):** **`235.4 tok/s`** out (peak `237.5`, `tokSTotal 284.7`, `1,003.6` prefill, `292.9 ms` TTFT) — ID `cmx450whv00cpll01km2q2qtj`
- **2× B70 TP=2 Win #47 DFlash2 (`code-v1`, 1024t, `10490d6e6b`):** **`222.2 tok/s`** out (peak `239.0`, `tokSTotal 259.4`, `272.2 ms` TTFT) — ID `cmx451cbe00csll01qdeefo2f`
- **2× B70 TP=2 Win #46 DFlash2 (`reasoning-v1`, 1024t, `848861227e`):** **`227.1 tok/s`** out — ID `cmx42glxp00b2ll019qha9ljp`
- **2× B70 TP=2 Win #46 DFlash2 (`code-v1`, 1024t, `848861227e`):** **`211.4 tok/s`** out — ID `cmx42h1iy00b5ll01y11rjobg`
- **2× B70 TP=2 Win #45 DFlash2 (`code-v1`, 1024t, `c2b0520c2a`):** **`225.1 tok/s`** out (peak `246.2`) — ID `cmx3zmwtr004wll01vpznbhue`
- **2× B70 TP=2 Win #45 DFlash2 (`reasoning-v1`, 1024t, `c2b0520c2a`):** **`224.7 tok/s`** out (peak `235.1`) — ID `cmx3zmv7f004tll01aulw13m9`
- **1× B70 Win #44 DFlash2 (`reasoning-v1`, 1024t, `d45cfe8a7f`):** **`197.7 tok/s`** out (**`+10.0 tok/s` / `+5.33%` vs Win #39 `187.7`! `107.4%` bandwidth-normalized efficiency vs #1 Blackwell RTX PRO 6000 `552.6` @ `1.8 TB/s`!** `794.3` prefill, `371.41 ms` TTFT) — ID `cmx3vxaw5000tll01qtgp73zm`
- **2× B70 Split (cut 25, 1M) Win #44 DFlash2 (`reasoning-v1`, 1024t, `d45cfe8a7f`):** **`191.7 tok/s`** out (peak `192.5`, `848.8` prefill, `348.75 ms` TTFT) — ID `cmx3vycra000wll01q6xnaxjs`
- **1× B70 Win #44 DFlash2 (`code-v1`, 1024t, `d45cfe8a7f`):** **`189.0 tok/s`** out (peak `191.7`, `682.1` prefill, `354.78 ms` TTFT) — ID `cmx3vwsv4000qll01lnzwjysy`
- **1× B70 Win #44 DFlash2 (`code-v1`, 256t, `d45cfe8a7f`):** **`230.9 tok/s`** out (peak `231.6`, `686.8` prefill, `353.51 ms` TTFT) — ID `cmx3vu4hz000cll01poy2r101`
- **2× B70 Split (cut 25, 1M) Win #44 DFlash2 (`reasoning-v1`, 256t, `d45cfe8a7f`):** **`229.5 tok/s`** out (`854.9` prefill, `347.42 ms` TTFT) — ID `cmx3vux5e000lll014arvm16m`
- **1× B70 Win #44 DFlash2 (`reasoning-v1`, 256t, `d45cfe8a7f`):** **`219.2 tok/s`** out (peak `241.3`, `793.5` prefill, `370.49 ms` TTFT) — ID `cmx3vu9hy000fll0161kzgx5o`
- **2× B70 Split (cut 25, 1M-ctx capable) Win #39 DFlash2 (`reasoning-v1`, 1024t, `0cafe6a303`):** **`191.2 tok/s`** out (`850.5` prefill, `348.0 ms` TTFT) — ID `cmx3hia1o00agny01ze2vupi6`
- **1× B70 Win #39 DFlash2 (`code-v1`, 1024t, `0cafe6a303`):** **`190.2 tok/s`** out (`688.7` prefill, `351.2 ms` TTFT) — ID `cmx3hcy5l007vny019r7jfya3`
- **1× B70 Win #39 DFlash2 (`reasoning-v1`, 1024t, `0cafe6a303`):** **`187.7 tok/s`** out (`791.9` prefill, `371.6 ms` TTFT) — ID `cmx3hdgm80089ny01s63ytlvc`
- **1× B70 Win #36 DFlash2 (`code-v1`, 1024t, `a3518b1dfb`):** **`181.8 tok/s`** out (peak iter `187.9`, `684.6` prefill, `352.0 ms` TTFT, `78.1%` accept, `3.724` meanLen) — ID `cmx39koeq0026ny01slozp0z3`
- **1× B70 Win #36 DFlash2 (`reasoning-v1`, 1024t, `a3518b1dfb`):** **`180.5 tok/s`** out (peak iter `183.7`, `791.7` prefill, `370.4 ms` TTFT, `73.8%` accept, `3.657` meanLen) — ID `cmx39l7ok0029ny01pu7mdteq`
- **2× B70 Split (cut 25, 1M-capable) Win #36 DFlash2 (`reasoning-v1`, 1024t, `a3518b1dfb`):** **`171.6 tok/s`** out (peak iter `178.2`, `845.3` prefill, `348.1 ms` TTFT, `74.6%` accept, `3.531` meanLen) — ID `cmx39lxjr002cny01x32heuru`
- **1× B70 Win #35 DSpark (`code-v1`, 1024t, `53a779e27e`):** **`174.1 tok/s`** out (`700.0` prefill, `343.4 ms` TTFT) — ID `cmx31qg420008ny01gis9m6kb`
- **1× B70 Win #35 DSpark (`reasoning-v1`, 1024t, `53a779e27e`):** **`170.0 tok/s`** out (`802.3` prefill, `367.3 ms` TTFT) — ID `cmx31qgda000bny010obvsj2l`
- **1× B70 Win #35 Plain (`reasoning-v1`, 1024t, `53a779e27e`):** **`100.5 tok/s`** out (`819.3` prefill, `360.1 ms` TTFT) — ID `cmx31qgkc000fny01kv16x3eh`
- **2× B70 Split (cut 25, 1M-capable) Win #35 DSpark (`reasoning-v1`, 1024t, `53a779e27e`):** **`159.7 tok/s`** out (`861.1` prefill, `342.6 ms` TTFT) — ID `cmx31qgrj000jny01nvcwtxmp`

All **6,144 generated tokens** (12 prompts × 512 tokens) matched across all six `1×B70` fresh servers (Plain, DSpark, and Mega-Win #56 DFlash2) bit-for-bit, and opt-in **`2×B70 TP=2` (`INK_TP2`) / `4×B70 TP=4` (`INK_TP4`)** are `0-ULP` batch-invariant (`11/11` `Win56 == Baseline == All-3-Off == Win55`, `Plain == DF2 == DSpark`). Direct CLI (`ba7e2d95ad`, Mega-Win #56: zero-priv `Q8_0P` DF2 injection + 1-bar SLM MoE GU + zero-priv `MixLiveNoPrivK`) sweeps `9/9` paired `ABBAAB` suites (`+0.60%..+5.39%`) and reaches **327.54 / peak `328.78 tok/s`** on `4×B70 TP=4` DFlash2 (`code 320t` `+2.90%` **NEW ALL-TIME RECORD >328!**, `DSp code256` **`232.10 / pk 232.49`** `+3.05%` [Win #55 `235.24`], `M=8` `264.16 / pk 264.66`, `M=1 code128` **`114.72 / pk 114.92`** `+5.39%` **NEW ALL-TIME M=1 RECORD!**, `long3k` **`165.08 / pk 166.04`** `+1.75%` **ALL-TIME RECORD!**, `9.31 GiB`/card) with **`1,524.1` `3K` / `1,506.2` `36K` / `1,442.0` `100K` tok/s** prefill (`-108 MiB` host RAM), **223.29 tok/s** `haiku` (`7.01 GiB`/card, `23.75 GiB` free), **339.78 tok/s** @ `60K`, **299.95 tok/s** @ `100K` (`8.90 GiB`/card, `22.50 GiB` free), **`13.63 GiB`/card @ `1M`**, and **live `2M` context (`2,097,152` tokens, `22.30 GiB` w/ DF2, `9.10 GiB` free/card, `214.14 tok/s` smoke)**; **`2×B70 TP=2`** reaches **293.71 / peak `294.19 tok/s`** (Mega-Win #56 ABBAAB `291.76 / pk 292.43` `+0.90%`, `M=1` `113.37 / pk 113.46` `+1.38%` [Win #55 `114.41`], `DSp code256` `213.62 / pk 214.48` `+0.60%` [Win #55 `216.56`], `M=8` `231.26 / pk 232.62`), **170.84 / pk `171.31` tok/s** `long3k`, **196.36 tok/s** @ `100K`, and **live `1M` context**; **`1×B70`** reaches **241.49 tok/s** DFlash2 (c0; **Mega-Win #56 c1 `238.20 / pk 238.22`** `+0.84%`), **186.68 tok/s** `haiku`, **134.85 tok/s** DF2 / **175.67 tok/s** DSpark (`long 3K`), **`168.0 tok/s` @ `60K`**, **189.90 tok/s** DSpark, **107.96 / pk `108.02` tok/s** plain (`c1`, `+1.50%` **NEW `1×B70` M=1 RECORD**; c3 `check-exact` **`108.46`** `code` / `103.63` `haiku`), and **184.6–187.6 tok/s** `INK_SEQS=4`. Lossless wide concurrency (`ink_run_multi`, `586f898204`, `INK_SPEC=0`) reaches **662.78 / peak `663.32 tok/s`** (`20.73/u`, `c=32 @ code/2K`; **596.0 tok/s** HTTP SSE `lmx` matrix, `1,633 tok/s` 4K prefill), **492.27 / peak `492.57 tok/s`** (`c=32 @ 3000t/8K RING9=1`), scales to **`~1,327 tok/s`** (`c=64`) on `2× B70 DP`, and reaches **575.1–669.2 tok/s** (`8K`, **2,294 tok/s** 16K prefill) up to **366.21 tok/s** (`c=32 @ 32K`, **1,048,576** concurrent KV positions!) on `2× B70 Split+Wide`. [Server results](../../results/inkling-2-mini-iq4xs-ownrt-b70/README.md) · [Quickstart & Concurrency Matrices](../../experiments/own-xpu-runtime/inkling2/QUICKSTART.md) · [Scoreboard](evidence/scoreboard.md.txt) · [Measurement CSV](evidence/scoreboard.csv)

## Requirements and Model Inputs

- **Hardware:** 1× Intel Arc Pro B70 32 GiB (or 2–6× B70 for DP/split wide concurrency & 1M context), Linux with `xe` kernel driver, ≥15 GiB host RAM.
- **Toolchain:** Intel oneAPI DPC++/C++ Compiler **2026.1** (`icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31`), Level Zero, Python 3.12 with `aiohttp` and `jinja2` for the OpenAI server.
- **Weights** ([`manifests/models.json`](manifests/models.json), revision `45fd08764f2b0bf16b03a5483a80e5c7aaec8772`):

```bash
hf download unsloth/Inkling-2-Mini-GGUF \
  --revision 45fd08764f2b0bf16b03a5483a80e5c7aaec8772 \
  --local-dir /mnt/fast-ai/llm-models/Inkling-2-Mini-GGUF \
  Inkling-2-Mini-UD-IQ4_XS.gguf dspark-Inkling-2-Mini-Q8_0.gguf mmproj-BF16.gguf
```

## Build, Exactness Gate, and Launch

```bash
# 1. Build ink_run (single-card / DSpark / 6c split) and optional ink_run_multi (c=9..32 wide)
experiments/own-xpu-runtime/inkling2/scripts/build.sh ink_run /home/steve/inkling-serve/bin/ink_run
experiments/own-xpu-runtime/inkling2/scripts/build.sh ink_run_multi /home/steve/inkling-serve/bin/ink_run_multi

# 2. Run fast 1-card exactness gate (haiku/code/DSpark/3K logits + journal fault check)
experiments/own-xpu-runtime/inkling2/scripts/check-fast.sh /home/steve/inkling-serve/bin/ink_run 0

# 3. Run full 15-check bit-exactness gate (426/426 tensor dumps, DSpark, 4-seq, vision)
experiments/own-xpu-runtime/inkling2/scripts/check-exact.sh /home/steve/inkling-serve/bin/ink_run

# 4. Launch OpenAI-compatible HTTP server (default port 8001; set seqs_per_card: 16..32 for wide serving)
python3 experiments/own-xpu-runtime/inkling2/serve/server.py

# 5. Reproduce cold uncached 12-prompt realistic suite (set INK_SERVE_SNAP=0 in config engine_env)
python3 scripts/bench-openai-realistic-suite.py \
  --base-url http://127.0.0.1:8001 --model inkling-2-mini-chat --api-mode chat \
  --max-tokens 512 --return-token-ids --require-natural-eos \
  --out /tmp/inkling2-realistic.json
```

## Current Status and Remaining Gates

This package is retained at **`draft` / `candidate` (`lab-replay`)** status in this repository:
- All 15/15 engine exactness checks (`426/426` tensor dumps, `51,214,848 B` logits bit-identical, `108.46` c3 `code`, `103.63` `haiku`, `184.6` 4-seq), `183/183` pre-GPU static audits (`Codex` + `Opus #169`), `11/11` `0-ULP` `1×`/`2×B70 TP=2`/`4×B70 TP=4` parity checks (`Win56 == Baseline == All-3-Off == Win55`, `Plain == DF2 == DSpark`), 25/25 `bench_c32.py` wide oracle checks (`IDENTICAL` vs frozen Win #19 oracle), **78/78 verified LocalMaxxing runs**, and **8 fresh-server realistic-suite gates** (six `1×B70` servers 12/12 bit-identical incl. Mega-Win #56 `178.16` c1 all-new c1 records & `181.49` c3 / `182.73` med100 / `149.46` full / `139.74` wall records + Mega-Win #56 `2×B70 TP=2` **`230.52` CB100 [FIRST 230+!]** / `178.84` full / `166.98` wall records + Mega-Win #56 `4×B70 TP=4` **`253.09` CB100 [FIRST 250+!]** / `258.92` med100 / **`201.34` full [FIRST 200+!]** / **`190.32` wall [FIRST 190+!]** all-time records `0.0%` idle CPU; `cached_tokens == 0`, 0 GPU faults) passed on the lab host.
- Clean-host OS installation replay, independent full-512 external llama.cpp oracle attestation, and external `neural.download` release publication remain pending owner review.
