# Inkling-2-Mini B70 Scoreboard & Active Bottlenecks

Single-page operational summary for `experiments/own-xpu-runtime/inkling2/` (so agents do not have to parse the 150 KB chronological [`README.md`](README.md) on every turn). Step-by-step user guide & concurrency matrices live in [`QUICKSTART.md`](QUICKSTART.md); machine-readable history lives in [`data/scoreboard.csv`](data/scoreboard.csv); closed ideas live in [`DO-NOT-REPEAT.md`](DO-NOT-REPEAT.md).

- **Model:** `unsloth/Inkling-2-Mini-GGUF` `UD-IQ4_XS` (`15.73 GB`, rev `45fd0876`) + optional lossless drafters (`dflash2-Inkling-2-Mini-Q8_0.gguf`, `514 MiB` converted from `incoai/Inkling-2-Mini-DFlash2`, OR `dspark-Inkling-2-Mini-Q8_0.gguf`, `402 MiB` — auto-detected by `INK_DRAFT=<gguf>`) + `mmproj-BF16.gguf`
- **Host & Cards:** `steve-TURIND8-2L2T` — **all 6 Intel Arc Pro B70 cards (`0–5`) authorized** (`f00b40a5a7` removed the model-introduced card-0 refusal; 6-card gate passed with 0 faults).
- **Exactness bar:** Bit-exact / lossless against baseline v8 (exact XMX NVFP4 experts + exact XMX Q8_0/Q6_K attention + exact XMX layers 20–23 experts, IEEE `-fp-model=precise`; `15/15` `check-exact.sh` + `13/13` 1×B70 DFlash2 + `5/5` 2×B70 split DFlash2 ALL PASS, `0` GPU faults).
- **Installed Binaries & Server (as of `885aa4e7f9` / `586f898204`):** `/home/steve/inkling-serve/bin/ink_run` on **Mega-Win #53 `885aa4e7f9`** (`SHA-256 9f3681fec17c15fb792be8ed79f8d7cba977b8d4b81185cff09c4d1753106f02`, `134 MiB`, rollback `ink_run.win52`, `ZERO_CANDIDATE_SPILLS` [17 total IGC spill lines: 16 pre-existing + 1 untouched `mix_fused_v<12>` 2-reg IGC module shift, never executed on Inkling-2-Mini `E=2048`], `15/15 check-exact.sh` [`426/426` tensors, `51.2 MB` logits, c3 `code 128t` `105.90 tok/s`, 4-seq `185.8 tok/s`], `170/170` pre-GPU static audits [`Codex #155/#156/#159` + `Opus #155b/#156b/#158b VERDICT: APPROVED`], `ZERO_GPU_FAULTS`); `/home/steve/inkling-serve/server.py` on **Win #48 `ad89ab4faf`** (`SHA-256 b7dd2a150567ed634578835474704fa172be72b282f1ae1e57272be0d837aeb7`); `/home/steve/inkling-serve/bin/ink_run_multi` on **Win #43 `586f898204`** (`SHA-256 1b03b1665edfe7007e851108423d36e2a9c8b80d5ee44d317024a157d0d44cd6`, `16→16` spills / `0` new spills, `0` GPU faults).
- **Verified LocalMaxxing Submissions (`lmx v0.1.69`, `status: APPROVED`, `verifiedRun: true`, `issues: []`, `54/54` total):**
  - **Mega-Win #53 `4×`/`2×`/`1×B70` DFlash2 (`885aa4e7f9`, 1024t — NEW ALL-TIME `4×B70 code-v1` `268.2`, `1×B70 code-v1` `198.6`, PREFILL `1,151.4`/`1,030.2`, & TTFT `256.20`/`350.13 ms` RECORDS!):** `4×B70 TP=4` `code-v1` **`268.2 tok/s` out (NEW ALL-TIME `code-v1` 1024t RECORD `+13.7` vs Win #51 `254.5`!)** / **`1,030.2` prefill (NEW ALL-TIME `code-v1` PREFILL RECORD!)** (`312.3` total, `235.70 ms` TTFT; `cmx517bh1002zo901d6siwuga`), `4×B70 TP=4` `reasoning-v1` **`1,151.4` prefill (NEW ALL-TIME PREFILL RECORD!) / `256.20 ms` TTFT (NEW ALL-TIME `reasoning-v1` TTFT RECORD!)** / `262.2` out (`317.2` total; `cmx516yft002wo901l77hmqet`), `2×B70 TP=2` `reasoning-v1` `244.5` out (`294.8` total, `1,008.4` pref, `292.39 ms`; `cmx5154hg002po9011lvwjzvy`), `2×B70 TP=2` `code-v1` `235.8` out (`+5.5` vs Win #52, `274.9` total, `887.2` pref, `274.25 ms`; `cmx515k68002so901jb7ofot9`), `1×B70 (c3)` `code-v1` **`198.6 tok/s` out (NEW ALL-TIME `1×B70 code-v1` 1024t RECORD `+8.4` vs Win #39!) / `350.13 ms` TTFT (NEW `1×B70 code-v1` TTFT RECORD!)** (`230.1` total, `688.4` pref; `cmx513o8v002lo901x6x7hqvh`), `1×B70 (c3)` `reasoning-v1` `181.7` out (`219.6` total, `794.0` pref, `371.95 ms`; `cmx51368t002io9015z6qyslv`), `1×B70 (c1)` `reasoning-v1` `191.5` out (`231.1` total, `778.7` pref, `378.85 ms`; `cmx510ysv002bo9013js90jnr`), `1×B70 (c1)` `code-v1` `186.1` out (`+12.0` vs Win #52 c1, `216.5` total, `675.8` pref, `358.09 ms`; `cmx511hu9002eo901kawzcvjt`).
  - **Mega-Win #52 `4×`/`2×`/`1×B70` DFlash2 (`dde107901b`, 1024t):** `1×B70 (c3)` `reasoning-v1` **`198.7 tok/s` out (ALL-TIME `1×B70` `reasoning-v1` 1024t RECORD!)** (`239.2` total, `798.2` pref, `372.25 ms` TTFT; `cmx4t48nm000foh01j43sen49`), `1×B70 (c3)` `code-v1` `187.9` out (`218.5` total, `679.3` pref, `355.43 ms`; `cmx4t4t1n000ioh014dqsa1fj`), `1×B70 (c1)` `code-v1` `174.1` out (`203.3` total, `681.5` pref, `356.58 ms`; `cmx4t2kv3000boh01bd8c2x5z`), `2×B70 TP=2` `reasoning-v1` **`249.2 tok/s` out (ALL-TIME `2×B70 TP=2` RECORD!)** (`299.9` total, `1,010.6` pref, `292.89 ms`; `cmx4t69xp000moh01n4y2dpg1`), `2×B70 TP=2` `code-v1` `230.3` out (`268.2` total, `879.1` pref, `274.14 ms`; `cmx4t6pu7000poh01mwffud18`), `4×B70 TP=4` `code-v1` **`235.14 ms` TTFT (ALL-TIME `code-v1` TTFT RECORD!)** / `1,028.9` pref / `249.7` out (`292.1` total; `cmx4t8i53000woh01bkwrvu9b`), `4×B70 TP=4` `reasoning-v1` `254.6` out (`308.0` total, `1,140.1` pref, `257.87 ms`; `cmx4t84vm000toh01eg4fxfhn`).
  - **Mega-Win #51 `4×`/`2×`/`1×B70` DFlash2 (`2511afcb8e`, 1024t):** `4×B70 TP=4` `code-v1` **`254.5 tok/s` out (ALL-TIME `code-v1` 1024t RECORD `+22.7` vs Win #48!)** (`297.8` total, `1,023.9` pref, `236.6 ms` TTFT; `cmx4ltgw70034qp01ws33ofy6`), `4×B70 TP=4` `reasoning-v1` **`1,142.7` prefill (ALL-TIME PREFILL RECORD!) / `257.28 ms` TTFT (ALL-TIME `reasoning-v1` TTFT RECORD!)** / `265.0` out (`320.9` total; `cmx4lt3c90031qp015mtcicl8`), `2×B70 TP=2` `code-v1` **`249.0 tok/s` (`2×B70` `code-v1` RECORD!)** (`288.8` total, `881.7` pref, `274.49 ms`; `cmx4lrk9p002xqp01d4li4rie`), `2×B70 TP=2` `reasoning-v1` `243.4` out (`293.3` total, `1,014.7` pref, `291.71 ms`; `cmx4lr5t0002uqp01fimf2tf3`), `1×B70` (c3) `reasoning-v1` `191.6` out (`230.5` total, `786.3` pref, `372.19 ms`; `cmx4lvos00037qp01ys941b6h`), `1×B70` (c1) `reasoning-v1` `187.8` out (`226.3` total, `778.8` pref, `378.30 ms`; `cmx4loxh6002nqp01dub0vds3`), `1×B70` (c1) `code-v1` `168.2` out (`196.4` total, `677.9` pref, `356.69 ms`; `cmx4lph31002qqp01w3xa1jwx`).
  - **Win #49+#50A `4×`/`2×`/`1×B70` DFlash2 (`5c14b86669`, 1024t):** `4×B70 TP=4` `reasoning-v1` `1,137.8` pref / `257.51 ms` TTFT / `261.3` out (`315.6` total; `cmx4g54q0001bqp01x92rtm6l`), `4×B70 TP=4` `code-v1` **`1,028.8` prefill (ALL-TIME CODE PREFILL RECORD!) / `236.59 ms` TTFT** / `224.2` out (`264.4` total; `cmx4g5ixg001eqp01ez3v0mno`), `2×B70 TP=2` `reasoning-v1` `234.6` out (`1,005.8` pref, `292.52 ms`; `cmx4g3ach0014qp01ga5tsz4h`), `2×B70 TP=2` `code-v1` `206.4` out (`889.5` pref, `272.06 ms`; `cmx4g3pwh0017qp01p4pzsxve`), `1×B70` `reasoning-v1` `185.5` out (`773.6` pref, `378.85 ms`; `cmx4g1a5h000xqp014gf8agol`), `1×B70` `code-v1` `189.0` out (`670.4` pref, `358.93 ms`; `cmx4g1rsq0010qp01y5gjp9c6`).
  - **Win #48 `4×B70 TP=4` DFlash2 (`ad89ab4faf`, 1024t & 256t):** `reasoning-v1` (1024t) **`270.7 tok/s`** (**ALL-TIME 1024t DECODE RECORD**, `+15.0%` vs Win #47 TP=2 `235.4`, `+36.9%` vs `1×B70` `197.7`, `tokSTotal 325.0`, `1,038.8` prefill, `283.99 ms` TTFT; `cmx48hqlv00jhll01j9e872sv`), `code-v1` (1024t) **`231.8 tok/s`** (`tokSTotal 272.1`, `975.5` prefill, `246.84 ms` TTFT; `cmx48i4xb00jkll013jl3g61y`), `code-v1` (256t) **`326.3 tok/s`** (`tokSTotal 482.8`, `973.1` prefill, `247.66 ms` TTFT; `cmx48g10c00ikll01itfjs9ri`), `reasoning-v1` (256t) **`316.5 tok/s`** (`tokSTotal 506.7`, `1,047.9` prefill, `281.52 ms` TTFT; `cmx48fw5200ihll0134m2m3l4`).
  - **Win #47 `2×B70 TP=2` DFlash2 (`10490d6e6b`, 1024t):** `reasoning-v1` **`235.4 tok/s`** (peak `237.5`, `tokSTotal 284.7`, `1,003.6` prefill, `292.9 ms` TTFT; `cmx450whv00cpll01km2q2qtj`), `code-v1` **`222.2 tok/s`** (peak `239.0`, `tokSTotal 259.4`, `272.2 ms` TTFT; `cmx451cbe00csll01qdeefo2f`).
  - **Win #46 `2×B70 TP=2` DFlash2 (`848861227e`, 1024t):** `reasoning-v1` **`227.1 tok/s`** (`cmx42glxp00b2ll019qha9ljp`), `code-v1` **`211.4 tok/s`** (`cmx42h1iy00b5ll01y11rjobg`).
  - **Win #45 `2×B70 TP=2` DFlash2 (`c2b0520c2a`, 1024t):** `code-v1` **`225.1 tok/s`** (peak `246.2`; `cmx3zmwtr004wll01vpznbhue`), `reasoning-v1` **`224.7 tok/s`** (peak `235.1`; `cmx3zmv7f004tll01aulw13m9`).
  - **Win #44 `1×B70` & `2×B70 Split` DFlash2 (`d45cfe8a7f`, 1024t & 256t):** `1×B70` `reasoning-v1` (1024t) **`197.7 tok/s`** (`+10.0` / `+5.33%` vs Win #39 `187.7` — **`107.4%` BW-normalized efficiency vs #1 Blackwell RTX PRO 6000 `552.6` @ `1.8 TB/s`!** `794.3` prefill, `371.41 ms` TTFT; `cmx3vxaw5000tll01qtgp73zm`), `2×B70` Split (cut 25, 1M) `reasoning-v1` (1024t) **`191.7 tok/s`** (peak `192.5`, `848.8` prefill, `348.75 ms` TTFT; `cmx3vycra000wll01q6xnaxjs`), `1×B70` `code-v1` (1024t) **`189.0 tok/s`** (peak `191.7`, `682.1` prefill, `354.78 ms` TTFT; `cmx3vwsv4000qll01lnzwjysy`), `1×B70` `code-v1` (256t) **`230.9 tok/s`** (peak `231.6`, `686.8` prefill, `353.51 ms` TTFT; `cmx3vu4hz000cll01poy2r101`), `2×B70` Split (cut 25, 1M) `reasoning-v1` (256t) **`229.5 tok/s`** (`854.9` prefill, `347.42 ms` TTFT; `cmx3vux5e000lll014arvm16m`), `1×B70` `reasoning-v1` (256t) **`219.2 tok/s`** (peak `241.3`, `793.5` prefill, `370.49 ms` TTFT; `cmx3vu9hy000fll0161kzgx5o`).
  - **Win #39 DFlash2 (`0cafe6a303`):** `1×B70` DFlash2 `code-v1` **`190.2 tok/s`** (`688.7` prefill, `351.2 ms` TTFT; `cmx3hcy5l007vny019r7jfya3`), `1×B70` DFlash2 `reasoning-v1` **`187.7 tok/s`** (`791.9` prefill, `371.6 ms` TTFT; `cmx3hdgm80089ny01s63ytlvc`), `2×B70` Split (cut 25, 1M-ctx capable) DFlash2 `reasoning-v1` **`191.2 tok/s`** (`850.5` prefill, `348.0 ms` TTFT; `cmx3hia1o00agny01ze2vupi6`).
  - **Win #36 DFlash2 (`a3518b1dfb`):** `1×B70` DFlash2 `code-v1` **`181.8 tok/s`** (peak `187.9`, `78.1%` accept, `3.724` meanLen; `cmx39koeq0026ny01slozp0z3`), `1×B70` DFlash2 `reasoning-v1` **`180.5 tok/s`** (peak `183.7`, `73.8%` accept, `3.657` meanLen; `cmx39l7ok0029ny01pu7mdteq`), `2×B70` Split (cut 25, 1M-capable) DFlash2 `reasoning-v1` **`171.6 tok/s`** (peak `178.2`, `74.6%` accept, `3.531` meanLen; `cmx39lxjr002cny01x32heuru`).
  - **Win #35 DSpark & Plain (`53a779e27e`):** `1×B70` DSpark `code-v1` **`174.1 tok/s`** (`cmx31qg420008ny01gis9m6kb`), `1×B70` DSpark `reasoning-v1` **`170.0 tok/s`** (`cmx31qgda000bny010obvsj2l`), `1×B70` Plain `reasoning-v1` **`100.5 tok/s`** (`cmx31qgkc000fny01kv16x3eh`), `2×B70` Split (cut 25) DSpark `reasoning-v1` **`159.7 tok/s`** (`cmx31qgrj000jny01nvcwtxmp`).
- **Cold 12-Prompt OpenAI Realistic Suite (`INK_SERVE_SNAP=0`, `cached_tokens == 0`, `gate=True`, `0` GPU faults — Mega-Win #53 `885aa4e7f9`):**
  - **`1×B70` (6 fresh servers, `12/12` `6,144` tokens bit-identical):** Plain **`102.94–103.67 tok/s`** (`1,690.8` reading probe), DSpark **`138.59–141.44 tok/s`** (`1,584.0` reading probe), **Mega-Win #53 DFlash2 `175.44–179.07` CB100** (**ALL NEW `1×B70` REALISTIC RECORDS**: Server 2 c3 **`180.22` med100 [FIRST >180!] / `147.48` full / `138.00` wall** / `226.4 ms` TTFT / `6.22 s` boot; Server 1 c1 **ALL NEW c1 RECORDS `175.44` CB100 / `176.90` med100 / `144.57` full / `135.42` wall** / `229.2 ms` TTFT / `6.21 s` boot).
  - **`2×B70 TP=2` (`INK_TP2=0,1`, `0-ULP` batch-invariant `Plain == DF2 == DSpark`):** **Mega-Win #53 DFlash2 `214.11 tok/s`** CB100 (Win #52 peak `214.41`; `214.11` med100, `168.80` full, `159.09` wall, **`170.9 ms` TTFT [NEW BEST TP=2 TTFT!]**, **`7.72 s` boot [NEW FASTEST TP=2 BOOT!]**).
  - **`4×B70 TP=4` (`INK_TP4=0,1,2,3`, `0-ULP` `Plain == DF2 == DSpark == FullLogitStitch`, `0.0%` idle CPU):** **Mega-Win #53 DFlash2 `246.36 tok/s`** CB100 (`242.65` med100, **`189.00` full / `178.18` wall / `140.0 ms` TTFT — ALL NEW `4×B70 TP=4` FULL / WALL / TTFT RECORDS!**, `9.85 s` cold boot).

---

## Current Best Verified Numbers (as of 2026-12-01, Mega-Win #53 `885aa4e7f9` `ink_run` + Win #43 `586f898204` `ink_run_multi`)

### Single-Card Performance (1× B70)

| Context | Prompt (tok/s) | Plain Decode (tok/s) | DSpark Decode (tok/s) | **DFlash2 Decode (tok/s)** | Notes / Evidence |
|---|---:|---:|---:|---:|---|
| Short (`code 319t`–`320t` EOS / `haiku`) | — | **105.90** (Mega-Win #53 c3 `check-exact`; c1 ABBAAB **`104.96`** `+1.53%` vs `103.38`) | **189.90** (`code 319t` c0; Win #53 c1 `code256` `179.46` `+0.12%`) / **132.17** (`haiku 64t`) | **241.49** (c0 Win #51; **Mega-Win #53 c1 ABBAAB `+0.17%` `234.71`**, `M=8` `+0.26%` `185.31`, `haiku` **`186.68`** `+0.11%`) | **Mega-Win #53 (`885aa4e7f9`: `XDensePipe` `WO_G1_COAL_TAIL` + `XInPipeM1`, `ApoRtK<8,false>`)**; `check-exact` 4-seq `185.8–187.6 tok/s`; `6.21–6.22 s` cold boot |
| `<2K` (`long1900`, inside SWA-2048) | — | — | **136.90** | **149.85** (**`+9.5%` vs DSpark**) | Win #36 (`a3518b1dfb`, Card 0): DFlash2 beats DSpark cleanly whenever the referenced context sits within the 2,048-token sliding window |
| 3K (`3,127` tok, doc-start summary outside SWA-2048) | **1,913–2,015** (`+0.48%` 6c plain, `+0.47%` 6c DSpark; solo c0 **2,015.2**!) | **96.50–97.12** (6c cold `256t` **96.50** `6/6` +1.22%, c0 **96.85**; `long 512t` **97.12**!) | **175.67** (`long 768t`, Win #51 c0 `+2.67%` — **best >2K back!**) | **134.85** (c0 Win #51; **Mega-Win #53 c1 ABBAAB `+0.25%` `127.25→127.57`**) | **Drafter guidance:** Pick **DFlash2** for code, reasoning, math, chat & recent-2K tasks; pick **DSpark** (full-attention layer 1) for long-document needle/summarization `>2K` back |
| 31K (`31,270` tok) | **1,651–1,743** (**+0.23%** Win #25 5/6 cards, `−45.7 ms`!) | ~70.5+ | **119.7–124.0+** | *(use DSpark for >2K needle)* | Win #25 (`427dbd9491`: 6c mean **1,650.88**, c0 **1,742.6**; App 47 8-row `attn_flash_dec` `3,356→482 µs / −85.6%` & `6.5×` less energy on 32K Tier-1) |
| **60K (`n60k`, `ctx=65536`)** | — | — | — | **168.0** (`2.45×` vs Win #44 `68.7`!) | **Win #47 (`10490d6e6b`):** fixing Win #44's `kvx=4.0e-4 → 3.85e-6` restored DFlash2 speculation at `>=10K` context on `1×B70`! |
| 100K | **1,110–1,207+** plain / **1,089–1,185+** DSpark | ~52.8–54.8+ | **55.0–57.3** (`+F32_HI16`) | *(constant 80 MiB KV ring)* | `427dbd9491` (App 47 128K Tier-1 `12,119→1,605 µs / −86.8%`, `4.1×` less energy) + `137fc13c1c` + `a131fcb7ab` + `edfd7f95bc` |
| 200K | **777–834+** plain / **769–825+** DSpark (**+5.77%**) | ~40.9–41.1+ | **81.2–84.2+** (`c200k` 256t) / **98.4–99.6** | *(constant 80 MiB KV ring)* | `427dbd9491` + `137fc13c1c` + `a131fcb7ab` (+6.75% plain) + `edfd7f95bc` (+5.77% DSpark skip) + `9485a273ed` |
| 530K needle | **351.6+** | **22.5** | **45.8** (515K) | *(constant 80 MiB KV ring)* | Fits on 1 card; both hidden facts exact |

### Symmetric Lockstep `2× B70 TP=2` Performance (`INK_TP2=<c0>,<c1>`, Win #45–#47 `10490d6e6b`)

Opt-in 2-card symmetric TP=2 (`Card1Worker`, **2-thread ordinary pageable host memory ONLY — zero P2P, zero pinned/USM-host**, avoiding B70 PCIe P2P resets): splits all 48/48 MoE apps (`[0,64)` / `[64,128)`), column-split `w:output`, half-weight upload (`−7.16 / −7.34 GiB/card`, startup `3.88s → 2.30s`), fused `TP2RouteFilterK` + 2D `WG=32` `TP2AddConvTailK` (`0.335 → 0.148 ms`), split MoE prefill (`PF_CHUNK=2048`), and **8-Full-App-Only Head-Parallel Attention TP=2** (`!h.swa[il]`, physical layers `{5,11,17,23}`, `12` Q / `4` KV heads/card, **`−50%` full-context KV VRAM**). **`0-ULP` batch-invariant (`3/3` `Plain == DF2 == DSpark` bit-identical)**, `ZERO_GPU_FAULTS`:

| Context / Workload (`2×B70 TP=2`, DFlash2) | Prefill (tok/s) | **Decode (tok/s)** | VRAM / Card | Notes / Mega-Win #53 Gain |
|---|---:|---:|---:|---|
| **Short (`code 320t` EOS)** | — | **286.08** *(**peak 286.82 NEW ALL-TIME TP=2 RECORD**, Mega-Win #53 `+0.39%` vs `284.98`; `M=8` **230.86** `+0.30%`; `M=1` **107.91 / pk 107.93** `+2.06%`)* | `10.63 / 10.45 GiB` | **`7.72 s` fastest TP=2 boot**; Mega-Win #53 (`XDensePipe` + `ApoRtK<8,false>`) |
| **Medium (`long 3127t→768t` / `128t`)** | — | **170.84** (**peak 171.31**, Mega-Win #53 `+0.47%` vs `170.04`) | `12.94 / 12.76 GiB` | Outside SWA-2048 |
| **`36K` (`n36k`, `ctx=40960`, 64t)** | **1,725.9** (`+7.8%`) | **225.51** | `20.18 GiB` (`11.22` free) | **`+14.0%`** vs Win #46 `kvx`-fixed `197.9` (`3.36×` vs `67.1`) |
| **`60K` (`n60k`, `ctx=65536`, 64t)** | **1,615.0** (`+15.0%`) | **202.30** | `20.59 GiB` (`10.80` free) | **`+11.9%`** vs Win #46 `kvx`-fixed `180.9` (`2.93×` vs `69.2`) |
| **`100K` (`n100k`, `ctx=106496`, 64t)** | **1,484.6** (`+26.5%`, `−17.8 s`) | **196.36** | **`15.97 GiB`** (`15.42` free!) | **`+19.5%`** vs Win #46 `164.3`; half full-KV VRAM! |
| **`1M` (`ctx=1,048,576`, `ub=512`, 8t)** | — | **159.68** *(short prompt @ 1M alloc)* | **`25.81 GiB`** (`5.59` free!) | **Live-verified on `2×B70` 32 GiB** — attached in **`2.45 s`** (`25.23 / 25.06 GiB` / `6.41 GiB` free before draft!) |
| **Cold 12-Prompt OpenAI Suite (`ctx=65536`)** | — | **214.11** CB100 (Win #52 peak **214.41**; `214.11` med100, `168.80` full, `159.09` wall, **`170.9 ms` TTFT RECORD**, **`7.72 s` boot RECORD**) | `2×B70` (`tp2: true`) | **Mega-Win #53 NEW BEST TP=2 TTFT (`170.9 ms`) & BOOT (`7.72 s`)** (`gate=True`, `cached_zero=12/12`) |
| **LocalMaxxing 1024t (`reasoning-v1` / `code-v1`)** | **1,014.7** (`reasoning`, Win #51; `1,008.4` Win #53) | **249.2** (`reasoning-v1`, Win #52 RECORD; Win #53 `244.5`) / **249.0** (`code-v1`, Win #51; Win #53 `235.8` `+5.5` vs Win #52) | `2×B70` (`tp2: true`) | Mega-Win #53 (`885aa4e7f9`, `292.39 ms` / `274.25 ms` TTFT, idle CPU `0.0%`) |

### Symmetric Lockstep `4× B70 TP=4` Performance (`INK_TP4=<c0>,<c1>,<c2>,<c3>`, Win #48–Mega-Win #53 `885aa4e7f9`)

Opt-in 4-card symmetric TP=4 unifying `tp_world ∈ {2, 4}`: `32` experts/card (`1/4` MoE weights + `1/4` NVSP RAW8 sidecar), `6` Q / `2` KV heads per card on the 8 full-context apps (**`−75%` full-context KV VRAM**), `50,256` vocab rows/card (rank 3 valid `49,290`), exact IEEE-754 pairwise-tree `((p0+p1)+(p2+p3))` ordinary pageable-host all-reduce (0 P2P, 0 pinned/USM-host, 1 barrier/exchange), Win #49 **4-way partitioned prefill (`+32.9%..+38.2%`, `−108 MiB` host RAM)** + **`7.0×` DF2 cold load**, hybrid spin-park `WorkerPool` (**`100% → 0.0%` idle server CPU**), Mega-Win #51/#52 levers, and **Mega-Win #53** (`XDensePipe` `WO_G1_COAL_TAIL` + `XInPipeM1`, `TP=4` `SHARED_SUM` + native Zen-5 `AVX-512F` `n>=4096` + lock-free `AsyncErrState`, `ApoRtK<8,false>`). **`100%` bit-identical `Plain == DFlash2 == DSpark == FullLogitStitch` (`0-ULP` lossless spec & rollback)**, `ZERO_CANDIDATE_SPILLS`, `ZERO_GPU_FAULTS`:

| Context / Workload (`4×B70 TP=4`, `INK_TP4=0,1,2,3`) | Prefill (tok/s) | **Decode (tok/s)** | VRAM / Card | Notes / Mega-Win #53 Highlight |
|---|---:|---:|---:|---|
| **Short (`code 320t`, `ctx=4096`)** | — | **312.60** DF2 (**peak 313.32 NEW ALL-TIME RECORD >313!**, Mega-Win #53 `+1.59%` vs `307.70`; `M=8` **257.63 / pk 257.71** `+2.20%`) / **233.96** DSpark / **106.32 / pk 106.57** Plain (`+1.45%`) | `9.31 / 9.04 GiB` (`10.00` w/ DF2) | **NEW ALL-TIME `>313` CODE, `>257` M=8, & `106.57` M=1 RECORDS!** `0-ULP` `Plain == DF2 == DSpark` |
| **Haiku (`64t`, `ctx=2048`)** | — | **223.29** DF2 / **162.04** DSpark / `101.10` Plain | **`7.01 / 6.74 GiB`** (`7.64` w/ DF2, **`23.75` free!**) | `1/4` MoE weights + `1/4` NVSP sidecar |
| **Medium (`long 3127t→768t`, `ctx=4096`)** | **1,524.1** (Mega-Win #53 vs `1,517.1`!) | **161.34** (`+0.08%` ABBAAB; Win #51 `167.68`) DF2 / **218.44** DSpark / `97.86` Plain | `4×B70` | Win #49 4-way prefill + Mega-Win #53 `1,524.1` prefill |
| **`36K` (`n36k`, `ctx=40960`, `ub=4096`)** | **1,506.2** (`+36.9%` Win #49 vs `1,100.5`!) | **167.49** DF2 | `10.96 / 10.00 GiB` (`20.42` free) | `−75%` full-ctx KV VRAM + Win #49 4-way prefill |
| **`60K` (`n60k`, `ctx=65536`, `ub=4096`)** | **1,115.3+** *(Win #48)* | **339.78** DF2 (`91.5%` acc, `6.54` tok/chk!) | `11.19 / 10.22 GiB` (`20.21` free) | **339.78 tok/s @ 60K context!** |
| **`100K` (`n100k`, `ctx=106496`, `ub=2048`)** | **1,442.0** (`+32.9%` Win #49 vs `1,085.1`, **`−22.8 s`**!) | **299.95** DF2 (`6.07` tok/chk) | **`8.90 / 8.01 GiB`** (**`22.50` free!**) | **~300 tok/s @ 100K (`69.35 s` prefill, 22.5 GiB free/card!)** |
| **`1M` (`ctx=1,048,576`, `ub=512`)** | — | — | **`13.63 / 13.36 GiB`** (**`18.01` free!**) | Fits 1M ctx using `<44%` VRAM per card! |
| **`2M` (`ctx=2,097,152`, `ub=512`, 8t smoke)** | — | **214.14** *(8t decode smoke)* | **`21.73 / 21.46 GiB`** (`22.30` w/ DF2, **`9.10` free!**) | **LIVE-VERIFIED `2M` CONTEXT on `4×B70 32 GB`!** |
| **Cold 12-Prompt OpenAI Suite (`ctx=65536`)** | — | **246.36** CB100 (`242.65` med100, **`189.00` full**, **`178.18` wall**, **`140.0 ms` TTFT**, `9.85 s` boot) | `4×B70` (`tp4: true`) | **Mega-Win #53 NEW ALL-TIME `4×B70` FULL / WALL / TTFT RECORDS!** (`0.0%` idle CPU) |
| **LocalMaxxing 1024t & 256t** | **1,151.4** (`reasoning` 1024t **Mega-Win #53 RECORD!**) / **1,030.2** (`code` 1024t **Mega-Win #53 RECORD!**) | **270.7** (`reasoning` 1024t Win #48; Win #53 `262.2` / **`256.20 ms` TTFT RECORD!**) / **268.2** (`code` 1024t **Mega-Win #53 RECORD `+13.7`!**) / **326.3** (`code` 256t) / **316.5** (`reasoning` 256t) | `4×B70` (`tp4: true`) | **ALL-TIME DECODE (`270.7` / `268.2` / `326.3`), PREFILL (`1,151.4` / `1,030.2`), & TTFT (`256.20` / `235.14 ms`) RECORDS!** |

### Multi-Card Split & Shared-Cache Performance (Host-Staged, 0 Card Faults)

| Topology | 3K / 31K Prompt | 100K Prompt | 200K Prompt | 200K Decode (Shared) | 1M Needle Prompt | 1M Decode Plain | 1M Decode DSpark |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 cards (`0–1` / `1+2`) | **2,233 / 2,838** (`+22/+13%`) | 1,962 tok/s (1.89×) | 1,425 tok/s (1.99×) | 51.9 plain / 77.8 DSpark | 400.9 tok/s | 12.56 (19.37 first 200) | **33.97 tok/s** |
| 4 cards (`0–3` / `1–4`) | **3,052 / 4,623** (`+74/+38%`) | **3,709 tok/s** (`+3.1%`) | 2,786 tok/s (3.83×) | 59.4 plain / 84.9 DSpark | 795.7 tok/s | 16.01 (28.18 first 200) | **48.18 tok/s** |
| 5 cards (`1–5`) | — | 3,857 tok/s (3.70×) | **3,076 tok/s** | **58.9 plain** (`59.4` P=3) / **89.3 DSpark** (`+5.6/+3.8%`) | 812.8 tok/s | 16.64 (34.78 first 200) | **62.29 tok/s** |
| 6 cards (`0–5`, cuts `7,15,23,30,37`) | **3,149 / 5,997** (`+89/+71%`) | **4,793.8** plain / **4,568.2** DSpark (`+3.6%`) | **3,470.7** plain / **3,390.8** DSpark (`+1.7%`) | **65.14 plain / 138.69 DSpark** (post-R11!) | **891.6 tok/s** (**+9.7%** vs 5c) | — | **68.59 tok/s** (**+10.1%** vs 5c) |

*(Serving default: `INK_SHARD_MIN=32768`, cards `0–5` enabled in `serve/config.json`, server stopped during optimization.)*

### High-Concurrency Lossless Serving (`ink_run_multi`, `INK_SPEC=0` — Win #37 + #40 + #42 + #43 `586f898204`)

Separate `-DINK_WIDE_MULTI` target (`ink_run` byte-identical, `0` `c=1`/DSpark impact). Verified 100% FP32-logit & ID `IDENTICAL` across `c=1..32`, Win #37 (`8aeb0a8298` `moe_route_plan_wide.hpp` 48L `-192` launches/step + auto wide `ub` `512 → 896` with live-VRAM fallback `896 → 512`, `3K` wide prefill **`1,376.6 → 1,622.3 tok/s`, `+17.85%`**), Win #40 (`e70b94ba56` `Q6KTileR4K` + `CtlDownWideTok2K` + `PACK16_T1`, `-48` launches/step), Win #42 (`74c9e4d49c` `wide_router_f32h` `TOK2_R16` + `wide_ej_tail` `XWideWoTailK<2,1/2>`, `-48` to `-96` launches), Win #43 (`586f898204` `WideAttnWinNormK` + `WidePrepDirectK<16>` `TR16_S2` 0 SLM, switches `INK_WIDE_ATTN_WIN/PREP=1`), `INK_RING9=auto`/`1`, and `2×B70` Split+Wide (`INK_SPLIT=24`, `INK_SPLIT_PIPE=1`) against frozen Win #19 `ink_run` (**`25/25` `bench_c32.py verify IDENTICAL`**, `0` GPU faults, `0 B` extra VRAM, `0` new spills `16→16`):

| Concurrency / Mode (fixed occupancy) | Phase 1A (`1000a69cb8`) | Win #30 (`fe9680a730`) | Win #33 (`77c7d1f77a`) | Win #40 (`e70b94ba56`) | **Win #42/#43 (`586f898204`)** | Per-User | Measured `2×B70` (`cards 0+1`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`c=9 @ 2K`** (1×B70) | — | — | — *(Win #37 mixed: 357.76)* | 400.76 *(mixed)* | **313.77** *(Win #42 `code/2K`, `+1.24%`, `-96` launches)* / **400.76** *(mixed)* | **34.86 / 44.53** | — |
| **`c=16 @ code/2K`** (1×B70) | 120.75 *(256p)* | 399.51 *(256p)* | 403.15 *(256p)* | 449.83 *(peak 450.04)* | **452.81 tok/s (peak 453.13, Win #42; Win #43 flat `+0.01%`)** | **28.32** | `2×B70 DP c=32`: `780.98+ tok/s` (Win #33) |
| **`c=32 @ code/2K`** (1×B70) | 183.44 *(256p)* | 577.56 *(256p)* | 581.50 *(256p)* | 654.35 *(peak 654.89)* | **662.78 tok/s (peak 663.32, Win #42; Win #43 flat `-0.02%`)** | **20.73** | **`2×B70 DP c=64`: scales to `~1,327 tok/s`** *(Win #33 measured: `1,135.94 tok/s`, `17.75/u`)* |
| **`c=32 @ 1600t/2K`** (1×B70) | — | — | — *(Win #37: 481.77)* | 491.81 | **495.37 tok/s (peak 495.41, `+1.02%` Win #43 `n_gen=128`; Win #42 peak 496.22)** | **15.48** | — |
| **`c=32 @ 3000t/8K`** (`INK_RING9=1`, 1×B70) | *OOM* | 576.30 *(256p)* | 577.96 *(256p; Win #37 3000t: 475.66)* | 485.78 | **492.27 tok/s (peak 492.57, `+1.35%` Win #43 vs Win #42 `485.70` / peak `490.07`)** | **15.39** | **`2×B70 Split+Wide c=32 @ 8K`: `574.54–575.13 tok/s`** *(2Kp, Win #33/`53a779e27e`)* |

**Measured `2×B70` Long-Context Envelope (Win #26 `16a1b6560b` — SWA Slab Packing + `2×B70` Split+Wide `INK_SPLIT=24`, `0` faults):**
- **SWA Contiguous Slab Packing VRAM Recovery:** `1×B70 c=32 @ 8K` `0.99 →` **`2.87 GiB` driver-free (`+1.88 GiB` recovered!)**; `2×B70 DP c=32 @ 24K` (`c=16/card`) `0.85–0.97 →` **`1.92 GiB` driver-free (`+0.95–1.07 GiB`/card!)**.
- **`2×B70 DP` (`cards 0+1`, `INK_RING9=1`, `16K` bit-exact `IDENTICAL`):**
  - `c=32 @ 16K` (524K KV pos): **`505.44 tok/s`** (`15.79/u`, `25.82 GiB`, `4.86 GiB` free) | `c=32 @ 20K` (655K KV pos): **`483.35 tok/s`** (`15.10/u`, `27.83 GiB`, `2.85 GiB` free) | `c=32 @ 24K` (786K KV pos): **`450.11 tok/s`** (`14.07/u`, `29.83 GiB`, **`1.92 GiB` free w/ slab!**)
  - `c=16 @ 32K` (524K KV pos): **`335.24 tok/s`** (`20.95/u`, `24.38 GiB`, `6.78 GiB` free) | `c=16 @ 48K` (786K KV pos): **`334.66 tok/s`** (`20.92/u`, `28.40 GiB`, `2.75 GiB` free)
- **`2×B70` Split+Wide (`INK_SPLIT=24`, `cards 0+1`, `6/6` verifies `IDENTICAL` — breaks `24K` DP VRAM wall up to 1M concurrent KV positions!; Win #28 `INK_SPLIT_PIPE=1` continuous 2-microbatch pipeline achieves 100.0% H/T overlap):**
  - `c=32 @ 8K` fixed (2K prompt, 262K KV pos): `434.72 →` **`555.67 tok/s`** (**`+27.8%`**, `17.40/u`, `11.70 / 11.09 GiB` free; draining occupancy `387.19 →` **`469.87 tok/s`**, `+21.4%`)
  - `c=32 @ 16K` (524K KV pos, serial baseline): **`327.96 tok/s`** (`10.25/u`, `7.68 / 7.06 GiB` free)
  - `c=32 @ 24K` (786K KV pos, serial baseline): **`281.08 tok/s`** (`8.78/u`, `5.83 / 5.22 GiB` free)
  - **`c=32 @ 28K` (`917,504` KV pos, `INK_RING9=auto`):** `256.90 →` **`381.67 tok/s`** (**`+48.6%` / `+124.8 tok/s`!**, **`11.97/u`**, **`3.82 / 3.20 GiB` free**)
  - **`c=32 @ 32K` (`1,048,576` = 1M KV pos!, `INK_RING9=1`):** `243.11 →` **`366.21 tok/s`** (**`+50.6%` / `+123.1 tok/s`!**, **`11.49/u`**, **`1.81 / 1.19 GiB` free**; `INK_RING9=auto` cleanly rejects `< 2 GiB` reserve)

**Live OpenAI HTTP Serving (`serve/server.py`, `max_tokens=256`, `temperature=0`, `cached_tokens=0`, `0` faults):**
- **`1×B70` `ink_run_multi c=32` (`lmx speed-test matrix run`):** **`596.0 tok/s`** aggregate HTTP SSE decode at `c=32`, **`1,633 tok/s`** 4K prefill *(LocalMaxxing's matrix submission API currently accepts `vllm`/`sglang` only: `unsupported_matrix_engine: openai_proxy`)*.
- **`2×B70 DP` `c=32` (`cards 0+1`, `seqs_per_card=16`, `seq_ctx=8192`, `23.99 GiB`/card):** **`610.07 tok/s` end-to-end HTTP** (`8,192` tok in `13.43 s`, **`19.77 tok/s/user`** mean, `100%` token-ID exact vs `c=1`).
- **`2×B70 DP` `c=64` (`cards 0+1`, `seqs_per_card=32`, `seq_ctx=8192`, `28.76 GiB`/card):** **`753.62 tok/s` end-to-end HTTP** (`16,384` tok in `21.74 s`, **`12.36 tok/s/user`** mean, `100%` token-ID exact vs `c=1`).

---

## Active Bottleneck Budget & Floors (Single Card)

- **Short-context 1-token decode (~11.21 ms/step, 791 launches/step, 98% GPU busy):**
  - `moe_gate_up`: **2.65 ms** (48 launches, ~55.2 µs each; NVFP4 4-bit decode instruction-bound, ~170 instr/step)
  - `w:attn_in_xe`: **1.87 ms** (48 launches, ~39.0 µs each)
  - `moe_down`: **1.36 ms** (48 launches, ~28.4 µs each; ~468 GB/s bench floor)
  - `w:attn_output` + norms/routing/conv/mix: **~5.1 ms**
  - **Open single-card decode leads:** recover the v5→v6 plain-decode `−1.7%` slowdown (~2% post-ESIMD kernel slowdown); reduce NVFP4 1-token decode instructions in `XFull`; calibrate/prune DSpark verification cost and multi-token check kernels (2–8 tokens).
- **Long-context prompts (power-bound at 275 W PL2, ~2.45–2.60 GHz):**
  - Judge prompt kernels by **Joules per launch**, not isolated wall time.
  - 100K budget: full attention ~41% (FP32 FMA ~79% peak), experts ~31% (exact DPAS ~24 pJ/MAC), attention matrices ~13%, `moe_tiles`/misc ~15%.
  - **Open single-card prompt experiment (issue #87, untested here).** For a 1,024-token append at 32K and 128K depth, test whether assigning 128-key blocks of full attention to more workers pays for writing partial results and folding them. Use the current fused prompt tile as control, keep the FP32 block arithmetic and ascending fold, and compare logits, total append time and joules. The existing block-parts path is an exactness reference. The earlier three-part XMX score trial is already closed. [Contributor’s split control and test details](../../../community/ljedrz-inkling2-sycl/STATUS.md#experiments-worth-screening)
- **Long-context decode (>100K):**
  - Memory-bandwidth bound reading 32 KB/pos KV cache (`~518–533 GB/s` of 608 GB/s peak); primary gains come from DSpark acceptance/skip policy, multi-card KV sharing (`INK_SHARD_COPY`), and check-step attention efficiency.

---

## Standard Commands (Two-Tier Workflow)

```bash
# 1. Build (strict IEEE, ~15-60s)
experiments/own-xpu-runtime/inkling2/scripts/build.sh ink_run /home/steve/inkling-work/bin/ink_run_cand

# 2. Fast 1-card exactness screen (~60-90s, card 0 default)
experiments/own-xpu-runtime/inkling2/scripts/check-fast.sh /home/steve/inkling-work/bin/ink_run_cand 0

# 3. Parallel 6-card single-card experiment wave (cards 0-5 simultaneously)
experiments/own-xpu-runtime/inkling2/scripts/run-wave.sh /tmp/wave.arms /mnt/fast-ai/inkling-cache/tests/wave-out

# 4. Full 15-check exactness gate (winners only, 5 cards in parallel)
experiments/own-xpu-runtime/inkling2/scripts/check-exact.sh /home/steve/inkling-work/bin/ink_run_cand

# 5. Lint DO-NOT-REPEAT.md before committing any closed arm
experiments/own-xpu-runtime/inkling2/scripts/lint-do-not-repeat.py
```
