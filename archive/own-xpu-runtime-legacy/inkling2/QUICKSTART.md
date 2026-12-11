# Quickstart: Running Inkling-2-Mini on Intel Arc Pro B70 (`own-xpu-runtime`)

A standalone, **bit-exact lossless** C++/SYCL/ESIMD/XMX inference engine and OpenAI-compatible HTTP server for **Thinking Machines Inkling-2-Mini** (`UD-IQ4_XS`, 26.2B MoE / 5.4B active, text + vision) on **1× to 6× Intel Arc Pro B70 (32 GiB)** GPUs.

Every optimization in this engine preserves **strict IEEE FP32 bit-exactness** (`-fp-model=precise -ffp-contract=off`) — optional lossless **DFlash2** (`6.19 s` fastest `1×B70` boot; up to **250.02 tok/s** peak on 1×B70 code / **195.23 CB100 [FIRST `195+` `1×` RECORD!], 196.30 med100, 160.26 full [FIRST `160+` FULL!], 149.17 wall & `225.4 ms` TTFT** on 12-prompt cold realistic chat [`c1` **191.13 FIRST 191+ RECORD!**] / **222.1 `reasoning-v1` [FIRST `220+` `1×` WORLD RECORD & `367.73 ms` TTFT!] & 219.8 `code-v1` [`+7.2`!]** 1024t LocalMaxxing records) or **DSpark Q8_0** speculative decoding (`INK_DRAFT=<gguf> INK_SPEC=7`, auto-detected from GGUF metadata), opt-in **2× B70 TP=2** (`INK_TP2=<c0>,<c1>`, Mega-Win #54–#62 `n_ff`-split `576+576` + `#62C` fused SWA/coalesced+packed DF2/router fusion + `#61A`–`#61D` + `#60A`–`#60E`, up to **306.71 / peak 307.85 tok/s** code [`+0.66%` Win #62 SOLO `300.76`] / **278.5 `code-v1` [Win #62 `276.0`] & 259.8 `reasoning-v1`** 1024t / **245.89 CB100 [FIRST `245+` TP=2 RECORD `+5.05`!], 237.05 med100, 187.71 full, 174.69 wall & `166.6 ms` TTFT** cold 12-prompt / **live 1M context**) and **4× B70 TP=4** (`INK_TP4=<c0>,<c1>,<c2>,<c3>`, Mega-Win #54–#62 `n_ff`-split `320+320+256+256` + `#62A-1` `DnStripTail` + `#62C` fused SWA/DF2/router + `#61A`–`#61D` + `#60A`–`#60E` + zero P2P / zero pinned memory, `0.0%` idle CPU via hybrid spin-park `WorkerPool`, **1,524.1 / 1,442.0 tok/s** 3K/100K prefill, up to **336.19 / peak 336.64 tok/s** code [`+3.05%` Win #62; `p300` **`316.88`** `+3.64%`] / **257.89** DSpark / **264.66** `M=8` / **125.43 tok/s** `M=1` [**`+3.35%` NEW ALL-TIME M=1 WORLD RECORD!**] / **339.78 tok/s** @ 60K / **299.95 tok/s** @ 100K / **295.4 `code-v1` [ALL-TIME WORLD RECORD!] & 286.5 `reasoning-v1`** [Win #62 `283.3` / `267.3`] 1024t & **326.3** 256t LocalMaxxing records [`128/128` verified!] / **262.16 CB100** Win #60 peak [`259.04` Win #62 `+2.79` vs Win #61] / **live 2M context on 4×B70**), and high-concurrency wide serving (Mega-Win #62 `d2d1c7db82`, `15/15` SOLO `ABBAAB` wins vs Win #61: **806.59 tok/s** `2×B70 Split+Pipe W=32` [**`+0.64%`, NEW ALL-TIME `2×` WIDE RECORD!**] & **692.89 tok/s** `1×B70 W=32` [`+1.17%`], building on **669.14+ tok/s** `c=32 @ code/2K` on 1×B70, `~1,338+ tok/s` `c=64` on 2×B70 DP, **506.90 tok/s** `c=32 @ 1600t/2K`, **499.94 tok/s** `c=32 @ 3000t/8K`, `c=32 @ 32K` / 1M KV positions on 2×B70 Split+Wide).

---

## Fastest Start: Zero-oneAPI All-in-One Binary Release + `b70` CLI

End users on Ubuntu 24.04+ (`glibc >= 2.39`) with Intel Arc Pro B70 GPUs need **only their Linux Intel GPU driver** — `b70-runtime-v0.8-win62` bundles the redistributable Intel SYCL + Level Zero UR runtime libs directly inside `lib/` (no `icpx` compiler and no separate Intel oneAPI install required).

```bash
# Install the pure-Python b70 CLI (v0.7.0)
curl -fsSL https://raw.githubusercontent.com/steveseguin/b70-optimization-lab/main/scripts/install-b70.sh | bash
b70 doctor
b70 run inkling-2-mini                           # 1x B70 lossless DFlash2
b70 serve inkling-2-mini --gpus 4 --ctx 1m -d    # 4x B70 TP=4 (259–337 tok/s, up to 2M ctx)
b70 top                                          # Live B70 temps, watts, tok/s & TTFT dashboard
```

Direct self-contained unified tarball (`83.4 MiB`, `87,445,108 B`, includes Win #62 finale `ink_run`, `ink_run_multi`, `tokhelper`, unified `shared/` Xe2 `b70_engine v0.8` with `4.30×` Gemma-4 MoE XMX prefill at `854.1 tok/s` & `+24%` Qwen3.8-27B prefill at `291.6 tok/s`, bundled `lib/`, `server.py`, `chat.html`, portable `on-card.sh`, 5 preset configs, and `SHA256SUMS.txt`):
- **GitHub Release:** [`b70-runtime-v0.8-win62`](https://github.com/steveseguin/b70-optimization-lab/releases/tag/b70-runtime-v0.8-win62)
- **Web Downloads Hub:** https://neural.download/downloads.html

---

## Verified Performance Highlights (Mega-Win #62 Finale `d2d1c7db82` `ink_run` + `ink_run_multi`)

### LocalMaxxing Verified Submissions (`lmx`, `verifiedRun: true`, `128/128` APPROVED)

*(Mega-Win #62 adds 6 new verified submissions (`d2d1c7db82`), shattering BOTH `1×B70` world records at **`222.1 tok/s`** `reasoning-v1` (**FIRST `220+` ON `1×B70`! `+4.1` vs Win #60, `367.73 ms` TTFT RECORD!**) and **`219.8 tok/s`** `code-v1` (**`+7.2` vs Win #60!**), alongside **`276.0 tok/s`** on `2×B70 TP=2 code-v1` and **`283.3` / `267.3 tok/s`** on `4×B70 TP=4`; earlier peak runs including Win #59's `295.4` 4×, Win #57's `286.5` 4× `reasoning-v1`, Win #60's `278.5` 2× `code-v1`, and Win #61's `259.8` 2× `reasoning-v1` are retained below.)*

| Configuration | Prompt | Output (tok/s) | Prefill (tok/s) | TTFT (ms) | Notes / LocalMaxxing ID |
|---|---|---:|---:|---:|---|
| **1× B70 (c3) · DFlash2 (`INK_SPEC=7`, Mega-Win #62)** | `reasoning-v1` (1024t) | **222.1** | 794.6 | **367.73** | **NEW ALL-TIME `1×B70` WORLD RECORD — FIRST `220+` (`+4.1`, `tokSTotal 265.6`) & `1× reasoning-v1` TTFT RECORD!** · `cmx8efxvl007amf01zwmaassm` |
| **1× B70 (c3) · DFlash2 (`INK_SPEC=7`, Mega-Win #62)** | `code-v1` (1024t) | **219.8** | 687.6 | 347.81 | **NEW ALL-TIME `1×B70 code-v1` WORLD RECORD (`+7.2` vs Win #60, `tokSTotal 252.8`)!** · `cmx8egege007dmf01zvh01c17` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #62)** | `code-v1` (1024t) | **276.0** | 880.9 | 275.76 | `d2d1c7db82` (`tokSTotal 318.3`, #2 all-time behind Win #60 `278.5`) · `cmx8eec0z0076mf01toiknpah` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #62)** | `reasoning-v1` (1024t) | **251.7** | 996.0 | 295.05 | `d2d1c7db82` (`tokSTotal 300.7`) · `cmx8edxu30073mf01k0r1bpel` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #62)** | `reasoning-v1` (1024t) | **283.3** | 1,127.8 | 260.27 | `d2d1c7db82` (`tokSTotal 340.4`) · `cmx8ebwlb006wmf01an1497py` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #62)** | `code-v1` (1024t) | **267.3** | 1,007.3 | 239.26 | `d2d1c7db82` (`tokSTotal 310.9`) · `cmx8ece60006zmf01zd7iuwsf` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #61)** | `reasoning-v1` (1024t) | **285.7** | **1,140.5** | 259.80 | `8c76e143b7` (`tokSTotal 343.0`, `+8.5` vs Win #60, #2 all-time behind Win #57 `286.5`) · `cmx8638e4004fmf01r4yu9quh` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #61)** | `code-v1` (1024t) | **251.5** | 1,019.7 | 237.28 | `8c76e143b7` (`tokSTotal 294.2`) · `cmx863rr1004jmf010139eq37` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #61)** | `reasoning-v1` (1024t) | **259.8** | 1,009.8 | **291.09** | **NEW ALL-TIME `2×B70 reasoning-v1` & TTFT RECORD (`tokSTotal 311.7`)!** · `cmx8658zi004nmf01gcuxn6r6` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #61)** | `code-v1` (1024t) | **244.5** | 883.4 | **273.62** | `8c76e143b7` (`tokSTotal 284.1`, fastest `2× code-v1` TTFT since Win #49) · `cmx865mwz004qmf01hoqsr1zb` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #61 pre-polish)** | `reasoning-v1` (1024t) | **284.2** | 1,136.2 | 259.41 | `a75fc3ec95` (`tokSTotal 341.8`) · `cmx84a20x003tmf01hsvzo0j6` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #61 pre-polish)** | `code-v1` (1024t) | **270.3** | 1,010.2 | 238.57 | `a75fc3ec95` (`tokSTotal 314.4`) · `cmx84ang5003wmf01lfm6mazj` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #61 pre-polish)** | `reasoning-v1` (1024t) | **258.4** | 1,009.2 | 293.29 | `a75fc3ec95` (`tokSTotal 310.2`) · `cmx84889z003mmf01rm37e70v` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #61 pre-polish)** | `code-v1` (1024t) | **256.9** | 885.5 | 275.54 | `a75fc3ec95` (`tokSTotal 297.8`) · `cmx848lrc003pmf01cfgo4rt6` |
| **1× B70 (c3) · DFlash2 (`INK_SPEC=7`, Mega-Win #61)** | `reasoning-v1` (1024t) | **212.4** | 800.6 | 368.94 | `a75fc3ec95` (`tokSTotal 254.4`) · `cmx846aen003fmf01pdeg6piy` |
| **1× B70 (c3) · DFlash2 (`INK_SPEC=7`, Mega-Win #61)** | `code-v1` (1024t) | **196.3** | 690.6 | 347.54 | `a75fc3ec95` (`tokSTotal 227.4`) · `cmx846rtk003imf011rnndzau` |
| **1× B70 (c1) · DFlash2 (`INK_SPEC=7`, Mega-Win #61)** | `reasoning-v1` (1024t) | **209.9** | 781.3 | 376.31 | `a75fc3ec95` (`tokSTotal 251.0`) · `cmx8449pb0038mf01doxf9l17` |
| **1× B70 (c1) · DFlash2 (`INK_SPEC=7`, Mega-Win #61)** | `code-v1` (1024t) | **201.3** | 671.8 | 359.18 | `a75fc3ec95` (`tokSTotal 232.3`) · `cmx844r9h003bmf011t1zt2sc` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #60)** | `code-v1` (1024t) | **281.3** | 1,016.1 | 238.79 | `9824cb27ce` (`tokSTotal 326.9`; Win #59 `295.4` remains all-time 4× peak) · `cmx7vqobp002amf01qt9mk7or` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #60)** | `reasoning-v1` (1024t) | **277.2** | **1,135.7** | 259.53 | `9824cb27ce` (`tokSTotal 334.4`) · `cmx7vqbtz0027mf01ia546qs2` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #60)** | `code-v1` (1024t) | **278.5** | 883.3 | 275.22 | **NEW ALL-TIME `2×B70` WORLD RECORD (`+20.4` overall / `+32.5` `code-v1`, `tokSTotal 320.7`)!** · `cmx7vovam0023mf01t94vnsld` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #60)** | `reasoning-v1` (1024t) | **254.5** | 1,009.1 | 292.33 | `9824cb27ce` (`tokSTotal 305.6`) · `cmx7vohev0020mf01hg6d8ivv` |
| **1× B70 (c3) · DFlash2 (`INK_SPEC=7`, Mega-Win #60)** | `reasoning-v1` (1024t) | **218.0** | 795.5 | 368.39 | **NEW ALL-TIME `1×B70` WORLD RECORD (`+11.3`, `tokSTotal 259.9`)!** · `cmx7vmjd9001tmf01yg81gp9r` |
| **1× B70 (c3) · DFlash2 (`INK_SPEC=7`, Mega-Win #60)** | `code-v1` (1024t) | **212.6** | 690.1 | **347.23** | **NEW ALL-TIME `1×B70 code-v1` & TTFT RECORD (`tokSTotal 244.9`)!** · `cmx7vn03u001wmf01kv200u3v` |
| **1× B70 (c1) · DFlash2 (`INK_SPEC=7`, Mega-Win #60)** | `reasoning-v1` (1024t) | **214.5** | 780.8 | 376.53 | `9824cb27ce` (`tokSTotal 255.8`) · `cmx7vkism001mmf01czq8kjzd` |
| **1× B70 (c1) · DFlash2 (`INK_SPEC=7`, Mega-Win #60)** | `code-v1` (1024t) | **209.5** | 684.0 | 356.69 | `9824cb27ce` (`tokSTotal 241.6`) · `cmx7vl081001pmf01s562xzqw` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #59)** | `code-v1` (1024t) | **295.4** | 1,020.7 | 235.71 | **ALL-TIME WORLD RECORD (`+25.8` code-v1 / `+8.9` overall, `tokSTotal 342.3`)!** · `cmx7n3tzs000tmf01pkdfrzjr` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #59)** | `reasoning-v1` (1024t) | **278.9** | 1,134.7 | 259.92 | `e031f99056` (`tokSTotal 335.7`) · `cmx7n3htp000qmf01r7r2du0g` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #59)** | `reasoning-v1` (1024t) | **258.1** | 1,012.2 | 292.35 | **ALL-TIME `2×B70` RECORD — FIRST 255+ (`tokSTotal 310.3` FIRST 310+!)** · `cmx7mxmnx000jmf01xfgaobgn` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #59)** | `code-v1` (1024t) | **246.0** | 876.8 | 276.00 | `e031f99056` (`tokSTotal 285.5`) · `cmx7my0bl000mmf011uy215xp` |
| **1× B70 (c1) · DFlash2 (`INK_SPEC=7`, Mega-Win #59)** | `code-v1` (1024t) | **205.9** | 678.2 | 356.90 | **ALL-TIME `1×B70 code-v1` RECORD (`tokSTotal 237.9`)!** · `cmx7mu3wq0008mf012l2k0cus` |
| **1× B70 (c1) · DFlash2 (`INK_SPEC=7`, Mega-Win #59)** | `reasoning-v1` (1024t) | **204.1** | 786.3 | 375.93 | `e031f99056` (`tokSTotal 244.7`) · `cmx7mtn660005mf01qg1nyknw` |
| **1× B70 (c3) · DFlash2 (`INK_SPEC=7`, Mega-Win #59)** | `reasoning-v1` (1024t) | **203.9** | 800.6 | 368.46 | `e031f99056` (`tokSTotal 244.7`) · `cmx7mvofk000cmf01nwdjjkgx` |
| **1× B70 (c3) · DFlash2 (`INK_SPEC=7`, Mega-Win #59)** | `code-v1` (1024t) | **199.3** | **693.4** | **349.50** | **NEW `1×B70 code-v1` PREFILL & TTFT RECORDS (`tokSTotal 230.7`)!** · `cmx7mw5rf000fmf014rhohbas` |
| **1× B70 (c3) · DFlash2 (`INK_SPEC=7`, Mega-Win #58)** | `reasoning-v1` (1024t) | **206.7** | **804.3** | **370.22** | **FIRST 200+ `1×B70` LOCALMAXXING RECORD (`+8.0` vs Win #52, `tokSTotal 248.7`)!** · `cmx5m2zdm00bho90100sqkuwb` |
| **1× B70 (c1) · DFlash2 (`INK_SPEC=7`, Mega-Win #58)** | `code-v1` (1024t) | **196.4** | 671.8 | 359.46 | **NEW `1×B70 c1 code-v1` RECORD (`tokSTotal 227.1`)!** · `cmx5m1d3000bdo901ub7svnuk` |
| **1× B70 (c1) · DFlash2 (`INK_SPEC=7`, Mega-Win #58)** | `reasoning-v1` (1024t) | **189.3** | 780.0 | 376.91 | `94d6e57f70` (`tokSTotal 228.1`) · `cmx5m0upg00bao9011jhjjwjf` |
| **1× B70 (c3) · DFlash2 (`INK_SPEC=7`, Mega-Win #58)** | `code-v1` (1024t) | **188.1** | 687.5 | 352.44 | `94d6e57f70` (`tokSTotal 218.9`) · `cmx5m3hm800bko901oukuceq6` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #58)** | `reasoning-v1` (1024t) | **248.8** | 981.2 | 301.66 | `94d6e57f70` (`tokSTotal 298.1`) · `cmx5m56oo00boo901zaneokrc` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #58)** | `code-v1` (1024t) | **221.4** | 861.3 | 279.49 | `94d6e57f70` (`tokSTotal 257.9`) · `cmx5m5m8z00bro901uguiqzms` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #58)** | `code-v1` (1024t) | **269.2** | 1,019.5 | 238.56 | `94d6e57f70` (`tokSTotal 313.4`) · `cmx5m8zf000byo901kwd3fopg` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #58)** | `reasoning-v1` (1024t) | **238.7** | 1,140.9 | 259.36 | `94d6e57f70` (`tokSTotal 290.4`) · `cmx5m8m2400bvo901edui9tec` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #57)** | `reasoning-v1` (1024t) | **286.5** | 1,133.8 | 260.19 | **NEW ALL-TIME WORLD RECORD (`+9.1`, FIRST 285+!, `tokSTotal 343.9`)!** · `cmx5hbrw600a4o901me5u3wjt` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #57)** | `code-v1` (1024t) | **269.6** | 1,011.7 | 239.19 | **NEW ALL-TIME `code-v1` 1024t RECORD (`+1.4`, `tokSTotal 313.8`)!** · `cmx5hc6t700a7o901bucan5i0` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #57)** | `code-v1` (1024t) | **248.8** | 881.0 | 275.83 | `86c0c94756` (`tokSTotal 288.8`) · `cmx5ha8r6009xo901ty6skiyo` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #57)** | `reasoning-v1` (1024t) | **207.0** | 1,002.0 | 293.40 | `86c0c94756` (`tokSTotal 251.3`) · `cmx5h9u4y009uo901suwfd72j` |
| **1× B70 (c3) · DFlash2 (`INK_SPEC=7`, Mega-Win #57)** | `code-v1` (1024t) | **188.8** | 678.5 | 352.13 | `86c0c94756` (`tokSTotal 218.4`) · `cmx5h87wh009qo901r6dcfj1z` |
| **1× B70 (c3) · DFlash2 (`INK_SPEC=7`, Mega-Win #57)** | `reasoning-v1` (1024t) | **169.6** | 793.7 | 371.69 | `86c0c94756` (`tokSTotal 205.8`) · `cmx5h7po3009no9011snvs62j` |
| **1× B70 (c1) · DFlash2 (`INK_SPEC=7`, Mega-Win #57)** | `reasoning-v1` (1024t) | **190.1** | 776.0 | 379.20 | `86c0c94756` (`tokSTotal 229.1`) · `cmx5h5hga009go9014ncutip3` |
| **1× B70 (c1) · DFlash2 (`INK_SPEC=7`, Mega-Win #57)** | `code-v1` (1024t) | **188.4** | 674.2 | 357.47 | **NEW `1×B70 c1 code-v1` RECORD (`tokSTotal 218.5`)!** · `cmx5h60q7009jo901nn6245hu` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #56)** | `reasoning-v1` (1024t) | **271.9** | 1,130.6 | 261.82 | `ba7e2d95ad` (`tokSTotal 327.5`) · `cmx5dbjp5008do901gmtf83ly` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #56)** | `code-v1` (1024t) | **242.0** | 1,011.2 | 240.89 | `ba7e2d95ad` (`tokSTotal 283.9`) · `cmx5dbxgz008go901tyrg9a4u` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #56)** | `reasoning-v1` (1024t) | **253.9** | 999.1 | 294.84 | **NEW ALL-TIME `2×B70 TP=2` RECORD — FIRST 250+ (`tokSTotal 304.7`)!** · `cmx5d9n5d0086o901grw3lstu` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #56)** | `code-v1` (1024t) | **241.3** | 875.8 | 275.19 | `ba7e2d95ad` (`tokSTotal 279.9`) · `cmx5da1w00089o901fvszwsh3` |
| **1× B70 (c3) · DFlash2 (`INK_SPEC=7`, Mega-Win #56)** | `reasoning-v1` (1024t) | **198.2** | 792.4 | 371.64 | `ba7e2d95ad` (`tokSTotal 238.1`) · `cmx5d7l39007yo901uefyftkx` |
| **1× B70 (c3) · DFlash2 (`INK_SPEC=7`, Mega-Win #56)** | `code-v1` (1024t) | **198.2** | 688.1 | 350.75 | `ba7e2d95ad` (`tokSTotal 229.3`) · `cmx5d840f0081o9012wew3mcv` |
| **1× B70 (c1) · DFlash2 (`INK_SPEC=7`, Mega-Win #56)** | `reasoning-v1` (1024t) | **186.7** | 774.5 | 380.44 | `ba7e2d95ad` (`tokSTotal 225.2`) · `cmx5d5f39007ro901kqn2iuzu` |
| **1× B70 (c1) · DFlash2 (`INK_SPEC=7`, Mega-Win #56)** | `code-v1` (1024t) | **181.9** | 680.8 | 357.63 | `ba7e2d95ad` (`tokSTotal 212.3`) · `cmx5d5xem007uo901uo0rqekr` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #55)** | `reasoning-v1` (1024t) | **277.4** | 1,128.3 | 259.69 | **NEW ALL-TIME 1024t DECODE RECORD (`+6.7` vs Win #48 `270.7`, `tokSTotal 334.5`)!** · `cmx5b37jh0063o901kx5s9mkt` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #55)** | `code-v1` (1024t) | **261.8** | 1,029.0 | 238.74 | `9720f0f6c9` (`tokSTotal 305.3`) · `cmx5b3kqc0066o901kdqqe5g5` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #55)** | `reasoning-v1` (1024t) | **249.3** | 998.9 | 294.28 | **NEW ALL-TIME `2×B70 TP=2 reasoning-v1` RECORD (`tokSTotal 299.8`)!** · `cmx5b1avr005wo9012n691st7` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #55)** | `code-v1` (1024t) | **242.2** | 878.6 | 275.23 | `9720f0f6c9` (`tokSTotal 281.5`) · `cmx5b1pha005zo901ey64nhnc` |
| **1× B70 (c3) · DFlash2 (`INK_SPEC=7`, Mega-Win #55)** | `reasoning-v1` (1024t) | **196.1** | 795.5 | 372.08 | `9720f0f6c9` (`tokSTotal 236.0`) · `cmx5az7vt005po901jlfrwjoc` |
| **1× B70 (c3) · DFlash2 (`INK_SPEC=7`, Mega-Win #55)** | `code-v1` (1024t) | **172.5** | 685.2 | **349.99** | **NEW `1×B70 code-v1` TTFT RECORD (`tokSTotal 201.4`)!** · `cmx5azqtj005so901ihroo5m7` |
| **1× B70 (c1) · DFlash2 (`INK_SPEC=7`, Mega-Win #55)** | `reasoning-v1` (1024t) | **190.2** | 776.9 | 379.69 | `9720f0f6c9` (`tokSTotal 229.0`) · `cmx5ax1ob005io901ktbqq3xq` |
| **1× B70 (c1) · DFlash2 (`INK_SPEC=7`, Mega-Win #55)** | `code-v1` (1024t) | **172.3** | 675.0 | 354.79 | `9720f0f6c9` (`tokSTotal 200.9`) · `cmx5axkzy005lo901z3f8unlr` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #54)** | `reasoning-v1` (1024t) | **263.0** | 1,126.1 | 260.35 | `ddd54face1` (`tokSTotal 317.1`) · `cmx56mgl90051o901r9d991zh` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #54)** | `code-v1` (1024t) | **252.1** | **1,031.4** | 239.49 | **NEW ALL-TIME `code-v1` PREFILL RECORD (`tokSTotal 294.8`)!** · `cmx56mtbi0054o901692zou4v` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #54)** | `reasoning-v1` (1024t) | **242.3** | 1,004.8 | 293.58 | `ddd54face1` (`tokSTotal 292.1`) · `cmx56kieb004uo9019c0g4ckm` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #54)** | `code-v1` (1024t) | **233.8** | 876.5 | 276.11 | `ddd54face1` (`tokSTotal 272.1`) · `cmx56kx2q004xo9016mdo1zoi` |
| **1× B70 (c3) · DFlash2 (`INK_SPEC=7`, Mega-Win #54)** | `reasoning-v1` (1024t) | **195.3** | 789.5 | 371.63 | `ddd54face1` (`tokSTotal 234.9`) · `cmx56ih0i004no9010cqhp9e5` |
| **1× B70 (c3) · DFlash2 (`INK_SPEC=7`, Mega-Win #54)** | `code-v1` (1024t) | **189.9** | **689.6** | 351.00 | **NEW `1×B70 code-v1` PREFILL RECORD (`tokSTotal 220.6`)!** · `cmx56iyyc004qo9019954t26k` |
| **1× B70 (c1) · DFlash2 (`INK_SPEC=7`, Mega-Win #54)** | `reasoning-v1` (1024t) | **192.7** | 780.9 | 380.33 | `ddd54face1` (`tokSTotal 232.1`) · `cmx56g9zr004go901p5ag6n85` |
| **1× B70 (c1) · DFlash2 (`INK_SPEC=7`, Mega-Win #54)** | `code-v1` (1024t) | **182.5** | 680.3 | 358.68 | `ddd54face1` (`tokSTotal 212.7`) · `cmx56gszy004jo9016okpy3bx` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #53)** | `code-v1` (1024t) | **268.2** | **1,030.2** | **235.70** | **NEW ALL-TIME `code-v1` 1024t (`+13.7`) & PREFILL RECORD (`tokSTotal 312.3`)!** · `cmx517bh1002zo901d6siwuga` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #53)** | `reasoning-v1` (1024t) | **262.2** | **1,151.4** | **256.20** | **NEW ALL-TIME PREFILL & `reasoning-v1` TTFT RECORD (`tokSTotal 317.2`)!** · `cmx516yft002wo901l77hmqet` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #53)** | `reasoning-v1` (1024t) | **244.5** | 1,008.4 | 292.39 | `885aa4e7f9` (`tokSTotal 294.8`) · `cmx5154hg002po9011lvwjzvy` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #53)** | `code-v1` (1024t) | **235.8** | 887.2 | 274.25 | `+5.5` vs Win #52 (`tokSTotal 274.9`) · `cmx515k68002so901jb7ofot9` |
| **1× B70 (c3) · DFlash2 (`INK_SPEC=7`, Mega-Win #53)** | `code-v1` (1024t) | **198.6** | **688.4** | **350.13** | **NEW ALL-TIME `1×B70 code-v1` 1024t (`+8.4`) & TTFT RECORD (`tokSTotal 230.1`)!** · `cmx513o8v002lo901x6x7hqvh` |
| **1× B70 (c3) · DFlash2 (`INK_SPEC=7`, Mega-Win #53)** | `reasoning-v1` (1024t) | **181.7** | 794.0 | 371.95 | `885aa4e7f9` (`tokSTotal 219.6`) · `cmx51368t002io9015z6qyslv` |
| **1× B70 (c1) · DFlash2 (`INK_SPEC=7`, Mega-Win #53)** | `reasoning-v1` (1024t) | **191.5** | 778.7 | 378.85 | `885aa4e7f9` (`tokSTotal 231.1`) · `cmx510ysv002bo9013js90jnr` |
| **1× B70 (c1) · DFlash2 (`INK_SPEC=7`, Mega-Win #53)** | `code-v1` (1024t) | **186.1** | 675.8 | 358.09 | `+12.0` vs Win #52 c1 (`tokSTotal 216.5`) · `cmx511hu9002eo901kawzcvjt` |
| **1× B70 (c3) · DFlash2 (`INK_SPEC=7`, Mega-Win #52)** | `reasoning-v1` (1024t) | **198.7** | **798.2** | **372.25** | **NEW ALL-TIME `1×B70` 1024t RECORD (`+7.1` vs Win #51, `tokSTotal 239.2`)!** · `cmx4t48nm000foh01j43sen49` |
| **1× B70 (c3) · DFlash2 (`INK_SPEC=7`, Mega-Win #52)** | `code-v1` (1024t) | **187.9** | 679.3 | **355.43** | `dde107901b` (`tokSTotal 218.5`) · `cmx4t4t1n000ioh014dqsa1fj` |
| **1× B70 (c1) · DFlash2 (`INK_SPEC=7`, Mega-Win #52)** | `code-v1` (1024t) | **174.1** | **681.5** | 356.58 | `+5.9` vs Win #51 c1 (`tokSTotal 203.3`) · `cmx4t2kv3000boh01bd8c2x5z` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #52)** | `reasoning-v1` (1024t) | **249.2** | 1,010.6 | 292.89 | **NEW ALL-TIME `2×B70 TP=2` RECORD (`+5.8` vs Win #51, `tokSTotal 299.9`)!** · `cmx4t69xp000moh01n4y2dpg1` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #52)** | `code-v1` (1024t) | **230.3** | 879.1 | **274.14** | `dde107901b` (`tokSTotal 268.2`) · `cmx4t6pu7000poh01mwffud18` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #52)** | `code-v1` (1024t) | **249.7** | **1,028.9** | **235.14** | **NEW ALL-TIME `code-v1` PREFILL & TTFT RECORD (`tokSTotal 292.1`)!** · `cmx4t8i53000woh01bkwrvu9b` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #52)** | `reasoning-v1` (1024t) | **254.6** | 1,140.1 | 257.87 | `dde107901b` (`tokSTotal 308.0`) · `cmx4t84vm000toh01eg4fxfhn` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #51)** | `code-v1` (1024t) | **254.5** | **1,023.9** | **236.60** | **ALL-TIME `code-v1` 1024t RECORD (`+22.7` vs Win #48, `tokSTotal 297.8`)!** · `cmx4ltgw70034qp01ws33ofy6` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Mega-Win #51)** | `reasoning-v1` (1024t) | **265.0** | **1,142.7** | **257.28** | **ALL-TIME PREFILL & TTFT RECORD (`tokSTotal 320.9`)!** · `cmx4lt3c90031qp015mtcicl8` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #51)** | `code-v1` (1024t) | **249.0** | 881.7 | 274.49 | **NEW TP=2 RECORD (`+26.8` vs Win #47, `tokSTotal 288.8`)!** · `cmx4lrk9p002xqp01d4li4rie` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Mega-Win #51)** | `reasoning-v1` (1024t) | **243.4** | **1,014.7** | **291.71** | **NEW TP=2 RECORD (`+8.0` vs Win #47, `tokSTotal 293.3`)!** · `cmx4lr5t0002uqp01fimf2tf3` |
| **1× B70 (c3) · DFlash2 (`INK_SPEC=7`, Mega-Win #51)** | `reasoning-v1` (1024t) | **191.6** | 786.3 | 372.19 | `2511afcb8e` (`tokSTotal 230.5`) · `cmx4lvos00037qp01ys941b6h` |
| **1× B70 (c1) · DFlash2 (`INK_SPEC=7`, Mega-Win #51)** | `reasoning-v1` (1024t) | **187.8** | 778.8 | 378.30 | `2511afcb8e` (`tokSTotal 226.3`) · `cmx4loxh6002nqp01dub0vds3` |
| **1× B70 (c1) · DFlash2 (`INK_SPEC=7`, Mega-Win #51)** | `code-v1` (1024t) | **168.2** | 677.9 | 356.69 | `2511afcb8e` (`tokSTotal 196.4`) · `cmx4lph31002qqp01w3xa1jwx` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Win #49+#50A)** | `reasoning-v1` (1024t) | **261.3** | **1,137.8** | **257.51** | `5c14b86669` (`tokSTotal 315.6`) · `cmx4g54q0001bqp01x92rtm6l` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Win #49+#50A)** | `code-v1` (1024t) | **224.2** | **1,028.8** | **236.59** | **ALL-TIME CODE PREFILL RECORD (`tokSTotal 264.4`)!** · `cmx4g5ixg001eqp01ez3v0mno` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Win #49+#50A)** | `reasoning-v1` (1024t) | **234.6** | **1,005.8** | **292.52** | `5c14b86669` (`tokSTotal 283.4`) · `cmx4g3ach0014qp01ga5tsz4h` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Win #49+#50A)** | `code-v1` (1024t) | **206.4** | 889.5 | 272.06 | `5c14b86669` (`tokSTotal 242.0`) · `cmx4g3pwh0017qp01p4pzsxve` |
| **1× B70 · DFlash2 (`INK_SPEC=7`, Win #49+#50A)** | `reasoning-v1` (1024t) | **185.5** | 773.6 | 378.85 | `5c14b86669` (`tokSTotal 223.7`) · `cmx4g1a5h000xqp014gf8agol` |
| **1× B70 · DFlash2 (`INK_SPEC=7`, Win #49+#50A)** | `code-v1` (1024t) | **189.0** | 670.4 | 358.93 | `5c14b86669` (`tokSTotal 218.8`) · `cmx4g1rsq0010qp01y5gjp9c6` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Win #48)** | `reasoning-v1` (1024t) | **270.7** | **1,038.8** | **283.99** | **ALL-TIME 1024t DECODE RECORD (`+15.0%` vs TP=2, `+36.9%` vs 1×B70, `tokSTotal 325.0`)!** · `cmx48hqlv00jhll01j9e872sv` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Win #48)** | `code-v1` (1024t) | **231.8** | **975.5** | **246.84** | `ad89ab4faf` (`tokSTotal 272.1`) · `cmx48i4xb00jkll013jl3g61y` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Win #48)** | `code-v1` (256t) | **326.3** | **973.1** | **247.66** | **ALL-TIME 256t RECORD (`tokSTotal 482.8`)!** · `cmx48g10c00ikll01itfjs9ri` |
| **4× B70 TP=4 (`INK_TP4`) · DFlash2 (Win #48)** | `reasoning-v1` (256t) | **316.5** | **1,047.9** | **281.52** | `ad89ab4faf` (`tokSTotal 506.7`) · `cmx48fw5200ihll0134m2m3l4` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Win #47)** | `reasoning-v1` (1024t) | **235.4** *(peak 237.5)* | **1,003.6** | **292.9** | `10490d6e6b` (`tokSTotal 284.7`) · `cmx450whv00cpll01km2q2qtj` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Win #47)** | `code-v1` (1024t) | **222.2** *(peak 239.0)* | — | **272.2** | `10490d6e6b` (`tokSTotal 259.4`) · `cmx451cbe00csll01qdeefo2f` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Win #46)** | `reasoning-v1` (1024t) | **227.1** | — | — | `848861227e` · `cmx42glxp00b2ll019qha9ljp` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Win #46)** | `code-v1` (1024t) | **211.4** | — | — | `848861227e` · `cmx42h1iy00b5ll01y11rjobg` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Win #45)** | `code-v1` (1024t) | **225.1** *(peak 246.2)* | — | — | `c2b0520c2a` · `cmx3zmwtr004wll01vpznbhue` |
| **2× B70 TP=2 (`INK_TP2`) · DFlash2 (Win #45)** | `reasoning-v1` (1024t) | **224.7** *(peak 235.1)* | — | — | `c2b0520c2a` · `cmx3zmv7f004tll01aulw13m9` |
| **1× B70 · DFlash2 (`INK_SPEC=7`, Win #44)** | `reasoning-v1` (1024t) | **197.7** | 794.3 | 371.41 | **`+10.0` vs Win #39 · `107.4%` BW-norm eff vs #1 Blackwell RTX PRO 6000!** · `cmx3vxaw5000tll01qtgp73zm` |
| **2× B70 Split (cut 25, 1M) · DFlash2 (Win #44)** | `reasoning-v1` (1024t) | **191.7** *(peak 192.5)* | 848.8 | 348.75 | `d45cfe8a7f` · `cmx3vycra000wll01q6xnaxjs` |
| **1× B70 · DFlash2 (`INK_SPEC=7`, Win #44)** | `code-v1` (1024t) | **189.0** *(peak 191.7)* | 682.1 | 354.78 | `d45cfe8a7f` · `cmx3vwsv4000qll01lnzwjysy` |
| **1× B70 · DFlash2 (`INK_SPEC=7`, Win #44)** | `code-v1` (256t) | **230.9** *(peak 231.6)* | 686.8 | 353.51 | `d45cfe8a7f` · `cmx3vu4hz000cll01poy2r101` |
| **2× B70 Split (cut 25, 1M) · DFlash2 (Win #44)** | `reasoning-v1` (256t) | **229.5** | 854.9 | 347.42 | `d45cfe8a7f` · `cmx3vux5e000lll014arvm16m` |
| **1× B70 · DFlash2 (`INK_SPEC=7`, Win #44)** | `reasoning-v1` (256t) | **219.2** *(peak 241.3)* | 793.5 | 370.49 | `d45cfe8a7f` · `cmx3vu9hy000fll0161kzgx5o` |
| **2× B70 Split (cut 25, 1M) · DFlash2 (Win #39)** | `reasoning-v1` (1024t) | **191.2** | 850.5 | 348.0 | `0cafe6a303` · `cmx3hia1o00agny01ze2vupi6` |
| **1× B70 · DFlash2 (`INK_SPEC=7`, Win #39)** | `code-v1` (1024t) | **190.2** | 688.7 | 351.2 | `0cafe6a303` · `cmx3hcy5l007vny019r7jfya3` |
| **1× B70 · DFlash2 (`INK_SPEC=7`, Win #39)** | `reasoning-v1` (1024t) | **187.7** | 791.9 | 371.6 | `0cafe6a303` · `cmx3hdgm80089ny01s63ytlvc` |
| **1× B70 · DFlash2 (`INK_SPEC=7`, Win #36)** | `code-v1` (1024t) | **181.8** *(peak 187.9)* | 684.6 | 352.0 | `78.1%` accept, `3.724` meanLen · `cmx39koeq0026ny01slozp0z3` |
| **1× B70 · DFlash2 (`INK_SPEC=7`, Win #36)** | `reasoning-v1` (1024t) | **180.5** *(peak 183.7)* | 791.7 | 370.4 | `73.8%` accept, `3.657` meanLen · `cmx39l7ok0029ny01pu7mdteq` |
| **2× B70 Split (cut 25, 1M) · DFlash2 (Win #36)** | `reasoning-v1` (1024t) | **171.6** *(peak 178.2)* | 845.3 | 348.1 | `74.6%` accept, `3.531` meanLen · `cmx39lxjr002cny01x32heuru` |
| **1× B70 · DSpark (`INK_SPEC=7`, Win #35)** | `code-v1` (1024t) | **174.1** | 700.0 | 343.4 | `cmx31qg420008ny01gis9m6kb` |
| **1× B70 · DSpark (`INK_SPEC=7`, Win #35)** | `reasoning-v1` (1024t) | **170.0** | 802.3 | 367.3 | `cmx31qgda000bny010obvsj2l` |
| **1× B70 · Plain (no drafter, Win #35)** | `reasoning-v1` (1024t) | **100.5** | 819.3 | 360.1 | `cmx31qgkc000fny01kv16x3eh` |
| **2× B70 Split (cut 25, 1M) · DSpark (Win #35)** | `reasoning-v1` (1024t) | **159.7** | 861.1 | 342.6 | `cmx31qgrj000jny01nvcwtxmp` |

### Direct CLI, Cold 12-Prompt OpenAI Suite & Concurrency Matrices

| Mode | Hardware | Verified Performance |
|---|---|---|
| **4× B70 Symmetric TP=4 + DFlash2 (`ink_run`, `INK_TP4`, Mega-Win #62)** | 4× B70 (128 GiB) | **336.19 / peak 336.64 tok/s** (`code 320t` `+3.05%` Win #62 SOLO, `p300` **`316.88`** `+3.64%`, `DSp code320` **`256.85 / pk 257.89`**, `M=8` `264.16 / pk 264.66`, `M=1` **`125.43 tok/s`** [**`+3.35%` Mega-Win #62 NEW ALL-TIME M=1 RECORD!**], `long3k` **`168.25 / pk 169.09`**, `9.31 GiB`/card) · **1,524.1 / 1,506.2 / 1,442.0 tok/s** 3K/36K/100K prefill · **339.78 tok/s** @ 60K · **299.95 tok/s** @ 100K (`8.90 GiB`/card) · **1M ctx (`13.63 GiB`)** · **2M ctx LIVE (`22.30 GiB`, `9.10 GiB` free, `214.14 tok/s` smoke)** · **262.16 CB100** Win #60 peak (`259.04` Win #62 `d2d1c7db82` `+2.79` / `265.30` med100 / `205.47` full / `193.94` wall / `138.6 ms` TTFT, `18.61 s` boot, `0.0%` idle CPU) |
| **2× B70 Symmetric TP=2 + DFlash2 (`ink_run`, `INK_TP2`, Mega-Win #62)** | 2× B70 (64 GiB) | **306.71 / peak 307.85 tok/s** (`code 320t`, `+0.66%` Win #62 SOLO `300.76`, `M=1` `116.08 / pk 116.56`, `DSp code320` **`235.95 / pk 242.64`**, `M=8` `231.26 / pk 232.62`, `10.63 GiB`/card, `0.0%` idle CPU) · **170.84 / pk 171.31 tok/s** (`long3k`) · **225.51 tok/s** @ 36K · **202.30 tok/s** @ 60K · **196.36 tok/s** @ 100K (`15.97 GiB`/card) · **1M ctx live (`25.81 GiB`, `5.59 GiB` free)** · **245.89 CB100 (FIRST `245+` TP=2 RECORD `+5.05`!) / 237.05 med100 / 187.71 full / 174.69 wall / `166.6 ms` TTFT** (ALL 4 NEW TP=2 DECODE RECORDS, `13.47 s` boot!) |
| **Single-User DFlash2 (`ink_run`, `INK_SPEC=7`, Mega-Win #62)** | 1× B70 (32 GiB) | **248.90 / peak 250.02 tok/s** (`code 320t`, `64K+DF2` `244.48`, `haiku` `196.00`, `6.19 s` fastest `1×B70` boot) · **149.85 tok/s** (`long1900 <2K`) · **134.85 tok/s** (`long 3K→768t`) · **168.0 tok/s** @ 60K · **191.13–195.23** CB100 & **ALL 5 NEW/TIED `1×B70 c3` (FIRST `195+` `195.23` / `196.30` med100 / FIRST `160+` `160.26` full / `149.17` wall / `225.4 ms` TTFT) & FIRST `191+` `c1` (`191.13`) RECORDS** on cold 12-prompt (12/12 bit-identical!) |
| **Single-User DSpark (`ink_run`, `INK_SPEC=7`, Win #39/Mega-Win #53)** | 1× B70 (32 GiB) | **189.90 tok/s** (`code 319t` c0; Win #53 c1 `code256` `179.46` `+0.12%`) · **175.67 tok/s** @ 3K doc-start summary (`768t` — **best >2K back!**) · **138.59–141.44 tok/s** cold 12-prompt (12/12 bit-identical) |
| **Single-User Plain (`ink_run`, Mega-Win #58–#62)** | 1× B70 (32 GiB) | **109.63 / peak 109.93 tok/s** (`code 128t` `1×B70` M=1; c3 `check-exact` `107.71` `code` / `105.12` `haiku` / `181.6–189.3` `4-seq`) · **103.67 tok/s** cold 12-prompt OpenAI suite · **97.12 tok/s** @ 3K · **2,015 tok/s** 3K prompt |
| **High-Concurrency Wide (`ink_run_multi`, Mega-Win #62 `d2d1c7db82`)** | 1× B70 (32 GiB) | **SOLO `ABBAAB` vs Win #61 (`6/6` widths `IDENTICAL` vs Win #19 oracle):** **`692.89 tok/s`** (`+1.17%` `W=32`); building on **460.67 tok/s** (`c=16 @ code/2K`), **669.14+ tok/s** (`c=32 @ code/2K`, `20.91/u`; **596.0 tok/s** HTTP SSE `lmx` matrix, `1,633 tok/s` 4K prefill), **506.90 tok/s** (`c=32 @ 1600t/2K`), **499.94 tok/s** (`c=32 @ 3000t/8K RING9=1`), and **1,622.3 tok/s** 3K wide prefill |
| **Data-Parallel Wide (`ink_run_multi`, `cards: [0, 1]`)** | 2× B70 (64 GiB) | Scales `c=32` to **`~1,338+ tok/s`** (`c=64 @ code/2K`, **beats `2×B70 TP=2` at high concurrency**); HTTP `llm-decode-bench` (`53a779e27e`): **770.4–808.4 tok/s** (`c=32 @ 0`, `24.1/u`) · **1,013.5–1,126.8 tok/s** (`c=64 @ 0`, `15.8–17.6/u`) · **610.0–679.8 tok/s** (`c=32 @ 4K`) |
| **Split+Wide Pipeline (`ink_run_multi`, `split=24`, `INK_SPLIT_PIPE=1`)** | 2× B70 (64 GiB) | **806.59 tok/s** (`W=32`, **`+0.64%` Mega-Win #62 — NEW ALL-TIME `2×` WIDE RECORD!**) · **449.15 tok/s** (`W=16 code 64t`) · **2,294 tok/s** 16K prefill · scales up to **`c=32 @ 32K` (1,048,576 KV positions @ 366.2 tok/s)**! |
| **6-Card Long Context (`ink_run`, cuts `7,15,23,30,37`)** | 6× B70 (192 GiB) | **4,794 tok/s** 100K prompt · **138.7 tok/s** 200K shared DSpark · **1,042,081-token needle** @ 891.6 prefill / **68.6 tok/s** DSpark |

### Choosing a Lossless Drafter: DFlash2 vs DSpark

`ink_run` automatically detects whether `INK_DRAFT=<gguf>` points to a **DFlash2** or **DSpark** GGUF (`0` configuration flags to flip — both are 100% bit-identical to Plain decode!):

| Property | **DFlash2** (`dflash2-Inkling-2-Mini-Q8_0.gguf`) | **DSpark** (`dspark-Inkling-2-Mini-Q8_0.gguf`) |
|---|---|---|
| **Source / Architecture** | Converted from `incoai/Inkling-2-Mini-DFlash2` (`514 MiB`); 5 SWA-2048 layers, `block_size=8`, grouped 2-tap dynamic depthwise conv, top-16 bilinear lattice selector (`after_correction` softcap `30.0`), Win #41 Q4_0 FFN + 48K LM head + XMX `AttnSpanXmxK<32>`, Win #44 calibrated adaptive speculation | `unsloth/Inkling-2-Mini-GGUF` (`402 MiB`); 3 layers with full-attention layer 1 |
| **Extra VRAM** | `~+496 MiB` total (`+645 MiB` base **`−148.6 MB` saved in Win #41**; constant `80 MiB` KV ring even at 1M ctx!) | `~+450 MiB` + linear KV cache on full-attention layer 1 |
| **`code 319t`–`320t` (EOS) / `haiku 64t`** | **241.49 tok/s** (Mega-Win #51 ALL-TIME 1×B70 RECORD, `2.32×` plain) / **180.07 tok/s** (Mega-Win #51, `+2.43%`) | **189.90 tok/s** (Win #39; Win #36 `184.80`) / 132.17 tok/s (Win #36) |
| **Cold 12-Prompt OpenAI Suite** | **175.35–179.42 tok/s** (Mega-Win #51, **`+26.8%` vs DSpark, `+73.1%` vs Plain**, `6.18–6.33 s` boot) | 138.59–141.44 tok/s (`+36.4%` vs Plain) |
| **`long1900` (`< 2K`, inside SWA-2048)** | **149.85 tok/s** (`+9.5%` vs DSpark, Win #36) | 136.90 tok/s |
| **`long3127` (`3K → 768t`, start of doc >2K back)** | **134.85 tok/s** (Mega-Win #51 `+2.52%`, pure SWA-2048) | **175.67 tok/s** (Mega-Win #51 `+2.67%`; full layer 1 sees >2K back!) |
| **Best For** | **Code, reasoning, math, chat, and recent-2K tasks** (fastest overall) | **Long-document needle / summarization referencing >2K tokens back** |

---

## 1. Prerequisites

- **OS & Driver:** Linux (tested on Ubuntu 24.04 LTS, kernel `xe` DRM driver + Level Zero runtime) with 1–6× **Intel Arc Pro B70 32 GiB** (`intel_gpu_bmg_g31`).
- **Host RAM:** ≥15 GiB RAM (the engine loads weights directly to GPU VRAM in bounded slices; keep one `icpx` compile running at a time on 16 GiB hosts).
- **Compiler:** Intel oneAPI DPC++/C++ Compiler **2026.1** (`/opt/intel/oneapi/setvars.sh`).
- **Python (for OpenAI HTTP Server):** Python 3.10+ with `aiohttp`, `jinja2`, and optionally `pillow` (for vision/image inputs).
- **Tokenizer helper (`tokhelper`):** Requires a local build of `llama.cpp` (only for vocabulary tokenization; all GPU inference runs natively in `ink_run` / `ink_run_multi`).

---

## 2. Clone and Download Model Weights

```bash
git clone https://github.com/steveseguin/b70-optimization-lab.git
cd b70-optimization-lab

# Download Inkling-2-Mini UD-IQ4_XS (15.73 GB) + optional lossless DSpark Q8_0 drafter (402 MiB) + optional vision projector
mkdir -p ~/models/Inkling-2-Mini-GGUF
hf download unsloth/Inkling-2-Mini-GGUF \
  --revision 45fd08764f2b0bf16b03a5483a80e5c7aaec8772 \
  --local-dir ~/models/Inkling-2-Mini-GGUF \
  Inkling-2-Mini-UD-IQ4_XS.gguf \
  dspark-Inkling-2-Mini-Q8_0.gguf \
  mmproj-BF16.gguf

# Optional (fastest overall for code/reasoning/math/chat/recent-2K):
# Download incoai/Inkling-2-Mini-DFlash2 and convert to Q8_0 GGUF -> dflash2-Inkling-2-Mini-Q8_0.gguf (514 MiB)
hf download incoai/Inkling-2-Mini-DFlash2 --local-dir ~/models/Inkling-2-Mini-DFlash2
# Convert ~/models/Inkling-2-Mini-DFlash2 to ~/models/Inkling-2-Mini-GGUF/dflash2-Inkling-2-Mini-Q8_0.gguf (Q8_0 GGUF)
```

---

## 3. Build the Engine (`ink_run` & `ink_run_multi`)

Source Intel oneAPI and build either (or both) binaries with `scripts/build.sh` (which applies strict IEEE flags `-fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -fsycl-targets=intel_gpu_bmg_g31`):

```bash
mkdir -p ~/inkling-bin

# 1. Single-user / DSpark / 2-6 card split engine (fastest c=1..8, INK_NVSP=1 & INK_Q6C=1 enabled by default)
experiments/own-xpu-runtime/inkling2/scripts/build.sh ink_run ~/inkling-bin/ink_run

# 2. High-concurrency wide serving engine (c=9..32 per card, 2xB70 DP c=64, 2xB70 Split+Wide PIPE up to 1M KV)
experiments/own-xpu-runtime/inkling2/scripts/build.sh ink_run_multi ~/inkling-bin/ink_run_multi
```

> **Tip:** Set `export TMPDIR=/path/to/fast-disk/tmp` before building if `/tmp` is small. Compiling `ink_run` takes ~5–7 minutes; `ink_run_multi` takes ~9–11 minutes. Run one build at a time on 16 GiB hosts.

Ensure Intel oneAPI runtime libraries are on `LD_LIBRARY_PATH` when running:

```bash
source /opt/intel/oneapi/setvars.sh > /dev/null 2>&1
```

---

## 4. Direct CLI Quick Test

### 1× B70 Plain vs Lossless DFlash2 / DSpark (`ink_run`)

`INK_DRAFT=<gguf>` automatically detects whether the GGUF is **DFlash2** or **DSpark** — no extra flag needed:

```bash
MODEL=~/models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ4_XS.gguf
DFLASH2=~/models/Inkling-2-Mini-GGUF/dflash2-Inkling-2-Mini-Q8_0.gguf
DSPARK=~/models/Inkling-2-Mini-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf

# Plain decode on card 0 (128 tokens)
~/inkling-bin/ink_run "$MODEL" 0 <prompt.tokens> 128 65536

# Lossless DFlash2 speculative decode on card 0 (bit-identical tokens & logits, up to 241.5 tok/s on code!)
INK_DRAFT="$DFLASH2" INK_SPEC=7 \
  ~/inkling-bin/ink_run "$MODEL" 0 <prompt.tokens> 128 65536

# Lossless DSpark speculative decode on card 0 (best for >2K long-doc needle/summarization)
INK_DRAFT="$DSPARK" INK_SPEC=7 \
  ~/inkling-bin/ink_run "$MODEL" 0 <prompt.tokens> 128 65536
```

### 4× B70 Symmetric Lockstep TP=4 (`ink_run`, Fastest Single-User Overall & Live 2M Context!)

Opt-in `INK_TP4=<c0>,<c1>,<c2>,<c3>` shards `n_ff` across all 128 experts (`320+320+256+256`, `INK_TP_NFF_SPLIT=1`, eliminating Binomial expert-routing skew) with `0 B`-private-stack dense/DF2/MixLive/MixSave/RmsNorm3/ApoDc/Rt ESIMD + 1-bar SLM MoE GU + barrier/SLM-free all-8 TP combine + DF2 QKV/conv/res fuse + 5L batched DF2 inj + fused `M=1` `moe_down+tp2_combine`, `6` Q / `2` KV heads per card on the 8 full-context apps (`−75%` full-KV VRAM), `50,256` vocab rows/card, exact IEEE-754 pairwise-tree pageable-host all-reduce (zero P2P / zero pinned memory), and hybrid spin-park `WorkerPool` (`0.0%` idle CPU) — up to **332.62 tok/s** peak on code (`331.99` mean **NEW ALL-TIME WORLD RECORD!**), **257.89 tok/s** DSpark, **339.78 tok/s** @ 60K, **299.95 tok/s** @ 100K (`8.90 GiB`/card), and **live 2M context on 4×B70** (`9.10 GiB` free/card):

```bash
# 4x B70 TP=4 + DFlash2 on cards 0,1,2,3 (331.99/332.62 tok/s code, 339.78 tok/s @ 60K, 299.95 tok/s @ 100K!)
INK_TP4=0,1,2,3 INK_DRAFT="$DFLASH2" INK_SPEC=7 \
  ~/inkling-bin/ink_run "$MODEL" 0 <prompt.tokens> 128 106496

# 4x B70 TP=4 + DFlash2 at full 2M context (2,097,152 tokens, ~22.30 GiB/card w/ DF2, 9.10 GiB free!)
INK_TP4=0,1,2,3 INK_UBATCH=512 INK_DRAFT="$DFLASH2" INK_SPEC=7 \
  ~/inkling-bin/ink_run "$MODEL" 0 <prompt.tokens> 128 2097152
```

### 2× B70 Symmetric Lockstep TP=2 (`ink_run`, Fast 2-Card Single-User & Live 1M Context)

Opt-in `INK_TP2=<c0>,<c1>` splits `n_ff` (`576+576` across all 128 experts, `INK_TP_NFF_SPLIT=1`) with `0 B`-private-stack dense/DF2/MixLive/MixSave/RmsNorm3/ApoDc/Rt ESIMD + 1-bar SLM MoE GU + barrier/SLM-free all-8 TP combine + DF2 QKV/conv/res fuse + 5L batched DF2 inj + fused `M=1` `moe_down+tp2_combine`, column-sliced `w:output`, half-weight upload, and the 8 full-attention apps (`−50%` full-KV VRAM) using **ordinary pageable host memory only (zero P2P, zero pinned/USM-host)** — up to **299.71 tok/s** peak on code (`297.68` mean), **116.56 tok/s** `M=1` plain (**ALL-TIME M=1 RECORD!**), **196.36 tok/s** @ 100K, and **1M context live on 2×B70** (`5.59 GiB` free/card):

```bash
# 2x B70 TP=2 + DFlash2 on cards 0 and 1 (up to 299.71 tok/s on code, 116.56 M=1, 196.36 tok/s @ 100K!)
INK_TP2=0,1 INK_DRAFT="$DFLASH2" INK_SPEC=7 \
  ~/inkling-bin/ink_run "$MODEL" 0 <prompt.tokens> 128 106496

# 2x B70 TP=2 + DFlash2 at full 1M context (1,048,576 tokens, ~25.81 GiB/card, 5.59 GiB free!)
INK_TP2=0,1 INK_UBATCH=512 INK_DRAFT="$DFLASH2" INK_SPEC=7 \
  ~/inkling-bin/ink_run "$MODEL" 0 <prompt.tokens> 128 1048576
```

### 2× B70 Pipeline Split Mode (`ink_run`, 128K–1M Context, Bit-Exact 1× Parity)

```bash
# Split across cards 0 and 1 at layer cut 25 with lossless DFlash2 (or swap DFLASH2 -> DSPARK for >2K needle)
INK_SPLIT=25 INK_SPLIT_CARDS=0 INK_DRAFT="$DFLASH2" INK_SPEC=7 \
  ~/inkling-bin/ink_run "$MODEL" 1 <prompt.tokens> 128 131072
```

---

## 5. OpenAI-Compatible HTTP Server (`serve/server.py`)

`serve/server.py` exposes `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/tokenize`, `/health`, and a built-in browser UI (`chat.html`) with SSE streaming, vision inputs, thinking/reasoning effort control (`reasoning_effort`), and optional prompt-cache saving.

### Build `tokhelper` and Install Server Files

```bash
# Edit dst/ref/gguf paths at the top of serve/install.sh if your layout differs, then:
experiments/own-xpu-runtime/inkling2/serve/install.sh ~/inkling-bin/ink_run
cp ~/inkling-bin/ink_run_multi /home/steve/inkling-serve/bin/ink_run_multi   # for wide serving
```

### Example Configurations (`INK_SERVE_CONFIG=/path/to/config.json`)

#### A. 1× B70 Interactive Chat + Lossless DFlash2 / DSpark (Fastest Single User, 64K–515K Auto-Tier)

Point `"INK_DRAFT"` to `dflash2-Inkling-2-Mini-Q8_0.gguf` (fastest for code, reasoning, math, chat & recent-2K tasks; `~+496 MiB` net VRAM after Win #41's `−148.6 MB` Q4_0 FFN/LM head savings with a constant `80 MiB` KV ring even at 1M ctx) or `dspark-Inkling-2-Mini-Q8_0.gguf` (best for long-document needle/summarization `>2K` back) — `ink_run` auto-detects the drafter type:

```json
{
  "model_name": "inkling-2-mini",
  "host": "0.0.0.0",
  "port": 8001,
  "cards": [0],
  "ctx_tiers": [65536, 131072, 300000, 515000],
  "default_max_tokens": 32768,
  "on_card": "experiments/own-xpu-runtime/inkling2/scripts/on-card.sh",
  "engine_bin": "/home/steve/inkling-serve/bin/ink_run",
  "gguf": "/path/to/Inkling-2-Mini-UD-IQ4_XS.gguf",
  "library": "/path/to/cache-lib",
  "load_at_start": true,
  "engine_env": {
    "INK_SERVE": "1",
    "INK_DRAFT": "/path/to/dflash2-Inkling-2-Mini-Q8_0.gguf",
    "INK_SPEC": "7",
    "INK_VISION": "/path/to/mmproj-BF16.gguf"
  }
}
```

#### B. 2× B70 Symmetric Lockstep TP=2 + DFlash2 (Fast 2-Card Single-User: 253.9 `reasoning-v1` [FIRST 250+!] / 249.0 `code-v1` 1024t, 235.62 CB100 / 228.66 med100 / 181.53 full / 169.26 wall Cold 12-Prompt RECORDS, & Live 1M Context!)

Set `"tp2": true` with `"cards": [[0, 1]]` (`serve/server.py` automatically launches `INK_TP2=0,1` with dual-card lock via `on-card.sh` and `@@TP2 0 1` handshake; `"tp2"` requires `seqs_per_card: 1` and is mutually exclusive with `"split"`). Add `1048576` to `"ctx_tiers"` (with `"INK_UBATCH": "512"`) for live 1M-context serving across two 32 GiB B70s:

```json
{
  "model_name": "inkling-2-mini",
  "host": "0.0.0.0",
  "port": 8001,
  "cards": [[0, 1]],
  "tp2": true,
  "ctx_tiers": [65536, 131072, 300000, 1048576],
  "default_max_tokens": 32768,
  "on_card": "experiments/own-xpu-runtime/inkling2/scripts/on-card.sh",
  "engine_bin": "/home/steve/inkling-serve/bin/ink_run",
  "gguf": "/path/to/Inkling-2-Mini-UD-IQ4_XS.gguf",
  "library": "/path/to/cache-lib",
  "load_at_start": true,
  "engine_env": {
    "INK_SERVE": "1",
    "INK_DRAFT": "/path/to/dflash2-Inkling-2-Mini-Q8_0.gguf",
    "INK_SPEC": "7",
    "INK_UBATCH": "512",
    "INK_VISION": "/path/to/mmproj-BF16.gguf"
  }
}
```

#### B2. 4× B70 Symmetric Lockstep TP=4 + DFlash2 (Fastest Single-User Overall: 286.5 `reasoning-v1` [FIRST 285+!] / 269.6 `code-v1` 1024t, 255.42 CB100 [FIRST 255+!] / 261.17 med100 [FIRST 260+!] / 202.96 full / 191.75 wall / 137.9 ms TTFT Cold 12-Prompt RECORDS, 0.0% Idle CPU, & Live 2M Context!)

Set `"tp4": true` with `"cards": [[0, 1, 2, 3]]` (`serve/server.py` automatically launches `INK_TP4=0,1,2,3` with quad-card lock via `on-card.sh` and `@@TP4` handshake; hybrid spin-park `WorkerPool` uses `0.0%` CPU when idle; `"tp4"` requires `seqs_per_card: 1` and is mutually exclusive with `"tp2"` / `"split"`). Add `2097152` to `"ctx_tiers"` (with `"INK_UBATCH": "512"`) for live 2M-context serving across four 32 GiB B70s:

```json
{
  "model_name": "inkling-2-mini",
  "host": "0.0.0.0",
  "port": 8001,
  "cards": [[0, 1, 2, 3]],
  "tp4": true,
  "ctx_tiers": [65536, 131072, 1048576, 2097152],
  "default_max_tokens": 32768,
  "on_card": "experiments/own-xpu-runtime/inkling2/scripts/on-card.sh",
  "engine_bin": "/home/steve/inkling-serve/bin/ink_run",
  "gguf": "/path/to/Inkling-2-Mini-UD-IQ4_XS.gguf",
  "library": "/path/to/cache-lib",
  "load_at_start": true,
  "engine_env": {
    "INK_SERVE": "1",
    "INK_DRAFT": "/path/to/dflash2-Inkling-2-Mini-Q8_0.gguf",
    "INK_SPEC": "7",
    "INK_UBATCH": "512",
    "INK_VISION": "/path/to/mmproj-BF16.gguf"
  }
}
```

#### C. 1× B70 High-Concurrency Wide (`c=32 @ 8K`, up to 669.14 tok/s @ code/2K, 596.0 tok/s HTTP SSE, 506.90 @ 1600t/2K, 499.94 tok/s @ 3000t/8K)

```json
{
  "model_name": "inkling-2-mini",
  "host": "0.0.0.0",
  "port": 8001,
  "cards": [0],
  "ctx_tiers": [8192],
  "seqs_per_card": 32,
  "seq_ctx": 8192,
  "on_card": "experiments/own-xpu-runtime/inkling2/scripts/on-card.sh",
  "engine_bin": "/home/steve/inkling-serve/bin/ink_run",
  "engine_multi_bin": "/home/steve/inkling-serve/bin/ink_run_multi",
  "gguf": "/path/to/Inkling-2-Mini-UD-IQ4_XS.gguf",
  "load_at_start": true,
  "engine_env": { "INK_SERVE": "1", "INK_RING9": "1" }
}
```

#### D. 2× B70 Data-Parallel Wide (`c=32` / `c=64 @ 8K`, scales to ~1,338 tok/s @ code/2K; beats 2×B70 TP=2 at high concurrency)

Use Config C above and change `"cards": [0, 1]` (or set `"seqs_per_card": 16` for `c=32` across 2 cards with higher per-user speed and up to `24K` context per stream).

#### E. 2× B70 Split+Wide Continuous Pipeline (`c=32 @ 24K–32K`, up to 1,048,576 Concurrent KV Positions!)

```json
{
  "model_name": "inkling-2-mini",
  "host": "0.0.0.0",
  "port": 8001,
  "cards": [[0, 1]],
  "split": "24",
  "ctx_tiers": [24576],
  "seqs_per_card": 32,
  "seq_ctx": 24576,
  "on_card": "experiments/own-xpu-runtime/inkling2/scripts/on-card.sh",
  "engine_bin": "/home/steve/inkling-serve/bin/ink_run",
  "engine_multi_bin": "/home/steve/inkling-serve/bin/ink_run_multi",
  "gguf": "/path/to/Inkling-2-Mini-UD-IQ4_XS.gguf",
  "load_at_start": true,
  "engine_env": { "INK_SERVE": "1", "INK_SPLIT_PIPE": "1" }
}
```

Launch and test:

```bash
INK_SERVE_CONFIG=/path/to/config.json python3 /home/steve/inkling-serve/server.py

curl -s http://127.0.0.1:8001/health
curl -s http://127.0.0.1:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"Write a Python binary search."}],"max_tokens":256}'
```

---

## 6. Concurrency × Context Benchmark Matrices (`llm-decode-bench v0.7.7`, Cold `INK_SERVE_SNAP=0`)

Measured on `steve-TURIND8-2L2T` (Intel Arc Pro B70 32 GiB, `0` GPU faults) using the LocalMaxxing `llm-decode-bench v0.7.7` harness against `serve/server.py` (baseline matrix captured on `53a779e27e`; production binaries are now Mega-Win #58 `94d6e57f70` `ink_run` and Wide Win #57 `86c0c94756` `ink_run_multi`, which raises 3K wide prefill `+17.85%` to **`1,622.3 tok/s`** via auto `ub=896`, hits **`596.0 tok/s` aggregate HTTP SSE decode @ `c=32` / `1,633 tok/s` 4K prefill** under `lmx speed-test matrix run`, and pushes direct `1×B70` wide records to **`460.67 tok/s` (`c=16 @ code/2K`, `28.79/u`)**, **`669.14 tok/s` (`c=32 @ code/2K`, `20.91/u`)**, **`506.90 tok/s` (`c=32 @ 1600t/2K`, FIRST 500+!)**, and **`499.94 tok/s` (`c=32 @ 3000t/8K RING9=1`)**). We report honest steady-state stream ITL throughput (`per_user_p50 × concurrency`) alongside prefill rates:

### 1× B70 Wide (`seqs_per_card=32`, `seq_ctx=8192`, `INK_RING9=1`)

| Context | Prefill (tok/s) | `c=1` | `c=4` | `c=8` | `c=16` | `c=32` |
|---|---:|---:|---:|---:|---:|---:|
| **0 (short)** | — | **96.8** (`96.8/u`) | **203.0** (`50.8/u`) | **290.1** (`36.3/u`) | **390.9** (`24.4/u`) | **517.4** (`16.2/u` · `582.0` bench agg) |
| **4k (~3K tok)** | 1,190* | **92.3** (`92.3/u`) | **182.9** (`45.7/u`) | **251.0** (`31.4/u`) | **307.5** (`19.2/u`) | *warmup-timeout (see note)* |

### 2× B70 Data-Parallel Wide (`cards=[0, 1]`, `seqs_per_card=32`, `seq_ctx=8192`, `INK_RING9=1`)

| Context | Prefill (tok/s) | `c=1` | `c=8` | `c=16` | `c=32` | `c=64` |
|---|---:|---:|---:|---:|---:|---:|
| **0 (short)** | — | **96.3** (`96.3/u`) | **396.6** (`49.6/u`) | **570.0** (`35.6/u`) | **770.4** (`24.1/u`) | **1,013.5** (`15.8/u` · `1,126.8` bench agg) |
| **4k (~3K tok)** | 1,190* | **91.6** (`91.6/u`) | **361.9** (`45.2/u`) | **429.8** (`26.9/u`) | **610.0** (`19.1/u`) | *warmup-timeout (see note)* |

### 2× B70 Split+Wide Pipeline (`cards=[[0, 1]]`, `split=24`, `INK_SPLIT_PIPE=1`, `seq_ctx=24576`)

| Context | Prefill (tok/s) | `c=1` | `c=8` | `c=16` | `c=32` |
|---|---:|---:|---:|---:|---:|
| **0 (short)** | — | **93.1** (`93.1/u`) | **275.8** (`34.5/u`) | **370.2** (`23.1/u`) | **584.7** (`18.3/u` · `669.2` bench agg) |
| **4k (~3K tok)** | **1,984** | **89.3** (`89.3/u`) | **234.2** (`29.3/u`) | **290.1** (`18.1/u`) | **447.2** (`14.0/u` · `583.1` bench agg) |
| **8k (~5.8K tok)** | **1,936** | **87.5** (`87.5/u`) | **231.2** (`28.9/u`) | **284.7** (`17.8/u`) | *(direct `bench_c32`: **575.1** @ 2K prompt)* |
| **16k (~11.5K tok)** | **2,294** | **84.6** (`84.6/u`) | **212.9** (`26.6/u`) | *warmup-timeout* | *warmup-timeout* |

> **Note on wide prefill & warmup timeouts (`*`):** In the `53a779e27e` baseline matrix above, wide mode defaulted to `seq_ubatch=512` (`1,190 tok/s` per card on cold 3K HTTP prefills), so 32 simultaneous cold 3K prefills took ~62s and hit `llm-decode-bench`'s default warmup timeout — **not** OOM. **Win #37 (`8aeb0a8298`)** resolved the `ub=512` bottleneck by raising automatic wide `ub` from `512 → 896` with live-VRAM admission fallback (`896 → 512`), lifting 3K wide prefill **`1,376.6 → 1,622.3 tok/s` (`+17.85%`)**, and **Wide Win #57 (`86c0c94756`)** pushed `1×B70 c=32` decode to **`669.14 tok/s` (`20.91/u`)**, `c=32 @ 1600t/2K` to **`506.90 tok/s` (FIRST 500+!)**, and `c=32 @ 3000t/8K RING9=1` to **`499.94 tok/s`** (`lmx speed-test matrix run` verified **`596.0 tok/s`** aggregate HTTP SSE decode @ `c=32` and **`1,633 tok/s`** 4K prefill on `1×B70`). Note that LocalMaxxing's `/api/inference-benchmarks` matrix submission endpoint currently accepts `vLLM`/`SGLang` reports only (`unsupported_matrix_engine: openai_proxy`), so our official LocalMaxxing entries are submitted via `lmx speed-test run custom` (**`94/94` `verifiedRun: true`**).

---

## 7. Key Environment Variables & Tuning

| Variable | Default | Description |
|---|---|---|
| `INK_TP4=<c0>,<c1>,<c2>,<c3>` | unset | Opt-in `4×B70` symmetric lockstep TP=4 (`ink_run`, Win #48–Mega-Win #58; `n_ff`-split `320+320+256+256` across all 128 experts + `0 B`-priv dense/DF2/MixLive/MixSave/RmsNorm3/ApoDc/Rt ESIMD + 1-bar SLM MoE GU + barrier/SLM-free all-8 TP combine + DF2 QKV/conv/res fuse + 5L batched DF2 inj + fused `M=1` `moe_down+tp2_combine`, `−75%` full-KV VRAM, 4-way partitioned prefill `+33–38%`, `SHARED_SUM` + native Zen-5 `AVX-512F` `n>=4096` + lock-free `AsyncErrState`, IEEE pairwise-tree pageable-host all-reduce, `0.0%` idle CPU spin-park `WorkerPool`, **live 2M ctx on 4×B70**; mutually exclusive with `INK_TP2`/`INK_SPLIT`) |
| `INK_TP2=<c0>,<c1>` | unset | Opt-in `2×B70` symmetric lockstep TP=2 (`ink_run`, zero P2P / zero pinned memory; `n_ff`-split `576+576` across all 128 experts + `0 B`-priv dense/DF2/MixLive/MixSave/RmsNorm3/ApoDc/Rt ESIMD + 1-bar SLM MoE GU + barrier/SLM-free all-8 TP combine + DF2 QKV/conv/res fuse + 5L batched DF2 inj + fused `M=1` `moe_down+tp2_combine`, 8-full-app head-parallel attention, live 1M ctx on 2×B70, `0.0%` idle CPU; mutually exclusive with `INK_TP4`/`INK_SPLIT`) |
| `INK_NVFP4_PARTIAL_PACK=1` | `1` | Mega-Win #58 (`Win #58A`) visit-prioritized partial NVFP4 scale-pack admission (greedily packs `18/20` complete GU+DN pairs = `42/44` visits = `95.5%` on `1×B70 64K+DF2` preserving `2,609.9 MiB` headroom; `+6.85%` CLI / `+8.64..+9.45` Cold CB100; `0` clean rollback) |
| `INK_DF2_QKV_FUSE=1` | `1` | Mega-Win #58 (`Win #58B`, `src/df2_qkv_fuse.hpp`) fused 384-WG DFlash2 Q+K+V projection `DspFfnQkvRegK<8>` (`15 → 5` launches/draft, `0 B priv/spill`; `0` clean rollback) |
| `INK_MIX_SAVE_NOPRIV=1` / `INK_MIX_DUP_SAVE_SKIP=1` | `1` | Mega-Win #58 (`Win #58C`, `src/mix_save_nopriv.hpp`) 11 zero-priv save-bearing mix kernels (`10,496 B → 0 B priv`) + fail-closed duplicate prelude save skip at apps 18 & 30 (`mix_out −12.2%`, `mix_save −33.3%`; `0` clean rollback) |
| `INK_APO_NOPRIV=1` | `1` | Mega-Win #58 (`Win #58D`, `src/attn_prep_nopriv.hpp`) scalarized zero-priv `ApoDcNoPrivK` / `ApoRtNoPrivK<8, true>` with 1-barrier `wg_sum_1bar` (`256 B → 0 B priv`, `attn_prep −14.4%`; `0` clean rollback) |
| `INK_TP_COMBINE_ALL8=1` | `1` (TP) | Mega-Win #57 (`Win #57A`, `src/tp2_combine_all8.hpp`) barrier-free, SLM-free all-8-slot TP local combine (`SG_BCAST`) for `n_ff`-split (`tp2_combine` `0.243 → 0.180 ms/step`; `0` clean bit-identical rollback) |
| `INK_DF2_CONV_FUSE=1` | `1` | Mega-Win #57 (`Win #57B`, `src/df2_conv_fuse.hpp`) DFlash2 side-0 dead FP32 store elimination + side-1 fused conv+residual epilogue (`−10` launches & `−2.21 MB/draft`; `0` clean bit-identical rollback) |
| `INK_DF2_INJ_BATCH=1` | `1` | Mega-Win #57 (`Win #57C`, `src/df2_inj_batch.hpp`) 5-layer batched DFlash2 context-injection K/V GEMV + batched `CtxKvBatch5K<8,128>` (`15 → 2` launches, `0.196 → 0.117 ms`; `0` clean bit-identical rollback) |
| `INK_RMS3_NOPRIV=1` | `1` | Mega-Win #57 (`Win #57D`, `src/rms_norm3_nopriv.hpp`, all builds incl. `INK_WIDE_MULTI`) zero-private-stack 3-job `RmsNorm3NoPrivK` (`8,960 B → 0 B` priv, 1-barrier `wg_sum_1bar`, `−23.3%`; `0` clean bit-identical rollback) |
| `INK_DF2_INJ_GEMV=1` | `1` | Mega-Win #56 (`Win #56A`, `src/df2_inj_gemv.hpp`) register-only `Q8PR2Il4K<M>` (`M ∈ [4..8]`, `1,024 B → 0 B` priv, eliminating `102.50 MB` private traffic per `M=8` DFlash2 injection; `0` clean bit-identical rollback) |
| `INK_SLM_GU_1BAR=1` | `1` | Mega-Win #56 (`Win #56B`, `src/xmx_slm_gu_1bar.hpp`) 1-barrier dual-branch SLM `XSmall3SlmGu1BarK` for `scnt <= 4` inside the same `4,608 B` SLM (`−405,504` WG barriers/step on `1×B70`; `0` clean bit-identical rollback) |
| `INK_MIX_NOPRIV=1` | `1` | Mega-Win #56 (`Win #56C`, `src/mix_live_nopriv.hpp`) zero-C-array `MixLiveNoPrivK` (`7,680 B → 0 B` priv across all 16 kernels, `−4.43 MB/step`, `mix_out −35.6%`, `mix_norm −16.9%`; `0` clean bit-identical rollback) |
| `INK_TP_DOWN_COMBINE=1` | `1` (TP) | Mega-Win #55 (`Win #55B`) fused `M=1` `moe_down + tp2_combine` (`src/tp_down_combine.hpp`) eliminating all 48 separate `tp2_combine` launches + 100% of `yk[8][E]` DRAM traffic at `M=1` across 44 NVFP4 + 3 Q5_0 + 1 IQ4_NL apps (`0` clean bit-identical rollback) |
| `INK_TP_NFF_SPLIT=1` | `1` (TP) | Mega-Win #54 `n_ff`-split row/col-parallel MoE TP (`576+576` TP=2 / `320+320+256+256` TP=4, `align=64`, eliminates Binomial expert-routing skew via NVSP `ns=4` tail packing & `TP2RouteFilterK` bypass; Mega-Win #55D fast strided `pread` + double-buffered async H2D cold load; `0` clean bit-identical expert-split fallback) |
| `INK_XDENSE_PIPE=1` | `1` | Mega-Win #53 (`Win #53D`) `XDensePipe` (`WO_G1_COAL_TAIL` `M=1..8` & `XInPipeM1` `M=1` `w:attn_in_xe` `IN_G3_BALANCED`/`IN_G1_PIPE`, `0 B` spill; `ink_run`, strict `0/1`) |
| `INK_TP_SHARED_SUM=1` | `1` | Mega-Win #53 (`Win #53C`) `TP=4` `M>=2` (`n>=4096`) 4-way partitioned shared decode sum + native Zen-5 `AVX-512F` + lock-free `AsyncErrState` (`ink_run`, strict `0/1`) |
| `INK_PREP_RT_LONG=1` | `1` | Mega-Win #53 (`Win #53B-bonus`) non-wide `M=6..8` long-context (`nch>=5, nkvh>=8`) `ApoRtK<8,false>` (`ink_run`, strict `0/1`) |
| `INK_XSMALL3_SLM=1` | `1` | Win #50A + Win #51A branch-split half-SLM `XSmall3SlmGu` (`4,608 B` / `98.4%` occ) + tile-tightened `!one1` (`64→36` on TP=4) NVFP4 MoE (`ink_run`, strict `0/1`, `GU` `M=2..8` & `DN` `M=6..8` across `1×/2×/4×B70`) |
| `INK_XSMALL_Q_SLM=1` | `1` | Mega-Win #52 (`Win #52B`) `XSmallQSLM` for legacy-quant MoE layers 20–23 (`Q5_K`/`Q4_K`/`Q5_0`/`IQ4_XS`/`IQ4_NL`, `<= 8 KiB` SLM slot, `0 B` priv/spill; `ink_run`, strict `0/1`) |
| `INK_FXLS_SKIP_XMX=1` | `1` | Mega-Win #52 (`Win #52C`) skips `3.54 MB/step` of dead scattered `fxls` stores across all 48 FFN norms on XMX layers at `M=2..8` (`ink_run`, strict `0/1`) |
| `INK_XWO_G2=1` | `1` | Win #50B-v2 `G2` K-group folded ESIMD `WO` & `Dense` (`XWoG2M1` up to `526.8 GB/s`, `XWoG2M28` up to `517.3 GB/s`, `XDenseG2M28` `TP=4 M=6..8`; `ink_run`, strict `0/1`) |
| `INK_OUT_Q6=1` | `1` | Win #51B + Win #52A-v2 `OutQ6StreamK<2..7>` (`R=2`, `grf128`, `580→457 GB/s`) & `OutQ6StreamR4K<8>` (`R=4`, `grf256`, `421 GB/s` / `0.908 ms` `1×` & `0.254 ms` `TP=4`) `w:output` (`ink_run`, strict `0/1`) |
| `INK_ROUTER_KS5=1` | `1` | Win #51D `RouterKSplitKernel<2..7>` `Arm::KSPLIT5` single-pass `K_F32H` router (`M=2..7` across `1×/2×/4×B70`, `0 B` priv/spill; `ink_run`, strict `0/1`) |
| `INK_DRAFT=<path>` | unset | Path to lossless drafter GGUF (`dflash2-Inkling-2-Mini-Q8_0.gguf` or `dspark-Inkling-2-Mini-Q8_0.gguf`, auto-detected by `ink_run`) |
| `INK_SPEC=7` | `0` | Max speculative draft tokens per round (bit-exact lossless verification) |
| `INK_SPEC_DF2_CAL=1` | `1` | Win #44/#47 calibrated DFlash2 adaptive speculation (`kvx=3.85e-6`, `0` clean rollback; strict tuning via `INK_SPEC_QK/COST/QMIN/KV/KVX`) |
| `INK_NVSP=1` | `1` | NVFP4 residual scale packing + load-time `RAW8` prompt sidecar (`ink_run`; auto-skips if free VRAM `< 2.5 GiB`) |
| `INK_Q6C=1` | `1` | Compact Q6_K attention layout (`-33.33 MB` VRAM, `ink_run`) |
| `INK_RING9=1` | `0` | Compact 9-tile SWA KV ring (`ink_run_multi`; unlocks `c=32 @ 8K` on 1×B70 & `c=32 @ 32K` on 2×B70) |
| `INK_WIDE_ATTN_WIN=1` / `INK_WIDE_ATTN_PREP=1` | `1` | Win #43 wide `WideAttnWinNormK` & zero-SLM `WidePrepDirectK<16>` (`TR16_S2`) switches (`ink_run_multi`) |
| `INK_SPLIT=24` | unset | Pipeline cut layer (`24` for 2×B70 Split+Wide; `25` for 2×B70 single-seq; `7,15,23,30,37` for 6×B70) |
| `INK_SPLIT_PIPE=1` | `0` | Continuous 2-microbatch overlapped pipeline for 2×B70 Split+Wide (`100%` H/T overlap) |
| `INK_SERVE_SNAP=0` | `1` | Disable automatic prefix-cache snapshots (use `0` for cold-prefill benchmarking) |

---

## 8. Further Reading

- Full chronological optimization scoreboard: [`SCOREBOARD.md`](SCOREBOARD.md)
- Reproducible lab recipe & `neural.download` package: [`repro/inkling-2-mini-iq4xs-ownrt-b70/README.md`](../../../repro/inkling-2-mini-iq4xs-ownrt-b70/README.md)
- Cold 12-prompt OpenAI server measurements: [`results/inkling-2-mini-iq4xs-ownrt-b70/README.md`](../../../results/inkling-2-mini-iq4xs-ownrt-b70/README.md)
- Closed experiments (do not repeat): [`DO-NOT-REPEAT.md`](DO-NOT-REPEAT.md)
