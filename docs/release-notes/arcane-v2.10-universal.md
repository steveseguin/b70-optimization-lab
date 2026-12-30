# Arcane v2.10-universal — release notes

`models: opus=W75M4R kimi=W75M4R astra=W75M4R carbon=W75M4R`
`playbook: no-change(release packaging, CLI catalog, and docs refresh)`

Arcane is the lab's inference engine for Intel Xe2 (Arc Pro B70). It needs the Intel GPU driver but no oneAPI install. **`v2.10-universal`** adds the full MiniCPM-o 5.5 model: text, pictures, audio in, speech out and interruption, all on one 32 GiB card. The bundle comes from annotated tag **`arcane-v2.10-universal`** (`31d3740fddb94b91952d2dfc42044cdec0ec36fc`).

## Highlights

### 1. MiniCPM-o 5.5 on one Arc Pro B70

[Overview, charts and commands](https://neural.download/minicpm-o.html) · Weights: [`openbmb/MiniCPM-o-5_5-gguf`](https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf) (Apache-2.0)

The download is 10 GGUF files, `22.97 GiB` in total ([Stage 1](../../results/minicpmo55-stage1-census-oracle.md)):

| Part | Files | Size |
| --- | --- | ---: |
| Thinker (text, `qwen35moe`) | `MiniCPM-o-5_5-Q4_K_M.gguf` | `19.71 GiB` |
| Vision (`minicpmo5`) | 1 F16 GGUF | `1.03 GiB` |
| Audio in (Whisper) | 1 F16 GGUF | `0.59 GiB` |
| TTS talker and projector | 2 F16 GGUFs | `0.78 GiB` |
| `token2wav` vocoder | 5 F32 GGUFs | `0.85 GiB` |

```bash
b70 pull minicpm-o-5.5 --omni
b70 run minicpm-o-5.5
b70 serve minicpm-o-5.5 --gpus 1
```

- **What works where:** `b70 run` and `b70 serve` cover chat. Audio input, speech output and `SNAP`/`REWIND` run through `bin/arcane --serve`, a line protocol. The bundled HTTP server does not offer MiniCPM-o's own audio, speech or interruption yet. We tested pictures through the engine, not through the HTTP server.
- **Card memory with everything loaded** (Lossless, 16-bit KV): `23.86 GiB` at 8K context and `26.20 GiB` at 131K ([Stage 4B](../../results/minicpmo55-stage4b-full-omni-parity.md)).
- **Interruption:** `SNAP` keeps the 30-layer GDN state (`65,863,680` bytes, `62.8125 MiB`) in system RAM. After a barge-in and `REWIND`, all `32/32` tokens, the logits and the hidden states matched bit for bit.
- **Picture positions:** `CANVAS 1` turns on 2D M-RoPE positions. It is off by default, and `CANVAS 0` keeps the `224/224` result below.

**Thinker speed** ([Stage 3C](../../results/minicpmo55-stage3c-abba.md), text only, no draft, 16-bit KV, two fresh processes per setting):

| Mode | 512 prefill | 2K prefill | 8K prefill | Decode, code / math / prose | Decode mean |
| --- | ---: | ---: | ---: | --- | ---: |
| Lossless | `2,053.2` | `2,788.2` | **`2,893.7`** | `141.2` / `129.3` / `135.2` | **`135.2`** |
| Balanced | `2,443.9` | `3,636.8` | **`3,815.9`** | `141.4` / `135.7` / `135.8` | **`137.6`** |

All values are tokens per second. Since [Stage 2](../../results/minicpmo55-stage2-thinker-baseline.md), 8K prefill rose `54.6%` in Lossless (from `1,871.9`) and `51.7%` in Balanced (from `2,515.9`).

**Checked against `OpenBMB/llama.cpp-omni` (`0f7114f0`):**

| Part | Result |
| --- | --- |
| Thinker | `14/14` comparison cases pass (7 Lossless, 7 Balanced) |
| Vision, Lossless | `cos >= 0.9999926`. `23.60 ms` for one 448 px picture |
| Vision, Balanced | `19.87 ms` for one 448 px picture, `113.11 ms` for an 896 px picture in five chunks |
| Audio, Lossless | `cos 0.99999997`. `15.55 ms` `encode_mel` (full WAV `15.59 ms`) for a 4-second clip |
| Audio, Balanced | `cos 0.99999994`. `7.98 ms` `encode_mel` (full WAV `12.69 ms`) for a 4-second clip |
| Picture and audio to text | Lossless `224/224` tokens identical over four cases. Balanced `202/224` |
| TTS talker | First unit `25/25` codes with the reference inputs, `24/25` live from our own Thinker. `675.8 ms` per 25-code unit (`27.03 ms/code`) |
| Token2Mel | `cos 1.00000000`, `rmse <= 1.18e-6`, `101.5 ms` for 3.16 s of speech |
| Vocoder | `cos 1.00000000`, `rmse <= 3.33e-6`, `129.8 ms` for 3.16 s of speech |
| Speech file, from reference codes | `cos 0.99999990` against the reference 24 kHz WAV (live E2E produced 24,000 finite non-silent samples; waveform cosine not separately measured) |

The talker is the slowest step and the next one to be tuned. The Stage 5 target is about `1.1–2.0 ms/code`. That is a goal, not a measurement.

Receipts: [Stage 1](../../results/minicpmo55-stage1-census-oracle.md) · [2](../../results/minicpmo55-stage2-thinker-baseline.md) · [3A](../../results/minicpmo55-stage3a-abba.md) · [3B](../../results/minicpmo55-stage3b-abba.md) · [3C](../../results/minicpmo55-stage3c-abba.md) · [4A](../../results/minicpmo55-stage4a-omni-parity.md) · [4B](../../results/minicpmo55-stage4b-full-omni-parity.md)

### 2. NemoChonk 95B-A7B

- **`Wave-NC10`:** a new attention kernel is on by default and gives the same tokens. On a long prompt decode went from `48.42` to `55.24 tok/s` (`+14.09%`). Dropping low-confidence drafts reaches `63.97 tok/s` (`+32.11%`), but it is opt-in until more prompts are tested. [Results](../../results/nemochonk-1x-wave10.md)
- **`Wave-NC9`:** lookahead is off by default, with `K=1` as an option, and there is a new margin check for drafts. [Results](../../results/nemochonk-1x-wave9.md)
- **`#723`:** an external drafter passed the memory and cost check (Gate 1). It still needs the readout check (Gate 2). [Results](../../results/nemochonk-723-gate1-steve-b70s.md)

### 3. Muse Glimmer 1.5

- **Wave O (`#704`, `#706`, `#711`):** `B70_MUSE_XMX` now also controls the IQ, K23 and raw Q4_K kernels, two benchmark labels are corrected, and the multi-chat benchmark is stricter.
- **Wave X and Wave AA (`#656`, `#657`, `#676`, `#685`):** more tests for hash parity, refused allocations, signed zeros and rollback.
- **`#695`:** the draft bypass now respects its limit, checked live in [`20/20` cells](../../results/muse-695-bypass-live-steve-b70s.md). **`#733`:** the narrow Q8_0_P setting applies only on one card.

### 4. API server

- **Stopping replies:** cancelling a chat no longer affects a reused slot (`#677`). Stop now works for single-slot HTTP requests (`#743`) and just after a model loads (`#748`).
- **Tool tags:** DeepSeek DSML tags inside normal text are kept as written (`#679`). `b70` has new options for the Muse and DeepSeek tool formats (`#684`).
- **DeepSeek:** `b70` checks what the engine supports before it starts several slots (`#672`).
- **Smaller prefill steps (`#742`):** `B70_PREFILL_CHUNK` lets a reply stop sooner in Lossless mode. All [`12/12` settings](../../results/wave-742-prefill-chunk-steve-b70s.md) gave the same tokens.
- **Several models on one card:** three GPU models and a CPU voice server passed [`16/16` checks](../../results/studio-coresident-v29-steve-b70s.md) together on one B70. Idle models now give back leftover card memory when another model needs it ([`#770`](../../results/host-ram-voice-triage-wave-b1.md)).
- **Realtime bridge:** it passes the spoken language through and handles an explicit audio clear.
- **Windows (`Wave AB`, `#571`):** a stalled worker pipe is handled safely, with new tests for stalls and slow writes.
- **Repository only (`#699`):** a six-card DeepSeek planning calculator and a fix for a realtime test that could hang. Neither is in the tarball.

`b70` command changes arrive when you rerun the install command. They are not inside this tarball, which is for Linux x86_64 and Arc Pro B70 (BMG-G31).

## Download

| | |
| --- | --- |
| Tag | `arcane-v2.10-universal` (annotated tag -> exact commit `31d3740fddb94b91952d2dfc42044cdec0ec36fc`) |
| Asset | [`arcane-v2.10-universal-bmg_g31-ubuntu2404-x86_64.tar.gz`](https://github.com/steveseguin/b70-optimization-lab/releases/download/arcane-v2.10-universal/arcane-v2.10-universal-bmg_g31-ubuntu2404-x86_64.tar.gz) |
| Size | `96,690,255` bytes (`92.2 MiB`) |
| SHA-256 | `d1c71ad0a0db77ddd4aa9979aa44559125b522e95beafb6ef2eeef2ba42e87c8` |
| `manifest.json` SHA-256 | `342545a155a96f134979734bec44d799d1f2eafb9243458df7cd8a24b8fab6b7` (`5,441` bytes) |
| `SHA256SUMS.txt` SHA-256 | `fc00d862bce4d622839d97571c8846a95ae81af1fcadb60041a638cf41c62784` (`202` bytes) |
| `bin/arcane` SHA-256 | `d73b71dcce9e7def30531cb0d2a6556a92f4f1cf31f915826d0082772f445145` (`296,509,400` bytes, `73` images, `6,524` kernels, `6/19/31`) |
| `bin/arcane_ltx25` SHA-256 | `377732db751e1ea1c8bbb8e7ea9972d7cc81c30cbb1949d7bf45ff40b6a917b5` (`2,841,704` bytes, `59/59` `0/0/0`, same file as v2.9) |
| `bin/arcane_minimax_h3` SHA-256 | `1e47deed8fed39b8e6605c68122f5b9dbadd2d00d6943a6de6b7652e1a8fb9a7` (`2,961,928` bytes, `56/56` `0/0/0`, same file as v2.9) |
| `bin/arcane_tokenizer` SHA-256 | `bdd9653a6221ed9c8cf0d416dd0ac2935394241c0656a39e79b0056f480bed79` (`375,440` bytes) |
| `serve/universal_server.py` SHA-256 | `0ce98c34f94b6be7d59d17484bc8c0f51a4224aecbdea579f1c2fea97750c1f3` (`759,193` bytes) |
| `serve/audio_helper_server.py` SHA-256 | `ba9ef038d0273c1a07f44c9e8c7d5cb704d19197c527831b47a0badfcb54f0cb` (`38,569` bytes) |
| `serve/tts_helper_server.py` SHA-256 | `883cf12d02538a8355fe37cfb1cdb096458368324f8bb879aaf9c2b9ac34536e` (`95,558` bytes) |
| `serve/host_ram.py` SHA-256 | `c5fa58388a6c83168d28cb5abda81ea9ce7e438d7b33a3a19c8fd47bbbefc6ab` (`13,228` bytes) |
| `serve/residency.py` SHA-256 | `5dcfee4fa30dc85fc7ba541662a7cb56ce3bce4e5a2f810d75fbed620a746aaf` (`71,938` bytes) |
| `serve/ws_stdlib.py` SHA-256 | `816b533305becd64bdcbffaee0c0a6a026aba43d2c77dfe266f1331dda30e598` (`32,051` bytes) |
| `serve/realtime_bridge.py` SHA-256 | `35caf22a5b3236c400b2d570bf48bc3ba2ee810ab8d0668ec9aad7253de0580c` (`103,936` bytes) |
| Release page / checksums / manifest | [Tag page](https://github.com/steveseguin/b70-optimization-lab/releases/tag/arcane-v2.10-universal) · [SHA256SUMS.txt](https://github.com/steveseguin/b70-optimization-lab/releases/download/arcane-v2.10-universal/SHA256SUMS.txt) · [manifest.json](https://github.com/steveseguin/b70-optimization-lab/releases/download/arcane-v2.10-universal/manifest.json) |
| Machine-readable receipts | [`arcane-v2.10-universal-release-receipts.json`](arcane-v2.10-universal-release-receipts.json) |

## Verification

- **Tag (`#731`):** `arcane-v2.10-universal^{commit}` is `31d3740fddb94b91952d2dfc42044cdec0ec36fc`, checked locally and through the GitHub API.
- **Checksums:** `sha256sum -c SHA256SUMS.txt` is OK.
- **Without oneAPI, offline:** `env -i PATH=/usr/bin:/bin bash scripts/smoke-test.sh` passed, and the `serve/` modules import cleanly (`SERVE_IMPORTS_OK`).
- **Without oneAPI, live on Card 4 (`0000:a3:00.0`, `env -i`):**
  - `MiniCPM-o 5.5` full 4-tower omni (`--vision --audio --tts --token2wav --ctx 8192 --kv f16 --mode lossless --serve`): `RC=0`, `@@CAP vision=1 audio=1 tts=1 token2wav=1 duplex=1 cancel=1 json_schema=1 sampling=1`, `VRAM=23.86 GiB`, cold load `11.15 s`, `G 16` -> `@@DONE 16 98.27` (`152.63 tok/s`), clean `@@BYE`.
  - `LFM2.5-24B-A2B-Q8_0.gguf` (`--ctx 4096 --gen 16 --kv f16 --mode lossless --temp 0 --prompt "Hello"`): `RC=0`, `VRAM=23.80 GiB`, cold load `10.96 s`, **`157.51 tok/s`** (`16 tok in 95.23 ms`) *(license: `lfm1.0`, personal research/eval only)*.
  - `PRE_FAULTS=1 POST_FAULTS=1 DIFF=0` (`TOTAL_NEW_GPU_FAULTS=0`).
- **MiniCPM-o 5.5, live on Card 4:** this exact `bin/arcane` file (`d73b71dcce9e...`) passed all `5/5` checks of the [Stage 4B gate](../../results/minicpmo55-stage4b-full-omni-parity.md) with `TOTAL_NEW_GPU_FAULTS=0`. No engine source changed between the Stage 4B commit (`35e405b128`) and the tag.
- **`.ze_info` for `bin/arcane`:** `images=73, kernels=6524, spills=6, priv=19, tb=31`. Compared with v2.9 that is `+2` images and `+101` kernels, with no new spills, private memory or thread buffers.
- **`.ze_info` for the video programs:** `bin/arcane_ltx25` is `59/59 0/0/0` and `bin/arcane_minimax_h3` is `56/56 0/0/0`.
