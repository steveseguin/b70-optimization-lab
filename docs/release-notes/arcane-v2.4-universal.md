# Arcane v2.4-universal — release notes

Arcane is the lab's single unified inference runtime for Intel Xe2 (Arc Pro B70): one binary (`bin/arcane`) and one shared kernel layer for all supported model families. **`v2.4-universal`** ships full packaged **Muse Glimmer 1.5 30B** support (`1×`/`2×`/`4×` B70, native **`--vision`**, native **`muse_atem`** tool calling, `16`-row DFlash-2/`DDTree`, `HostPrefixCache`, and **Megatron K-sharded `wo`/`down` TP** in Balanced/Speed), DeepSeek-V4.1-Flash-1214 `prob64` / `O_DIRECT` / `joyai-llm` tokenizer / `DDTree` improvements (Waves `23C–23K`), and community fixes `#524`, `#525`, `#526`, `#528`, `#529`, `#530`, `#542`, and `#543` from tagged commit `ad86889396`.

## Download

| | |
| --- | --- |
| Tag | `arcane-v2.4-universal` (commit `ad86889396`) |
| Asset | `arcane-v2.4-universal-bmg_g31-ubuntu2404-x86_64.tar.gz` |
| Size | 72,839,967 bytes (69.5 MiB) |
| SHA-256 | `094e33995b318fa0f93e1020c7d6359d0f937bd92ef55a25c486a174d372d251` |
| `manifest.json` SHA-256 | `68f8434c0348a42ab91531f21ab5a439cc517f93d63c500c1a10d3dd8d5bcb20` |
| `bin/arcane` SHA-256 | `fea98dbf9b9ce0cdfe4ef55cc3eb9e34a73ae6e16fe22473125c363ea0ce8920` (207,827,096 bytes, 198 MiB) |
| `bin/arcane_tokenizer` SHA-256 | `79456a42cb6fc953844e4cf98607c79cd95488ae502216a146ef768d31541e24` (353,376 bytes) |
| `serve/universal_server.py` SHA-256 | `06bfd85cd8c55abb261dbe993812718ed11e90ceaeb0ced33b2d489e38867d0c` (510,686 bytes) |

The bundle carries its own SYCL / Level Zero / UMF runtime so no Intel oneAPI install is required on Ubuntu 24.04 x86-64 hosts, and ships `serve/universal_server.py`, `serve/audio_helper_server.py`, `serve/tts_helper_server.py`, `serve/examples/tts_browser_demo.html`, `bin/arcane_tokenizer`, and `share/dsp-vocab-freq.txt`. `bin/b70_engine`, `bin/ink_run`, `bin/ink_run_multi`, and `bin/inkling2` are compatibility symlinks to `bin/arcane`.

```bash
sha256sum -c SHA256SUMS.txt   # from the release page
tar xzf arcane-v2.4-universal-bmg_g31-ubuntu2404-x86_64.tar.gz
```

Or update an existing CLI installation (`b70 pull --engine-only` installs the release pinned by the running CLI without fetching weights):

```bash
bash scripts/install-b70.sh
b70 pull --engine-only
```

## Muse Glimmer 1.5 (`--vision` & `muse_atem` tool calling)

`arcane-v2.4-universal` adds `"muse-glimmer"` to `manifest.json` (`backends.arcane-universal.architectures`, `vision_architectures`, `tool_dialects: [..., "muse_atem"]`, `dflash_max_depth: 15`) and unlocks `b70 pull` / `b70 serve muse15` in `ARCANE_ARCHIVE_CAPS`.

### Quick start via `b70` CLI

```bash
b70 pull muse15 --vision
b70 serve muse15 --cards 0,1 --ctx 8192 --quality balanced --vision --port 8001
```

### Direct `universal_server.py` flags (`--vision`, `--draft`, `--tool-dialect muse_atem`)

```bash
python3 serve/universal_server.py \
  --engine-bin bin/arcane \
  --model /path/to/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --draft /path/to/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --vision /path/to/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf \
  --tool-dialect muse_atem \
  --cards 0,1,2,3 --ctx 8192 --kv f16 --mode balanced \
  --host 127.0.0.1 --port 8001
```

- **`--vision <mmproj-Muse-Glimmer-1.5-30B-INT4.gguf>`:** Enables the native Xe2 XMX ViT image encoder (`224²` `66 ms` / `448²` `280 ms` / `896²` `880 ms` Balanced). Send OpenAI `image_url` data URLs or URLs on `POST /v1/chat/completions`.
- **`--tool-dialect muse_atem`:** Auto-detected for Muse Glimmer 1.5 when omitted; explicitly selectable via `--tool-dialect muse_atem` for OpenAI `tools` / `tool_choice` and multimodal tool results.
- **Mode-aware DFlash-2 defaults (`--spec` omitted):** `Lossless` = `3` (`0-ULP` bit-exact), `Balanced` = adaptive 2-band `{6, 3, 15}` `DDTree`, `Speed` = `15` (16-row verify with `Dpas*2M` XMX). Override with `--spec 1..15`, `B70_MUSE_TP_MEGATRON=0|1` (default `1`), `B70_MUSE_TP_BF16=0|speed|all` (default `speed`), or `B70_MUSE_TP_UNCAPPED_MAILBOX=0|1` (default `1`).
- **Reasoning effort:** Muse Glimmer defaults to `xhigh`; set `"reasoning_effort": "low"` in the JSON body of `POST /v1/chat/completions` for concise replies. This is a request option, not a server startup flag.

## Muse Glimmer 1.5 benchmarks (`Waves 24P–24R`, `bin/arcane` `fea98dbf9b9c`)

Measured on solo Arc Pro B70s (`ctx=8192`, `kv=f16`, `4`-prompt `code`/`math`/`prose`/`tool` mean, `TOTAL_NEW_GPU_FAULTS=0`; `61` images, `4,738` kernels, `spills=6`, `private=21`, `thread_buffer=33`, `new_or_changed=[]`):

| Topology | Lossless (`k=3`, `0-ULP`) | Balanced (`{6,3,15}` + Megatron FP32) | Speed (`k=15` + Megatron BF16) | `P2048` Prefill (Bal / Speed) |
| --- | ---: | ---: | ---: | ---: |
| `1× B70` (Wave-24P) | **64.01 tok/s** | **96.60 tok/s** | **137.29 tok/s** | `—` / `1,005.8 tok/s` |
| `2× B70` (Wave-24R) | **100.28 tok/s** | **156.43 tok/s** (`+4.1%`, `4/4` sha exact) | **212.49 tok/s** (`+7.7%`, math `288.5`) | **`1,136.2` / `1,482.8 tok/s`** |
| `4× B70` (Wave-24R) | **129.27 tok/s** | **200.03 tok/s** (`4/4` sha exact) | **254.45 tok/s** (math **`351.1`**, short pf **`1,926.8`**) | **`1,113.4` / `1,515.2 tok/s`** (`+28.1%` vs Wave-24P) |

- **`0-ULP` Lossless parity:** `[PARITY_OK]` `1× s0 == 1× df == 2× df == 4× df` exact across `code`/`math`/`prose`/`tool` + `p2048`. `[MODE_SWITCH_OK]` `2×` (`114.06 / 216.13 / 287.14 / 117.85`) and `4×` (`145.34 / 277.47 / 348.57 / 153.95`) exact `R → O mode 0 → 1 → 2 → 0`.
- **Host prefix cache (Wave-24M):** `1× P2048 3,323 → 171.7 ms`, `4× 2,145 → 171.2 ms`, `896²` screenshot multi-turn `3,306 → 23.1 ms` (`143×`).

## Highlights since `arcane-v2.3-universal` (Waves `23C–24R`)

- **Muse Glimmer 1.5 (`Waves 24A–24R`, `#542`, `#543`):** Native `muse-glimmer` target + DFlash-2 graph, XMX ViT `--vision`, `0x41804180u` VNNI unpack + full `36`-matrix DFlash-2 VNNI repack, `16`-row DFlash-2 / `16`-node `DDTree` (`Dpas*2M`), mode-aware defaults (`3` / `{6,3,15}` / `15`), `HostPrefixCache`, native `muse_atem` tool calling, uncapped GPU mailbox + `BF16x8` wire (Wave-24Q), and Megatron row-parallel K-sharded `wo`/`down` + P2P `allreduce_sum` (Wave-24R, `208 → 104` collectives, `2.81×` fewer wire elements/layer).
- **DeepSeek-V4.1-Flash-1214 (`Waves 23C–23K`, `#525`, `#530`):** Sector-framed zero-copy `O_DIRECT` Tier-2 offload with 3-slice parallel reads, inline `MXFP4` DPAS MoE, Balanced-only auto `DDTree`, `joyai-llm` 3-stage pre-tokenizer (fixing 10K split digits), adaptive probation up to 64 slots/block with post-probation Tier-1 host-RAM sizing, and 4-band offload DSpark `p_min` policies.
- **Community & stability fixes:**
  - `#524`: fail-closed `LoopRes` / `Sabi-Noema-1.5` refusal guard (`loopres_guard.hpp`).
  - `#525` & `#530`: exact post-probation Tier-1 host-RAM sizing, demand reserve, and `joyai-llm` pre-tokenizer.
  - `#526`: Gemma 4 KV ring wide-decode guard.
  - `#528`: Qwen4 wide VMM boot preflight (`B70_QWEN4_VMM_PREFLIGHT=1` default).
  - `#529`: Qwen4 wide MTP warning when `--slots > 8`.
  - `#543`: native `16`-row Muse Glimmer 1.5 DFlash-2 & `DDTree`.

## Clean zero-oneAPI packaged smoke receipt

Executed from the unpacked tarball in `env -i` (no Intel oneAPI libraries on `LD_LIBRARY_PATH`), Card `0`, `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` + `--draft` + `--vision` + `--tool-dialect muse_atem` (`--ctx 4096 --kv f16 --mode balanced`):

- `HEALTH_OK ready_s=8.52 dialect=muse_atem vision=mmproj-Muse-Glimmer-1.5-30B-INT4.gguf mode=balanced`
- `TOOL_TEST finish=tool_calls`: `get_weather({"city":"Tokyo","unit":"celsius"})`
- `VISION_TEST finish=stop`: `"Left: red. Right: blue."` (448×448 PNG data URL, `reasoning_effort="low"`)
- Clean `SIGTERM` exit `0`, `TOTAL_NEW_GPU_FAULTS=0`.
