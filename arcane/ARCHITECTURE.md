# Arcane engine architecture

One `b70_engine` process owns one model graph. It runs a single request, a benchmark
or the [`--serve` pipe](#worker-pipe-protocol). The Python server owns HTTP, request
scheduling and worker lifetimes. See the [README](README.md) for launch commands,
[model limits](README.md#supported-models) and [HTTP inputs](README.md#http-and-multimodal-inputs).

## Dispatch and translation units

The [AOT build](scripts/build.sh) and [development build](scripts/build_dev.sh) link
**eight translation units (TUs)** into `b70_engine`. Seven compile model code. The eighth
owns the host CLI. The CPU tokenizer builds separately.

| Translation unit | Responsibility |
| --- | --- |
| [`tools/b70_engine.cpp`](tools/b70_engine.cpp) | Host entry point, [argument validation](tools/b70_cli_args.hpp), dispatch, tokenization, `--wide-bench` and `run_serve_loop`. |
| [`src/models/qwen4_tu.cpp`](src/models/qwen4_tu.cpp) | Builds `Qwen4Graph` from GGUF or safetensors, validates block 40 weights and configures Qwen4's XeBit4 switches. |
| [`src/models/inkling2_tu.cpp`](src/models/inkling2_tu.cpp) | Implements `NativeInklingEngine`, selects the single or wide graph, manages prefix state and validates wide slot reuse. |
| [`src/models/qwen35_tu.cpp`](src/models/qwen35_tu.cpp) | Builds `Qwen35Graph` for Qwen3.5/3.6/3.8, Ornith-1.5 and Ternary-Bonsai-2.5. |
| [`src/models/muse_tu.cpp`](src/models/muse_tu.cpp) | Builds [`MuseGlimmerGraph`](src/models/muse_glimmer_graph.hpp) for Muse Glimmer 1.5 with local and global attention, FP16 KV, tensor parallelism, prompt lookup and optional DFlash-2. |
| [`src/models/lfm3_tu.cpp`](src/models/lfm3_tu.cpp) | Builds `Lfm3Graph` for LFM3 and LFM2/LFM2-VL hybrid short-conv + attention models. |
| [`src/models/mla_moe_tu.cpp`](src/models/mla_moe_tu.cpp) | Implements `make_mla_moe_graph` and `make_deepseek41_graph` for absorbed-latent MLA, sparse MoE and DeepSeek-V4.1-Flash (one to eight cards with optional expert offload). |
| [`src/models/other_models_tu.cpp`](src/models/other_models_tu.cpp) | Builds `Gemma4Graph` and `DenseGraph` (routing LFM architectures to `make_lfm3_graph`). Owns the shared XeBit4 multi-GPU and INT8 prefill switches. |

The CLI routes `inkling2` and `inkling2_loop` to `NativeInklingEngine`. For other
models [`UniversalEngine`](src/engine.hpp) reads checkpoint metadata and calls a
[factory](src/models/model_factories.hpp). Its safetensors target loader currently
accepts `qwen4exp`. Both engine interfaces expose the same [`ModelGraph`](src/models/model_graph.hpp)
operations to the worker. The graph advertises which optional operations it implements.

### Graphs and state

- [**Qwen4Graph**](src/models/qwen4_graph.hpp) (`qwen4exp`) runs Qwen4-35B-A3B with
  hyper-connections, an n-gram embedding table, Gated DeltaNet (GDN), indexed sparse
  attention (QSA) and MoE layers. It can read the table from a separate `--ple` shard
  or keep heads in VRAM with `--ple-vram`. Block 40 multi-token prediction (MTP) and
  the [DFlash-2 drafter](src/models/qwen4_dflash2.hpp) are alternative paths.
  Plain wide execution allows 64 slots. Wide speculation allows up to 8.
- [**Inkling2Graph**](src/models/inkling2_graph.hpp) runs one Inkling-2-Mini sequence
  on 1, 2 or 4 cards with optional [DFlash-2](src/models/inkling2_dflash2.hpp),
  [vision](src/models/inkling2_vision.hpp) and [prefix state](src/models/inkling2_cache.hpp).
  [**Inkling2WideGraph**](src/models/inkling2_wide.hpp) runs `B <= 32` on one card.
  `--wide`, `--wide-bench` or multiple slots select this text-only graph. It has
  independent slot positions, FP16 KV and no drafter or prefix files. The retired
  `ink_run`, `ink_run_multi` and `INK_SPLIT_PIPE` entry points exit with code 2.
- [**Qwen35Graph**](src/models/qwen35_graph.hpp) alternates recurrent GDN and full
  attention. `qwen35` and `qwen35moe` cover Qwen3.5, Qwen3.6, Qwen3.8 and Ornith-1.5
  (9B dense and 35B-A3B MoE). The [MTP implementation](src/models/qwen35_mtp.hpp)
  accepts a compatible `nextn` block in the target or an external drafter. The dense
  Ternary-Bonsai-2.5-27B `PTQ1_0` path uses [Prism rotations](src/models/ptq10_ops.hpp)
  on one card. [Ternary kernels](src/models/xe2_ptq1.hpp) keep lossless
  and verification work off the optional reduced-precision XMX prefill path.
- [**Gemma4Graph**](src/models/gemma4_graph.hpp) (`gemma4`) handles 26B-A4B MoE,
  12B dense and E4B with per-layer embeddings (PLE). It tracks local and global
  attention and shared KV layers. PLE requires one card. Compatible non-PLE shapes
  can use TP 2/4 with one slot. The [assistant MTP head](src/models/gemma4_mtp.hpp)
  reads target KV. The [12B image encoder](src/models/gemma4_vision.hpp) expects `gemma4uv`.
- [**MlaMoeGraph**](src/models/mla_moe_graph.hpp) runs GLM-4.7-Flash (`glm4moelite`)
  and DeepSeek-Coder-V2-Lite (`deepseek2`) on 1, 2 or 4 cards with one slot.
  [Multi-head latent attention](src/models/xe2_mla_attn.hpp) caches a
  512-element latent vector and 64 rotary features per position and layer.
- [**MuseGlimmerGraph**](src/models/muse_glimmer_graph.hpp) (`muse-glimmer`) serves
  one text sequence on one, two or four cards. It partitions output channels
  and [gathers FP32 columns](include/runtime/tp_row_gather.hpp) in their original
  order so each dot product stays on one device. On greedy TP 2/4 runs it also
  shards the 202,048-row output head and the optional [DFlash-2 draft](src/models/muse_glimmer_dflash.hpp)
  across cards (merging per-card top-k candidates with exact global tie-breaking);
  non-greedy sampling and `B70_MUSE_HEAD_SPLIT=0` / `B70_MUSE_DRAFT_SPLIT=0`
  keep the head or drafter on card 0.
  The target checks every proposal. The graph verifies the Q4_K weight layout
  before using the [specialized kernels](include/kernels/dpas/xe2_q4k_uniform.hpp).
- [**DeepSeek41Graph**](src/models/deepseek41_graph.hpp) (`deepseek41`) supports
  one to eight cards. Six B70s can keep the 1214 IQ2 backbone resident. With
  [expert offload](include/runtime/dsv41_expert_tier.hpp), routed weights can
  occupy GPU memory, host RAM and NVMe. Multiple cards exchange expert work
  via [Level Zero IPC](include/runtime/dsv41_ep.hpp). The graph combines
  CSA/HCA/SWA/Lightning attention and F=4 HyperConnections with
  [Engram](src/models/deepseek41_engram.hpp) tables, including Q5_K and MXFP8.
  The [DSpark assistant](src/models/deepseek41_dspark.hpp) is optional. See
  the [tested 1214 layouts](../results/2026-12-19-glimmer-deepseek.md).
- **`make_dense_graph` has two routes.** [`Lfm3Graph`](src/models/lfm3_graph.hpp)
  handles `lfm3`, `lfm2` and `lfm2moe` on one card and one slot. LFM3 and LFM2.5
  combine attention with short convolutions. [LFM2-VL](src/models/lfm3_vision.hpp)
  adds a SigLIP2 image encoder. [`DenseGraph`](src/models/dense_graph.hpp) handles
  Llama, Qwen2, Qwen3, Qwen3 MoE, Phi3 and MiniCPM5-2B (`llama`, `qwen2`, `qwen3`,
  `qwen3moe`, `phi3`, `minicpm5`). These two graphs and `MlaMoeGraph` implement
  [prompt lookup](include/runtime/prompt_lookup.hpp) for single-slot, target-verified
  n-gram drafting.

### Device identity

`--card` and `--cards` use logical device indices. Level Zero enumeration and affinity
masks can change which physical GPU an index selects. Both engines log the mapping
in the **stderr** load banner when [`zeDevicePciGetPropertiesExt`](include/runtime/device.hpp)
is available. For example, `on card(s) 0 [0000:03:00.0],1 [0000:23:00.0] (TP=2)`
lists the physical PCI domain, bus, device and function (BDF) beside each logical
index. A card with an unknown address shows just its index. The pipe includes
`pci_bdfs=0000:03:00.0,0000:23:00.0` in `@@CAP` in rank order, with `?` for
unknown addresses. The field is omitted if none resolve.

## Worker pipe protocol

Start `arcane/build/arcane --model "$MODEL" --serve` from the repository root.
Send one whitespace-delimited line per command on stdin. Read replies on stdout
and drain stderr separately. Replies carry no request ID. Serialize each transaction
through its final reply, including tokenizer commands that share the pipe.

1. `@@CAP` advertises `g2`, `sampling`, `host_cache`, `vision`, `wide_mask`,
   `slot_chunk`, `lookup`, `video` and `json_schema` as `key=0` or `key=1`. The optional
   `pci_bdfs` field contains the [device addresses](#device-identity).
2. `@@READY` reports `arch`, `ctx`, `kv`, `vocab`, `eos`, `tp`, `slots`, `mtp`,
   `mtp_adaptive`, `tok`, `spec`, `wide_mtp` and `mode`. Read `spec` for the drafting
   method and `mtp` for the active depth. Optional fields include `native_text_chat`,
   `wide_df2_prefill_window`, `wire` and speed settings. Parse by key, tolerate
   additional fields and wait for `@@READY` before sending work.

### Single sequence and prefix replay

| Command | Reply and effect |
| --- | --- |
| `R` | `@@OK` after clearing sequence position, pending prediction and sampling history. Retained snapshots and the sampler configuration survive. |
| `F <id> ...` | `@@FED <count> <next> <ms> restored=N eval=M restore_ms=T`. Feed space-separated decimal IDs and replace the pending prediction. Total feed time includes restoration. |
| `G <limit> [stop IDs...]` | Consume the pending prediction, stream `@@TOK <id>` lines, optionally `@@EOS <id>`, then `@@DONE <count> <ms>`. The count excludes the stop token. |
| `G2 <limit> [stop IDs...]` | With `g2=1`, the same stream may end in `@@DONE <count> <ms> reason=context` when context runs out before the requested limit. |
| `Q` | `@@BYE` and exit. |

**For full prompt replay, send `R` and `F` on separate lines.** The shorthand
`R+F` comes from
[Issue #272](https://github.com/steveseguin/b70-optimization-lab/issues/272) and
[PR #274](https://github.com/steveseguin/b70-optimization-lab/pull/274). Wait for
`@@OK` after `R` and send the **entire** prompt to `F`, including any shared history.
At position zero, [Qwen4](src/models/qwen4_graph.hpp) and the
[shared prefill code](include/runtime/hc_glue.hpp) can restore the longest eligible
`HostPrefixCache` entry with matching tokens and runtime settings. The worker evaluates
the remaining suffix. A miss gives `restored=0`. Validate `N + M = count` before
reporting reuse. The [HTTP cache check](README.md#qwen4-prefix-reuse-over-http)
shows how to observe the same split through usage metadata. Use text-only prompts
for this check. Qwen4 skips prefix lookup when the prompt contains picture rows.

**Bare `F` at a nonzero position appends.** For example, `F 10 20` followed by
`F 30` feeds three IDs. Replacing the second line with `F 10 20 30` feeds five IDs.
`@@FED` confirms acceptance only. `G` consumes the pending prediction from `F` and
can emit it as the first `@@TOK`. Avoid counting it twice. After generation, the last
prediction may still need to be fed back. Use `R+F` with the complete transcript
if the client does not track exactly which positions have been consumed.

[`HostPrefixCache`](include/runtime/xe2_host_cache.hpp) stores bounded, worker-local
snapshots in pageable host memory. It defaults to `auto` on single-slot serving.
`B70_HOST_CACHE=0` disables it. `B70_HOST_CACHE_MB` and `B70_HOST_CACHE_MIN` control
budget and minimum prefix length. Under sampling, a matching prefix restores at most
`count - 1` tokens so the first generated token is sampled anew. Inkling manages its
own `INK_SNAP` snapshots and `INKN0002` cache files and bypasses both for sampled prompts.

### Sampling and live options

Send controls after `R` and before `F`. Wait for `@@OK` on each line.

- **`S`** replaces the sampling parameters using defaults for omitted fields. With
  `sampling=1`, try `S temp=0.7 top_p=0.9 top_k=40 min_p=0.05 rep=1.05 rep_n=64 seed=42`.
  Positive temperature uses [Gumbel-max sampling](include/kernels/sampling/xe2_sampler.hpp).
  Philox draws depend on the unsigned 64-bit seed, absolute position and vocabulary ID.
  Pass `seed` explicitly to repeat a sample with the same logits. The pipe defaults
  to seed zero. The HTTP server chooses a fresh seed for unseeded positive temperature.
  `S reset` restores greedy defaults. A live sequence, pending prediction or invalid
  setting yields `@@ERR bad_sampling ...` and leaves the prior settings in effect.
- **`O <key> <integer>`** adjusts a supported runtime option. `O mode 0` selects
  lossless, `O mode 1` balanced and `O mode 2` speed. The allocated KV format stays
  fixed. Q8_0 KV or a forced BF16 decode wire precludes switching back to lossless.
  Inkling accepts only its current mode on an empty sequence. Unsupported options
  or incompatible changes return `@@ERR bad_option`.
- Other graph-dependent controls include `O decode_wire 0` (FP32), `1` (BF16) or
  `2` (auto), `O speed_topk <n>` and `O speed_delta_milli <n>`. With `lookup=1`,
  `O lookup <0..7>` and `O prompt_lookup <0..7>` set the draft depth. Zero disables it.

### Image and video registration

With `--slots 1 --vision <mmproj.gguf>`, use the advertised capabilities. Assign a
nonnegative integer key to each distinct input. Stage a regular file with a
whitespace-free path accessible to the worker. Keep it until the reply. The pipe
takes packed, top-to-bottom RGB8 bytes.

| Command | Required capability | File contents |
| --- | --- | --- |
| `I <key> <width> <height> <rgb_path>` | `vision=1` | One frame of exactly `width × height × 3` bytes. |
| `V <key> <n_frames> <width> <height> <rgb_path>` | `video=1` | 1–128 equal-sized frames concatenated in temporal order. Bare `V` requests the vocabulary. |

Both return `@@IMG <key> <rows> <first_id> <seconds> [cached]`. Registration leaves
the sequence position unchanged. Insert **all** IDs from `first_id` through
`first_id + rows - 1` in the next `F` at the media position with the model's delimiters.
Use the returned range even when the key is reused. `cached` describes encoded pixels,
independent of `@@FED restored=`. Reusing a held key for different pixels can cause
an image ID collision. A worker without the encoder returns `@@ERR no_vision`.

[Qwen4](src/models/qwen4_graph.hpp) and [Qwen35](src/models/qwen35_vision.hpp) share
the frame-pair encoder and temporal M-RoPE path. The HTTP server handles resizing,
registration and delimiters in `_register_image`, `_register_video` and `_wrap_vision_ids`.

### Wide batches

Each tick supplies `B` distinct slots in request order, with zero-based positions.
Use vocabulary IDs and stay within `slots` and `ctx`. Each reply ends with elapsed
milliseconds. The [scheduler](serve/universal_server.py) chooses commands from worker
capabilities.

| Command | Result |
| --- | --- |
| `W B slot:pos:tok ...` | `@@WTOK <t0> <t1> ... <ms>` with one space-separated prediction per slot. |
| `WN B slot:pos:tok:need ...` | With `wide_mask=1`, `@@WOK <t0,t1,...> <ms>`. Set `need=0` for non-final prompt rows and `1` where the next token is needed. |
| `WC <slot> <pos0> <need> <tok,tok,...>` | With `slot_chunk=1`, prefill consecutive positions of one slot. `@@WCOK <next> <ms>` returns `-1` when logits are skipped. |
| `WCB <S> <slot>:<pos0>:<need>:<tok,tok,...> ...` | With `wc_batch=1`, the `WC` chunks of `S` distinct slots in one pass, at most 256 tokens in all. `@@WCBOK <next0>,<next1>,... <ms>` answers in request order, `-1` where logits are skipped. |
| `WM B slot:pos:tok:max_new ...` | With `wide_mtp=1`, `@@WMTOK <csv0> <csv1> ... <ms>` gives one verified continuation per slot, each capped by its positive `max_new`. |

A **zero-demand wide tick** such as `WN 2 0:0:10:0 1:0:20:0` still advances both
slots. By default Qwen4 and Inkling wide skip the vocabulary head when every `need`
is zero and return `@@WOK -1,-1 <ms>`. A mixed tick, a graph that ignores the mask
or `B70_WIDE_SKIP_UNUSED_LM=0` can return real tokens for discarded rows. Ignore those
values. Inkling allows position zero to restart a used slot. Other positions must match
its current sequence position.

Malformed requests return `@@ERR bad_request ...` or `@@ERR bad_wide_args ...`.
A failure during reset, prefill or generation returns `@@ERR failed <command>: ...`,
possibly after streamed tokens. A failed `G` ends there without `@@DONE`. Send `R`
and require `@@OK` before more sequence work if the worker reports `@@ERR needs_reset`.

### Tokenizer and CPU sidecar

The engine (`tok=1`) and [`build/arcane_tokenizer`](tools/arcane_tokenizer.cpp) share
[`tokenizer_pipe.hpp`](include/loaders/tokenizer_pipe.hpp). The sidecar takes a GGUF
path or tokenizer directory and emits `@@READY tokenizer`. It needs no SYCL context
or GPU. The server can send it encoding work while the model worker is busy.

| Command | Reply |
| --- | --- |
| `V` alone | `@@VOCAB <n>` followed by exactly `n` lines of hex-encoded piece bytes. |
| `E <hex>`, `E0 <hex>` | `@@IDS <ids...>`. `E` recognizes special tokens. `E0` encodes literal text. |
| `TC <think> role:hex ...` | With native text chat, `@@CHAT <stop_csv_or_dash> <ids...>`. Use `0` or `1` for thinking. |
| `D <ids...>` | `@@HEX <hex>` with decoded bytes. |
| `Q` | `@@BYE`. |

## HTTP serving

[`universal_server.py`](serve/universal_server.py) starts one `EngineWorker` per replica.
`ReplicaPool` selects the least busy usable replica, breaking ties by request count
and then index. Each worker has its own model state and prefix cache. A lock protects
each single-slot `R`, optional `S`, `F` and `G2` or `G` exchange through completion.
`ContinuousBatchScheduler` advances independent slots on wide workers and drains
peers before a request that requires single-sequence processing.

The [field report from @thebaronofsd](https://github.com/steveseguin/b70-optimization-lab/issues/327)
motivated [host regressions](serve/test_field_report_327.py) for two clients sharing one
MTP worker. Once the worker reports its effective context, a prompt that fills it
returns HTTP 400 with `context_length_exceeded`. The server caps generation at the
remaining positions. At that ceiling OpenAI reports `finish_reason=length`, Ollama
reports `done_reason=length` and Anthropic reports `stop_reason=max_tokens`.
After a failed or interrupted single-slot decode, the server drains the outstanding
replies and requires a successful reset before releasing the pipe to a waiting peer.
If recovery fails, the replica becomes unavailable.

`GET /health` exposes the worker's optional `pci_bdfs` in each replica's capabilities.
`error_counts` tracks HTTP 400, 500 and combined 502/503 responses, context rejections,
successful recovery resets and the last HTTP error summary. Polling health leaves the
counters unchanged. For failures after streaming starts, use the trace ID from
`X-Arcane-Trace-Id` to find the corresponding stderr entry. The HTTP status has
already been sent at that point.

- **Text.** The server adapts OpenAI, Ollama and Anthropic requests, resolves chat
  templates and tool dialects, and streams decoded output. Qwen4 and Qwen3.5-family
  checkpoints without a template get built-in ChatML fallbacks. The optional
  `--native-tokenizer-helper` must match the worker vocabulary.
- **Vision.** The [CLI planner](../cli/b70_cli/planner.py) auto-attaches an on-disk
  `mmproj` on eligible single-slot launches. The server takes an explicit `--vision`
  path. It decodes OpenAI `image_url` and `video_url` parts and Ollama base64 `images`
  before acquiring a replica. Safe SVG rasterization checks self-contained input and
  bounds the FFmpeg/librsvg render. Native `video=1` uses one `V` per clip. Other
  vision paths use labeled stills through `I` or a `--vision-helper`. A per-replica
  image lock keeps registration and prompt consumption together.
- **Audio.** Chat audio, optional `--video-audio` soundtracks and main-port
  `POST /v1/audio/transcriptions` share `AudioHelper`. It normalizes to 16 kHz mono
  PCM16 WAV when needed and caches transcripts by content hash. A positive
  `--audio-helper-idle-ttl` starts managed [ASR](serve/audio_helper_server.py) or
  Whisper children on demand and reaps idle children. Zero keeps them loaded for
  the server lifetime. External transcription URLs and commands manage their own lifetimes.
- **Dashboard.** [`b70d`](../cli/b70_cli/daemon.py) serves the built-in
  [`GET /ui` dashboard](../cli/b70_cli/dashboard.py) and proxies multipart audio to
  the active server. See the [API examples](README.md#http-and-multimodal-inputs)
  for the direct server and CLI distinction.

## Layout and build rules

| Directory | Contents |
| --- | --- |
| [`include/runtime/`](include/runtime/) | Devices, queues, memory, dispatch, adaptive MTP, host snapshots, virtual KV memory and [TP collectives](include/runtime/tp_allreduce.hpp). Direct P2P has a host-staged fallback. `--no-p2p` selects host staging. |
| [`include/loaders/`](include/loaders/) | GGUF and safetensors readers, native tokenizer, Unicode tables and shared tokenizer protocol. |
| [`include/kernels/`](include/kernels/) | `dpas` including vision preprocessing, `moe`, `attention`, `ssm`, `norm_hc`, `quant` and `sampling`. All graphs use this shared library. See the [Intel Xe kernel blueprint](../docs/intel-xe-kernel-blueprint.md) for the graduation gates and cross-engine contract. |
| [`share/`](share/) | `dsp-vocab-freq.txt` for the DFlash-2 draft shortlist. |
| [`tests/`](tests/), [`serve/`](serve/), [`benchmarks/`](benchmarks/) | CPU and GPU tests, HTTP and pipe tests, vision and video benchmarks. |

The source tree moved to `arcane/` in Wave 16A. Compatibility links under
`experiments/own-xpu-runtime/b70-engine` and `experiments/own-xpu-runtime/shared`
keep older paths usable. Earlier runtime implementations live in
[the legacy archive](../archive/own-xpu-runtime-legacy/).

- `scripts/build.sh` defaults to `intel_gpu_bmg_g31` AOT and
  `/tmp/b70-engine-build/b70_engine`. Pass `arcane/build/b70_engine` to place the
  executable and `arcane` alias in this tree. `B70_COMPILE_JOBS` defaults to two
  and can be reduced for available memory. When available, the build uses
  `/mnt/fast-ai/arcane-cache/tmp` for scratch. [`build_dev.sh`](scripts/build_dev.sh)
  uses portable `spir64` JIT for iteration. [`make-release.sh`](scripts/make-release.sh)
  stages the engine, server and redistributable runtime libraries.
- `B70_REUSE_OBJ=1` requires a valid compiler-generated `.d` dependency list, no
  missing or newer inputs, and a matching `.stamp` for flags, paths and toolchain.
  A lock serializes builds sharing an object directory.
- Compile every engine TU with the same flags, including `-fp-model=precise` and
  `-ffp-contract=off`. Both builds link with `-fsycl-device-code-split=per_source`.
  Reserve `B70_SHARED_HOST_ONLY` for host-only programs such as the C++20 tokenizer
  (`CXX_HOST`, default `g++`) and [CPU tests](tests/test_shared_cpu.cpp).
  [`arcane_include.py`](tests/arcane_include.py) supplies the include paths to test harnesses.
- Keep process-wide switches and pools in class members or function-local statics of
  inline functions. A mutable namespace-scope `static` in a shared header would give
  each TU a separate copy. Keep graph implementations and device headers behind
  `model_factories.hpp` so the CLI stays host-only.

### Adding a model family

Implement `ModelGraph` under `src/models/` using the shared loaders and kernels.
Declare a factory, implement it in a model TU and wire dispatch in `UniversalEngine`.
For a new TU update both `TUS` in `build.sh` and `SRCS` in `build_dev.sh`. Check
tokenization, chat framing, topology validation, HTTP routing and advertised capabilities
alongside token parity. Keep inference in the unified executable.

## Evidence by feature

The [tracker](../notes/2026-12-06-master-tracker-and-north-star.md) separates completed
work from proposals. The following receipts record individual tests on their stated
models, topologies and modes.

| Area | Receipts |
| --- | --- |
| Image encoders | [Vision and API smoke tests](../docs/release-notes/arcane-v1.6n-vision-receipts.json), [Qwen4](../docs/release-notes/arcane-v1.6o-vision-receipts.json), [LFM2-VL](../docs/release-notes/arcane-v1.6p-vision-receipts.json) |
| Video and speech | [Native video and still parity](../docs/release-notes/arcane-v1.6q-video-receipts.json), [GPU preprocessing and ASR](../docs/release-notes/arcane-v1.6r-preproc-audio-receipts.json), [vision and GDN](../docs/release-notes/arcane-v1.6s-vit-gdn-receipts.json) |
| Parallel execution | [P2P all-reduce](../docs/release-notes/arcane-v1.6t-p2p-push-receipts.json), [shared experts and vision precision](../docs/release-notes/arcane-v1.6u-shexp-vit-fp16-receipts.json), [XeBit4 and Inkling DPAS](../docs/release-notes/arcane-v1.6v-xebit4-ink-dpas-receipts.json), [Qwen4 and Inkling P2P](../docs/release-notes/arcane-v1.6x-qwen4-ink-p2p-receipts.json) |
| Graphs and worker controls | [MLA and Bonsai](../docs/release-notes/arcane-v1.6w-mla-bonsai-receipts.json), [PTQ1_0 mode switching, PCI BDFs and Inkling masked slot reuse](../docs/release-notes/arcane-v1.6y-ptq1-xmx-serving-receipts.json) |
