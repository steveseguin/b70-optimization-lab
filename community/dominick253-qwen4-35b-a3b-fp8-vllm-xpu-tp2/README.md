# Qwen4-35B-A3B-FP8 on vLLM XPU, TP2 on 2x Arc Pro B70

> Evidence level `community-reported`: not run in the reference lab. Read [`STATUS.md`](STATUS.md) first.

Contributor: [dominick253](https://github.com/dominick253). This entry has a serving recipe and a vLLM patch set for
[`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) @ `4d35041fcd017a5608bd83bb65388757919d029c`.
It runs as a 262,144-token, multi-sequence, OpenAI-compatible agent server (chat completions + responses API, tool calls, reasoning, image/video input) on two Arc Pro B70 cards.

## What it builds on

- Upstream vLLM PR [#71939](https://github.com/vllm-project/vllm/pull/71939) by Artur Fierka adds Qwen4 (`Qwen4MoeForConditionalGeneration`) on Intel GPUs. Its head `7c8aa4c51` is the base of this work and is **not** part of the contribution.
- The base container is `vllm/vllm-openai-xpu:nightly-9bf3920799299413edbed2e23ad1f216dc5e0e91` (vLLM `0.35.0rc1.dev208+g9bf392079`). The fork's Python sources are overlaid on top of it; the C++/kernel changes between the nightly and `d865a269a` are CUDA-only.

## Contribution

Six commits on [dominick253/vllm `dom/qwen4-xpu-b70-hcfp8`](https://github.com/dominick253/vllm/tree/dom/qwen4-xpu-b70-hcfp8), aggregate diff in
[`reported/patch/`](reported/patch/). Each commit has its RED → GREEN unit-test logs in [`reported/tests/`](reported/tests/).

| Commit | Change | Why on B70 | Tests (red → green) |
| --- | --- | --- | --- |
| `d10fa5656` | `VLLM_XPU_ISOLATE_RANK_DEVICES=1` makes each spawned TP worker see only its own card (`ZE_AFFINITY_MASK`). Engram `disk_offload` ported to XPU (`Qwen4ExpPLEDiskOffloadEmbedding`, host-staged rows). | With both B70s in one Level Zero context, every VRAM allocation was mirrored as host GTT on the other card, and TP2 OOM-killed a 59 GiB host. | isolation: collection error → 5 passed; disk offload: 1 failed → 20 passed |
| `aed3063bd` | `EngramConfig` accepts `disk_offload` on XPU | config gate was CUDA-only | 1 failed → 21 passed |
| `1cdfe5e09` | `--quantization-config` targets can quantize the hyper-connection mixers online (`GatedResidual` gets a quant config; the Triton up+gate path is disabled when `input_mix_weight_up` is quantized; padded down+inject rows get a finite scale) | lets the remaining BF16 dense layers run as FP8 W8A16 | 12 failed → 12 passed; mutation check; 11-file qwen4 CPU regression identical to base |
| `35a1dcefb` | `/v1/responses` ignores foreign reasoning `encrypted_content` instead of returning HTTP 400 | clients that replay history from another backend (Codex) | 2 failed → 56 passed |
| `d02f765ce`, `e4d9901b6` | Remap OpenAI `reasoning_effort` to Qwen4 levels (none→off, minimal→low, medium→high, high→xhigh) | client policy for the contributor's agents; **not a performance change**, drop for a neutral replay | 2 failed → 19 passed; 1 failed → 19 passed |

The recipe delta on top of the patch is MTP 2, the Engram/PLE table in pinned host RAM, and online FP8 W8A16 per-channel for 12 BF16 module patterns (333 layers). It is in [`launch/launch-prod.sh`](launch/launch-prod.sh).

## Build

```bash
# vLLM source with the fork (Apache-2.0)
git clone https://github.com/dominick253/vllm.git src
git -C src checkout 1cdfe5e09a903a1703cc9ee80917a8cbc03514b3
mkdir -p overlay && git -C src archive 1cdfe5e09 vllm | tar -x -C overlay
docker build -f launch/Dockerfile.overlay -t local/vllm-xpu-qwen4:b70-fork-1cdfe5e0 .
```

The contributor's build log is [`reported/patch/build-hcfp8.log`](reported/patch/build-hcfp8.log). The base digest resolved to
`sha256:2388b13639e10c7f0d754f79cebedabd2d9b36a788373fdba761bda0976a3ac3`. The label in `Dockerfile.overlay` is stale (see STATUS Known Issues).

## Run

[`launch/launch.sh`](launch/launch.sh) is the generic launcher and [`launch/launch-prod.sh`](launch/launch-prod.sh) is the measured configuration, both as run. They contain the contributor's
absolute paths (`/home/dom/vllm-qwen4-xpu-20261205`, `/home/dom/models/qwen4-35b-a3b-fp8`), which are provenance, not commands to run as written. Substitute your own
work and model directories, and set `PORT`/`NAME` (the measured arms used port 18001 and name `qwen4-vllm-test`).

Points that matter:

- `ZE_AFFINITY_MASK=0,1` plus `VLLM_XPU_ISOLATE_RANK_DEVICES=1` gives one card per TP worker, which needs `CCL_TOPO_P2P_ACCESS=0`.
- oneCCL over loopback TCP: `CCL_ATL_TRANSPORT=ofi FI_PROVIDER=tcp FI_TCP_IFACE=lo CCL_ZE_IPC_EXCHANGE=pidfd`.
- `ENGRAM='{"disk_offload": false}'` needs about 19 GiB of host RAM across the two ranks. Use `true` on hosts with less RAM (about 2 ms/step slower at c1).
- The first long prefill after each start runs the QSA Triton autotune once.

## Measurements (contributor host, 2026-12-06 UTC, port 18001, production stopped)

Harness: [`reported/scripts/hsweep3.sh`](reported/scripts/hsweep3.sh) + [`reported/scripts/decode_probe.py`](reported/scripts/decode_probe.py). Metric definitions are in STATUS.
All arms use fp8 KV, 5 sequences, max-num-batched-tokens 4096, 262,144 context, the fp8 indexer, the mm caps, and the 16 GiB offload tier. Raw rows are in [`reported/sweep/`](reported/sweep/).

| Arm | Delta from BASE | c1 decode tok/s (3 rounds) | c4 sum of streams (2) | c4 wall output (2) | MTP accept len | KV pool (x @262K) | rnd 1024/256 c1 out tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BASE | previous production: MTP1, Engram on SSD, image `e4d9901b` | 98.9 / 99.6 / 99.3 | 287.2 / 285.7 | 280.7 / 278.9 | 1.70 | 1,188,878 (4.54x) | 82.90 |
| THRESH | + SYCL simple-threshold env | 97.2 / 96.3 / 98.8 | 285.2 / 285.6 | 279.6 / 272.3 | 1.71 | 4.54x | 81.68 |
| MTP2 | MTP 2 | 112.6 / 99.5 / 104.0 | 282.8 / 286.8 | 264.9 / 276.1 | 2.04 | 4.39x | 73.75 |
| MTP3 | MTP 3 | 97.2 / 101.2 / 99.5 | 238.2 / 244.3 | 211.7 / 232.9 | 2.08 | 4.27x | 79.72 |
| RAMPLE2 | MTP2 + Engram in RAM | 120.0 / 106.4 / 106.8 | 282.1 / 288.1 | 253.9 / 276.3 | 2.01 | 4.37x | 89.49 |
| FP8A | RAMPLE2 + online FP8 GDN/attn/indexer/shared expert | 108.6 / 122.7 / 112.5 | 304.3 / 301.7 | 300.1 / 269.8 | 2.03 | 4.82x | 95.03 |
| FP8B | FP8A + `lm_head` | 128.3 / 126.7 / 125.4 | 324.8 / 301.6 | 306.9 / 259.5 | 2.01 | 4.94x | 99.45 |
| FP8B-MTP1 | FP8B with MTP1 | 113.3 / 114.7 / 115.5 | 326.1 / 309.7 | 318.7 / 280.3 | 1.70 | 5.02x | 95.58 |
| FP8B-MTP3 | FP8B with MTP3 | 118.3 / 120.6 / 121.3 | 289.0 / 290.9 | 276.6 / 276.8 | 2.11 | 4.73x | 94.33 |
| **FP8C-HC** | FP8B + hyper-connection mixers (image `1cdfe5e0`) | **120.8 / 128.5 / 125.5** | **327.8 / 326.6** | **314.8 / 310.2** | 2.00 | 1,353,179 (5.16x) | **104.10** |

Arms that failed: `SHM` (`FI_PROVIDER=shm`) failed to start because it needs `CCL_ATL_SHM`. `SYCL` (no loopback pin, SYCL thresholds) timed out at the first collective. An early `MTP3` start also failed; a later MTP3 start succeeded (cause not investigated). All are in `summary.txt`.
The c4 wall column is `agg_out_tps_wall` from each arm's `*.c4.jsonl`. Several arms have a low second round (for example FP8B 306.9 then 259.5), so the sum-of-streams column is the steadier comparison.

### Quality (FP8C-HC, all production flags, port 18001, idle)

[`reported/scripts/qual.py`](reported/scripts/qual.py) → [`reported/quality/QUAL-FP8C-qual.json`](reported/quality/QUAL-FP8C-qual.json), 2026-12-06T04:07Z:

- gsm8k, first 200 test questions, temperature 0, `reasoning_effort=low`: **198/200**, all `stop`.
- needle: 5 passkeys at 5/30/50/70/95% depth in a **171,587-token** prompt: **5/5**, 52.2 s.
- tool call (one weather function): parsed `tool_calls`, valid JSON args.

FP8B quality was 198/200 (199 stop, 1 length), needle 5/5, tool OK. The previous configuration on the same host was 197/200 idle and 194-196/200 under live load (2026-12-05). The gate is narrow; see STATUS Known Issues.

## How this compares

There is no lab record for Qwen4 on vLLM XPU. The lab's Qwen4-35B-A3B rows use the own-runtime engine with `UD-Q4_K_XL`/`XeBit4` weights, FP16 KV, a 4,096-token context, single-stream greedy decoding, and the realistic 12-prompt metric. That differs in engine, quantization class, context, and metric, so these numbers are not comparable to those rows. Running the lab suite against this server is listed as an open question in STATUS.

## Files

- `STATUS.md`: classification, environment, findings, known issues.
- `launch/`: the as-run launchers and the overlay Dockerfile.
- `reported/patch/`: aggregate diff, commit messages, image build log.
- `reported/tests/`: red/green unit-test logs per commit, plus the 11-file regression run against its baseline.
- `reported/sweep/`: `summary.txt`, per-arm c1/c4 JSONL, and server logs for BASE, FP8C-HC and the quality run (LAN IP redacted).
- `reported/quality/`: quality JSON for FP8B and FP8C.
- `reported/scripts/`: sweep, decode probe, quality gate, and the all-reduce/bandwidth/FP8 GEMM/fused-MoE microbenches.
- `reported/SHA256SUMS`: checksums of everything under `reported/` and `launch/` (check with `sha256sum -c reported/SHA256SUMS` from this directory).
