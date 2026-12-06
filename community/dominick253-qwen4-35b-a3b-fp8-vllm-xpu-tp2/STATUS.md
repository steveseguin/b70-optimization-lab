# Qwen4-35B-A3B-FP8 vLLM XPU TP2 on 2x Arc Pro B70 (MTP2, Engram in RAM, online FP8 dense)

## Classification

| Field | Value |
| --- | --- |
| Evidence level | `community-reported` |
| Patch review status | unreviewed by the lab (contributor side: red/green unit tests per commit; two read-only AI-agent reviews of the commits, launchers, and logs, 2026-12-05 and 2026-12-06) |
| Tested in reference lab | no |
| Safe to merge as documentation | yes (no binaries, weights, credentials, or LAN addresses; one LAN IP in three server logs replaced with `<lan-ip-redacted>`) |
| Eligible for `repro/` or `results/` | no until `B70-tested` |

## Maintainer Review (2026-12-06)

Maintainer section, added after merging [PR #125](https://github.com/steveseguin/b70-optimization-lab/pull/125) (`3a45a720414461661a5e98eab1b32380f9c848c5`). The contributor's text below is unchanged.

| Field | Value |
| --- | --- |
| Evidence level | `community-reported` (unchanged) |
| Patch review status | static audit only, no execution in reference lab yet |
| Tested in reference lab | no |
| Claims entry | [`claims/dominick253-qwen4-35b-a3b-fp8-vllm-tp2.json`](../../claims/dominick253-qwen4-35b-a3b-fp8-vllm-tp2.json) (`status: submitted`) |

**Checked here:**
- All 62 packet files under `community/dominick253-qwen4-35b-a3b-fp8-vllm-xpu-tp2/` plus the claim JSON were audited: no binaries, credentials, or unredacted LAN addresses; `eval "xa=($extra)"` in `reported/scripts/hsweep3.sh` and `serve_arm.sh` was inspected and confirmed to be benign local CLI-arg splitting.
- `sha256sum -c reported/SHA256SUMS` passed for every file (`EXIT=0`), and the aggregate patch digest matches `3663080e24611f1d428bf64c9812cd5c3bdbdf2d4b22425f4fd2cfa611718b0d`.
- Cross-checked reported numbers against `reported/sweep/BASE.{c1,c4}.jsonl`, `reported/sweep/FP8C-HC.{c1,c4}.jsonl`, and `reported/quality/QUAL-FP8C-qual.json`: all c1/c4 rates and quality counts (`198/200` gsm8k, `5/5` needles at `171,587` tokens, tool call OK) match `README.md`, `STATUS.md`, and the claim file.
- `tools/validate-claims.py`, `tools/check-repository-hygiene.py`, and `tools/validate-repro-guides.py` all pass (PR #125 also fixed the pre-existing decode-only `text_measurements` validation failure on `main`).

**Notes for a future reference-lab replay (`B70-tested`):**
- Omit the two client-policy commits (`d02f765ce`, `e4d9901b6`) for a neutral replay.
- Run a matched same-window BF16-dense vs online-FP8-dense A/B with the lab's 12-prompt server suite and a logit/KL quality gate to isolate the online-FP8 effect from MTP2 and pinned-RAM Engram.

```text
Contribution: Qwen4-35B-A3B-FP8 vLLM XPU TP2 fork & serving recipe (rank isolation, XPU Engram offload, online FP8 dense + hyper-connection quantization, MTP2)
Contributor: dominick253 (https://github.com/dominick253)
Status: acknowledged
Validated effect: not measured
Evidence: community/dominick253-qwen4-35b-a3b-fp8-vllm-xpu-tp2/
Included in: none
```

## Provenance

- Contributor: [dominick253](https://github.com/dominick253)
- Source PR or URL: this PR; source fork [dominick253/vllm](https://github.com/dominick253/vllm), branch [`dom/qwen4-xpu-b70-hcfp8`](https://github.com/dominick253/vllm/tree/dom/qwen4-xpu-b70-hcfp8)
- Commits: candidate `1cdfe5e09a903a1703cc9ee80917a8cbc03514b3`; base `7c8aa4c51cc7dc7b68076171c1b7fbea9492673f` (head of upstream [vllm-project/vllm#71939](https://github.com/vllm-project/vllm/pull/71939)), itself on vLLM `main` `d865a269a`. Six contributor commits: `d10fa5656`, `aed3063bd`, `d02f765ce`, `35a1dcefb`, `e4d9901b6`, `1cdfe5e09` ([`reported/patch/commits.txt`](reported/patch/commits.txt)).
- Aggregate patch: [`reported/patch/vllm-qwen4-xpu-b70-7c8aa4c51..1cdfe5e09.patch`](reported/patch/vllm-qwen4-xpu-b70-7c8aa4c51..1cdfe5e09.patch), `git diff --binary 7c8aa4c51 1cdfe5e09`, 16 files, +972/-38, SHA-256 `3663080e24611f1d428bf64c9812cd5c3bdbdf2d4b22425f4fd2cfa611718b0d`.
- Right-to-submit statement present: yes (PR body)
- Third-party material and attribution:
  - vLLM (Apache-2.0): the patch is a diff against vLLM sources; unchanged context lines and modified upstream files stay under Apache-2.0.
  - Qwen4 on Intel GPUs: upstream vLLM PR #71939 by Artur Fierka (`7c8aa4c51`, "[XPU][Model] Qwen4: run Qwen4MoeForConditionalGeneration on Intel GPUs"). That is the pre-existing base and is **not** part of this contribution.
  - Base container: `vllm/vllm-openai-xpu:nightly-9bf3920799299413edbed2e23ad1f216dc5e0e91` (vLLM project).
  - Model: [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8), Qwen team. No weights are included.

## Claim

On 2x Arc Pro B70 (TP2), Qwen4-35B-A3B-FP8 on this vLLM fork with MTP2, the Engram/PLE table in pinned host RAM, and online FP8 W8A16 per-channel quantization of the checkpoint's BF16 dense linears reaches **120.8 / 128.5 / 125.5 tok/s single-stream decode** and **327.8 / 326.6 tok/s c4 sum-of-stream decode (314.8 / 310.2 tok/s c4 wall-clock output)**, against 98.9 / 99.6 / 99.3 and 287.2 / 285.7 (280.7 / 278.9 wall) for the contributor's previous configuration in the same window and harness. Quality on the candidate: gsm8k 198/200, 5/5 needles at 171,587 prompt tokens, and tool-call OK.

## Contributor Environment

| Field | Value |
| --- | --- |
| GPU model / count / VRAM | 2x Intel Arc Pro B70 (BMG G31, `8086:e223`), 32 GB each, TP2, one card per TP worker (`VLLM_XPU_ISOLATE_RANK_DEVICES=1`) |
| PCIe | Card 0 (`03:00.0`) behind CPU root port `00:01.1`; card 1 (`08:00.0`) behind CPU root port `00:01.3` (AMD Granite Ridge). Each card's upstream switch port (`01:00.0`, `06:00.0`, Intel `e2ff`) negotiated **16 GT/s (Gen4) x8**, reported by `lspci` as "downgraded" from its x16 capability. The board splits CPU lanes x8/x8. No chipset uplink in the path. The endpoint behind the card's internal switch reports 2.5 GT/s x1, the usual B70 internal link. Risers or extenders: not recorded. No GPU P2P (`CCL_TOPO_P2P_ACCESS=0`). |
| Host | AMD Ryzen 9 9950X (16C/32T), 62,382,664 kB MemTotal, NVMe SSD (WD Black SN850X) for weights |
| OS / kernel | Ubuntu 26.04.1 LTS, `7.0.0-44-generic` |
| GPU driver (`i915` / `xe`) and version | in-tree `xe`, srcversion `B4A14F345F9CCBDF2F65FAD` |
| compute-runtime / level-zero | Host: `libze-intel-gpu1`/`intel-opencl-icd` `26.27.39122.11-0`, `libze1` `1.36.0`. Container: `26.31.39395.16-1~24.04~ppa1`, `libze1` `1.32.0-1~24.04~ppa1`, `intel-sycl-rt` `2026.1.2`, oneCCL `2022.1.2`, torch `2.15.0+xpu`, triton-xpu `3.9.0`, `vllm-xpu-kernels` `0.1.18` |
| Engine / image and exact version | vLLM `0.35.0rc1.dev208+g9bf392079.xpu` base image (digest `sha256:2388b13639e10c7f0d754f79cebedabd2d9b36a788373fdba761bda0976a3ac3`), Python-source overlay of `git archive 1cdfe5e09 vllm` ([`launch/Dockerfile.overlay`](launch/Dockerfile.overlay)), local image `local/vllm-xpu-qwen4:b70-fork-1cdfe5e0`, image ID `sha256:db0b4df9bc955b4778006cc81f74aed7b577e639b70f443bae7cf3c2cf5c24fd`. The overlay tree was re-checked on 2026-12-06 with `diff -rq` against `git archive 1cdfe5e09 vllm`: identical, 4,542 files. Docker `29.1.3`. |
| Model repo and revision | `Qwen/Qwen4-35B-A3B-FP8` @ `4d35041fcd017a5608bd83bb65388757919d029c` (all 55 HF download metadata entries agree; same as HF `main` on 2026-12-06) |
| Quantization (weights / KV / activations) | Checkpoint: routed experts block-FP8, other linears BF16. **Online, at load:** FP8 per-channel static weights, BF16 activations (W8A16) for 12 module patterns: GDN `in_proj_qkvz`/`out_proj`, attention `qkv_proj`/`o_proj`, indexer `index_qk_proj`, shared-expert `gate_up_proj`/`down_proj`, four hyper-connection mixer weights, and `lm_head`. 333 layers quantized. Vision tower BF16. KV cache `fp8`. QSA indexer cache `fp8`. Draft: native MTP head, 2 speculative tokens. |
| Command and environment variables | [`launch/launch-prod.sh`](launch/launch-prod.sh) → [`launch/launch.sh`](launch/launch.sh) (as run). Measured arms used the same flags on port 18001 through [`reported/scripts/hsweep3.sh`](reported/scripts/hsweep3.sh) and [`reported/scripts/serve_arm.sh`](reported/scripts/serve_arm.sh). Key flags: `--tensor-parallel-size 2 --max-model-len 262144 --max-num-seqs 5 --max-num-batched-tokens 4096 --gpu-memory-utilization 0.98 --kv-cache-dtype fp8 --enable-prefix-caching --enable-chunked-prefill --engram-config '{"disk_offload": false}' --speculative-config '{"method":"mtp","num_speculative_tokens":2}' --attention-config.indexer_kv_dtype fp8 --quantization-config '{"targets":{…}}'`, plus the OffloadingConnector (16 GiB host KV tier), the mm/video caps, and the qwen4 tool/reasoning parsers. Env: `ZE_AFFINITY_MASK=0,1 VLLM_XPU_ISOLATE_RANK_DEVICES=1 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 CCL_ATL_TRANSPORT=ofi FI_PROVIDER=tcp FI_TCP_IFACE=lo CCL_ZE_IPC_EXCHANGE=pidfd CCL_SEND=direct CCL_RECV=direct CCL_TOPO_P2P_ACCESS=0 CCL_LOCAL_RANK_ID_ENV=LOCAL_RANK GLOO_SOCKET_IFNAME=lo`. Container: `--privileged --network host --shm-size 32g --ulimit memlock=-1:-1`. |
| Prompt / output / context lengths, concurrency | Decode probe ([`reported/scripts/decode_probe.py`](reported/scripts/decode_probe.py)): 5 fixed realistic one-sentence prompts (code, networking, Rust, history, React), chat completions, thinking on (server default effort), `ignore_eos`, 768 output tokens. c1 runs 3 rounds and every round uses prompt 0, the code task. c4 runs 2 rounds with prompts 0-3. Exact prompt token counts were not recorded; they are short user prompts plus the chat template. Server context 262,144, 5 sequences. Also `vllm bench serve` random 1024 in / 256 out, c1, 8 prompts, seed 42, `ignore_eos`. |
| Cache and speculation policy | Prefix caching on, but each probe round is a fresh request and cache hits were not separated (see Known Issues). Warmup: one c1 and one c4 64-token request before measuring, after graph capture. MTP2, standard rejection sampling, sampling at server defaults (no temperature sent). Mean acceptance length 2.00 (`1 + accepted/drafts` from `/metrics`). |
| Metric definition, repeats, dispersion, TTFT | Per-stream decode tok/s = `(completion_tokens - 1) / (t_last_chunk - t_first_chunk)`. c4 "sum" = sum of the 4 per-stream rates. c4 "wall" = all output tokens / (last chunk − earliest request start). c1 x3 and c4 x2 rounds, all values listed above (no single-number averaging). TTFT for these short prompts: 0.06-0.07 s at c1, 0.07-0.15 s at c4. |
| Logs / JSON / durable links | [`reported/sweep/`](reported/sweep/) (`summary.txt`, per-arm `*.c1.jsonl`/`*.c4.jsonl`, server logs for BASE / FP8C-HC / QUAL-FP8C), [`reported/quality/`](reported/quality/), [`reported/tests/`](reported/tests/), [`reported/patch/`](reported/patch/). Checksums: [`reported/SHA256SUMS`](reported/SHA256SUMS). |

## Reference Lab Environment

Nothing was executed in the reference lab.

## What Was Actually Run Here

Nothing. This entry is a contributor submission. Every number in it comes from the contributor's dual-B70 host on 2026-12-05/06 UTC.

## Findings

Contributor-side observations, not lab findings:

- **Host-RAM mirroring with two B70s in one Level Zero context.** With both cards visible to one process (xe, kernel 7.0.0-44, host compute-runtime 26.27), every VRAM allocation also showed up as an equal-size `drm-resident-gtt` allocation on the other card. MemAvailable dropped by the same amount: a 6 GiB tensor cost about 6.1 GiB of host RAM. TP2 of this model OOM-killed the 59 GiB host until each TP worker was started with only its own card visible (`d10fa5656`, `VLLM_XPU_ISOLATE_RANK_DEVICES=1`). Isolated ranks need `CCL_TOPO_P2P_ACCESS=0`: with `1`, all_reduce in the vision MLP deadlocked during `profile_run`. A test image with compute-runtime 26.35 and both cards visible showed only 0.06 GiB of drop per 4 GiB allocation, so newer runtimes may make the isolation unnecessary. That image was not used for serving.
- **Engram disk offload costs about 2 ms per step at c1.** With the 19.1 GiB PLE table read from SSD (`disk_offload: true`), py-spy showed the worker main thread 87% in `stage_host_rows`, a stream sync. Moving the table to pinned host RAM removed that bubble (RAMPLE2 arm). The disk path stays in the patch as the low-host-RAM option.
- **The BF16 dense linears dominate the decode step, not the FP8 experts.** An eager per-step profile before the change showed BF16 GEMMs at 7.96 ms against 4.08 ms for the MoE grouped GEMM. In the checkpoint only the routed experts are FP8. Online FP8 W8A16 of the dense layers (FP8A → FP8B with `lm_head` → FP8C with hyper-connection mixers) produced most of the gain. Microbench: `fp8_gemm_w8a16` took 25 µs against 45 µs for BF16 on the GDN qkvz shard, and 433 µs against 853 µs on the `lm_head` shard, with 2.7% relative GEMM error.
- **The hyper-connection mixers needed a code change** (`1cdfe5e09`). `GatedResidual` built its linears with `quant_config=None`, so `--quantization-config` targets could never reach them.
- **Things that did not help:** `FI_PROVIDER=shm` failed to start (needs `CCL_ATL_SHM`). Removing the loopback pin with SYCL all-reduce thresholds hung at the first collective. SYCL simple-threshold env alone was neutral (97-99 c1). MTP3 was slower at c4 (238-244 against 283-287 for MTP2, and 289-291 against 302-325 with FP8B). All-reduce cost about 9 µs per call, roughly 0.8 ms per step, which is not the bottleneck.
- **Ceiling estimate** (contributor arithmetic, not measured): at c4 with MTP2, about 80 unique experts x 1.57 MB/card x 42 layer passes is about 5.3 GB/card/step of expert weights, at least 9.1 ms per step at an achievable ~580 GB/s/card. That puts c4 at about 880 tok/s or less with every other cost at zero. The measured c1 of about 125 tok/s is roughly 44% of the c1 bandwidth floor.
- **Fused routed+shared MoE decode op** (`vllm_xpu_kernels` `moe_shared_fused_decode_interface`, synthetic per-tensor FP8): 91 µs/layer at M=3 against 117 µs for the stock routed-only path. That projects to about +8-10% at c1 and ~0 at c4. It needs block → per-tensor expert requantization and was **not** integrated.

The microbench numbers in the last four bullets come from the contributor's notes. Their scripts are in [`reported/scripts/`](reported/scripts/); their raw stdout was not preserved.

## Known Issues

- **Precision class changed.** Online FP8 W8A16 of layers the checkpoint ships in BF16 (including `lm_head` and the hyper-connection mixers) is a different quality class from the official FP8 checkpoint. The quality gate is narrow: gsm8k uses `reasoning_effort=low` (about 150 tokens per answer), plus one long-context needle test and one tool call. No long-thinking/xhigh, code-generation, or perplexity/KL comparison against the BF16-dense baseline was run.
- **Baseline quality was not re-run in the same window.** The previous configuration's gsm8k on the contributor host was 197/200 idle (2026-12-05, older image) and 194-196/200 under live client load. The candidate's 198/200 was measured idle on the test port. Treat these as the same within noise, not as an improvement.
- **The c1 probe reuses prompt 0 (code task) in every round.** A natural-stop prose probe (no `ignore_eos`) on the promoted server gave 135 tok/s at c1, so the content mix matters.
- **Prefix-cache hits were not separated:** the c1 rounds repeat the same short prompt. Decode-rate metrics start at the first output chunk, so prefill caching barely affects them, but TTFT figures may include cache hits.
- **KV pool differs between runs with the same flags:** 1,353,179 tokens (5.16x at 262,144) in the sweep arm and 1,325,488 (5.06x) in the quality run. The cause was not isolated. The FP8C-HC sweep log also shows `Found duplicate keys --engram-config` (launcher default plus arm override); the resolved config confirms `disk_offload=False`.
- **Arm images were set by the caller, not by the sweep script.** `hsweep3.sh` takes the image from the caller's `IMAGE` env (default `b70-fork-e4d9901b` in `launch.sh`). The FP8C-HC arm needs `1cdfe5e0`. The server log's "Quantizing 333 layers" including `hyper_connection` targets is only accepted by `1cdfe5e09` code, which shows that image was used. The `vllm bench serve` client in the sweep runs from the `e4d9901b` image (client only).
- **Stale image label and comment.** `launch/Dockerfile.overlay` still has `LABEL vllm.overlay.commit=d02f765ce…` and a comment naming `7c8aa4c51`; the overlay actually copied was `1cdfe5e09`, as verified above.
- **Host RAM is tight with the pinned Engram table** (about 19 GiB over 2 ranks) plus the 16 GiB shm KV offload tier: MemAvailable was about 8.6 GiB after promotion on the 59 GiB host. Use `ENGRAM='{"disk_offload": true}'` on smaller hosts and accept the ~2 ms/step bubble.
- **The container runs `--privileged` with `--network host`.** A hardened replay may need `--device /dev/dri` plus explicit group/cap settings instead.
- **Two commits are client policy, not performance.** `d02f765ce` and `e4d9901b6` remap OpenAI `reasoning_effort` (none→off, minimal→low, medium→high, high→xhigh) for the contributor's agent clients; they change request semantics. `35a1dcefb` makes `/v1/responses` drop foreign reasoning `encrypted_content` instead of returning HTTP 400. Neither affects the decode measurements. Omit `d02f765ce`/`e4d9901b6` for a neutral replay.
- **`xpu_rank_isolation` parses `ZE_AFFINITY_MASK` entries with `int()`,** so sub-device (`0.0`) or UUID masks are rejected.
- **The disk-offload row gather is a per-row Python `preadv` loop** with a host sync. It is functional but slow at prefill.
- **Production on the contributor host later moved to `--max-num-seqs 6`** (owner choice, 2026-12-06 04:41 UTC). It was not re-measured; the numbers above are for 5.

## Open Questions For The Contributor

- Run the lab's realistic 12-prompt server suite (`tok_s_1_100_intervals_after_ttft`, cold, `cached_tokens=0`) against this server so it can be placed next to existing Qwen4 rows (own-runtime `UD-Q4_K_XL` / `XeBit4`, a different engine and quantization class).
- Run a same-window A/B quality gate (BF16-dense against online-FP8-dense) with long-thinking and code tasks, plus a logit KL on a fixed prompt set.
- Re-run on compute-runtime ≥ 26.35 without rank isolation, to see whether the GTT mirroring is gone and whether P2P collectives then work.

## Disposition

Submitted as `community-reported`. Nothing goes to `repro/` or `results/`. A B70 replay in the lab would need the base image digest above, `git archive 1cdfe5e09 vllm` as the overlay, and the model revision above. A matched decode probe and quality gate against the same image with the `--quantization-config` targets removed would separate the online-FP8 effect from MTP2/Engram-RAM. That replay could raise the entry to `B70-tested`.
