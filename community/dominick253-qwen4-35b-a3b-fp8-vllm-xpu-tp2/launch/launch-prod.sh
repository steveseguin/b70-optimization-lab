#!/usr/bin/env bash
# Production (2026-12-05 cutover): 16 GiB host-RAM prefix offload ("parked conversations").
# OffloadingConnector keeps evicted prefix KV (attention + mamba state) in /dev/shm-backed pinned RAM,
# so a parked agent conversation reloads over PCIe instead of re-prefilling. Budget is ONE total across TP ranks.
# Video [2026-12-05 owner]: image cap scoped to images_kwargs; video cap 8388608 px = 4,096 visual tokens per clip.
# --media-io-kwargs num_frames -1 per model card; --trust-request-mm-kwargs lets LAN clients (video-ask) set fps per request.
# HYPEROPT [2026-12-06, owner "maximum throughput", FP8 weights + FP8 KV kept]: prior = launch-prod.sh.bak-pre-hyperopt-20261206
#  - MTP 1 -> 2 (c1 +6-10% measured; MTP3 slower)
#  - Engram/PLE table in pinned host RAM (ENGRAM disk_offload false): removes the per-step host stream sync of the SSD gather
#  - online FP8 W8A16 per-channel for the checkpoint's BF16 dense linears (GDN qkvz/out, attn qkv+indexer/o, shared expert, lm_head, hyper-connection mixers);
#    routed experts stay the checkpoint's block FP8. Evidence: t3code ai-inference/hyperopt-2026-12-06/NOTES.md
set -Eeuo pipefail
export PORT=8001 NAME=qwen4-vllm-intel KV=fp8 MTP=2 SEQS=5 UTIL=0.98 MNBT=4096 MAXLEN=262144
export ENGRAM='{"disk_offload": false}'
export IMAGE=local/vllm-xpu-qwen4:b70-fork-1cdfe5e0  # fork dom/qwen4-xpu-b70-hcfp8 1cdfe5e09 (HC mixers accept online FP8 targets)
exec /home/dom/vllm-qwen4-xpu-20261205/launch.sh \
  --attention-config.indexer_kv_dtype fp8 \
  --quantization-config '{"targets":{"*linear_attn.in_proj_qkvz":{"weight":"fp8_per_channel_static","activation":null},"*linear_attn.out_proj":{"weight":"fp8_per_channel_static","activation":null},"*self_attn.qkv_proj":{"weight":"fp8_per_channel_static","activation":null},"*indexer.index_qk_proj":{"weight":"fp8_per_channel_static","activation":null},"*self_attn.o_proj":{"weight":"fp8_per_channel_static","activation":null},"*mlp.shared_expert.gate_up_proj":{"weight":"fp8_per_channel_static","activation":null},"*mlp.shared_expert.down_proj":{"weight":"fp8_per_channel_static","activation":null},"*hyper_connection.input_mix_weight_down_block_inject":{"weight":"fp8_per_channel_static","activation":null},"*hyper_connection.input_mix_weight_up":{"weight":"fp8_per_channel_static","activation":null},"*hyper_connection_mixer.input_mix_weight_down":{"weight":"fp8_per_channel_static","activation":null},"*hyper_connection_mixer.input_mix_weight_up":{"weight":"fp8_per_channel_static","activation":null},"re:.*lm_head$":{"weight":"fp8_per_channel_static","activation":null}}}' \
  --mm-processor-kwargs '{"images_kwargs":{"size":{"longest_edge":4194304,"shortest_edge":65536}},"videos_kwargs":{"size":{"longest_edge":8388608,"shortest_edge":4096}}}' \
  --media-io-kwargs '{"video":{"num_frames":-1}}' \
  --trust-request-mm-kwargs \
  --kv-transfer-config '{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"cpu_bytes_to_use":17179869184,"blocks_per_chunk":1}}'
