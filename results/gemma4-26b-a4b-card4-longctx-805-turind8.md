# `1× B70` (Card 4) `Gemma 4 26B-A4B-it-UD-Q8_K_XL` `#805` Long-Context Probe (Shipped `arcane-v2.11-universal`) — **VRAM Fit Finding**

- **Wave:** `turind8-gemma4-26b-a4b-card4-longctx-805`
- **HEAD commit:** `815db3a32a2d91c93ee15538423cacb7f937d324` | **Bundle:** shipped `arcane-v2.11-universal` (`bin/arcane` `621bfc1ca1f6...`, zero compiles, zero repo edits)
- **Topology:** Card 4 ONLY (`ZE_AFFINITY_MASK=4`, `0000:a3:00.0`, `31.89 GiB` VRAM; cards `0,1,2,3,5` untouched)
- **Outcome:** **Clean, zero-fault `HTTP 502` VRAM-reserve finding** — `gemma-4-26B-A4B-it-UD-Q8_K_XL` (`26.20 GiB` base VRAM, `26.308 GiB` `fdinfo`) leaves only `~5.58 GiB` headroom on a single `31.89 GiB` B70. At `ctx=65536`, `kv=q8_0` (`VMM Paged KV reserved=7,040.00 MiB VA`), `32k_T1` (`34,219` Gemma4 tokens) exited cleanly with `@@ERR failed KP: VMM device VRAM reserve exceeded` after `55.2 s` — **no GPU hang, `SIGTERM 0.514 s rc=0`, `0` orphans, `journal_fault_delta=0`.**

## Key Findings

1. **Exact `1×` `32 GiB` B70 fit limit for `UD-Q8_K_XL`:**
   - Base model VRAM: **`26.20 GiB`** engine log / **`26.308 GiB`** `fdinfo` (out of `31.89 GiB` total).
   - `ctx=65536`, `kv=q8_0` VMM reservation: **`7,040.00 MiB VA` (`6.875 GiB`)**.
   - At `32k_T1` (`prompt_tokens=34,219`), engine reported clean error: `@@ERR failed KP: VMM device VRAM reserve exceeded` (`elapsed_ms=55,239`, `HTTP 502`).
   - **Recommendation:** Use **`2×` B70 (`TP2`)** or a **smaller quant (`Q4_K_M` / `IQ4_XS`)** for `32K–64K` Gemma 4 26B-A4B coding-agent sessions.
2. **Broken symlink & HDD load speed on `steve-TURIND8-2L2T`:**
   - Model-store symlink targets `3TB_GREEN_HDD` (underscores), while the mounted volume is `3TB GREEN HDD` (spaces).
   - Cold load from spinning HDD took **`349.52 s`** (`~71 MB/s` sustained read, `load_s=351.10 s` to `/health` ready).
3. **Graceful error handling verified on shipped `arcane-v2.11-universal`:**
   - Under clean `env -i` (`ZE_AFFINITY_MASK=4`, `B70_HOST_CACHE_MB=1024`), `arch=gemma4`, `tool_dialect=gemma4`, `tok=native`, `Host prefix cache enabled`, `SWA tail mode: on`, and `ram_integrity=1` all initialized cleanly.
   - Clean `SIGTERM` shutdown in **`0.514 s`**, `rc=0`, `orphans=0`.

## Engine Log (Verbatim, Scrubbed)

```text
[arcane] card=0 name=Intel(R) Arc(TM) Pro B70 Graphics arch=BMG-G31 max_compute_units=256 local_mem_size=131072 sub_group_sizes=[16,32] global_mem_size=34242297856 pci_bdf=0000:a3:00.0
[Gemma4] VMM Paged KV active (reserved=7040.00 MiB VA, physical=0.00 MiB, page=2 MiB)
[Gemma4] Wave-14A: fuse_gu=off (0/30 layers, -; B70_GEMMA4_FUSE_GU=1) lm_head=whole (262144 rows/rank)
[Gemma4] Wave-15J: post_fuse=on (B70_GEMMA4_POST_FUSE; -150 launches per full-trunk call per rank)
[Gemma4] Q4_K M256 QKV split-reuse eligible writers: 0/30
[Gemma4] Host prefix cache enabled (budget=1024 MiB, min_tokens=16, pageable)
[Gemma4] ram_integrity=1 strict=0 (checksums of the saved K/V)
[Gemma4] Host prefix cache SWA tail mode: on (B70_GEMMA4_HC_SWA_TAIL)
[b70_engine] Loaded Gemma-4-26B-A4B-It (arch=gemma4 MoE 128x8, L=30, E=2816, FF=2112, H=16/8, HD=512, V=262144) on card(s) 0 [0000:a3:00.0] (TP=1) | ctx=65536 slots=1 kv=q8_0 kv_layout=q8_0 mode=balanced mtp=0 | VRAM=26.20 GiB | 349.52s
[universal_server] cards=0 pci_bdfs=0000:a3:00.0
[universal_server] native CPU tokenizer helper enabled
[universal_server] Ready: gemma-4-26b-a4b-it-ud-q8-k-xl (gemma4, mode=balanced, kv=q8_0, wire=f32, mtp=0, slots=1 [single-slot], replicas=1 [0], tok=native) on http://127.0.0.1:53341
[universal_server] ERROR request_failure id=chatcmpl-0242430c95b0 api=openai stream=1 phase=generate-before-prefill-marker replica=0 prompt_tokens=34219 max_tokens=1024 ctx=65536 elapsed_ms=55239 error=WorkerError
```

## Hygiene

- `load_s=351.10 s` | `total_process_elapsed_s=409.39 s` | `mem_before=5,281.4 MiB` | `mem_min=4,752.6 MiB` | `mem_after=7,453.8 MiB` | `swap_after=22,256.7 MiB`
- `zero_repo_edits=true`, `zero_compiles=true`, local lab dirty files: `0`, `orphans_after_exit=0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`): **`journal_fault_delta=0`**. `dmesg_fault_delta=null` (`Operation not permitted` for unprivileged user).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
