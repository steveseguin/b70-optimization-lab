# Wave-61 — Stage 4 Video Cumulative Audit, Legacy Cleanup & `arcane-v2.7-universal` Release

- Date: 2026-12-28 (UTC)
- Host: `steve-TURIND8-2L2T` (`6× Intel Arc Pro B70`, `192 GiB` VRAM, `15 GiB` host RAM)
- models: opus=W61 kimi=W61 astra=W61 carbon=W61
- playbook: no-change(reused ScopedHostStage quarantine, AsyncErrorLatch lifetime tracking, disjoint TUs, source-hash release stamps)

## Summary

Wave-61 completes **Phase 3 (Stage 4 Video Finale)**:

1. **Codex Astra 6.3 `xhigh` Cumulative Audit (`229,286` tokens) — `18/18` Findings Closed:**
   - **Track A (Claude Opus 5.6 `--effort high`) + sister edits:** `#1` (`ScopedHostStage` across MiniMax-H3 TE/Video/Audio VAEs), **`#5` (fixed default MiniMax-H3 L0 FA2 softmax scale `0.12741917748006897f → 0.12751743082459868f` = exact `log2(e)/sqrt(128)`)**, `#8` (lifetime teardown-failure & latch checks), `#9` (per-upload latch checks incl. `minimax_h3_pipeline_tu.cpp:287`), `#10` (cooperative `FailureGroup` cancel), `#13` (pre-TE video VAE shard checks), `#15` (`2^20` pre-TE combined token check).
   - **Track B (Kimi K3.1 Pro `--thinking high`):** `#2` (`ScopedHostStage` across LTX loader/DiT/model/text encoder), `#6` (shape-specific 4-card VRAM admission catching `64×64/233f/1fps` `32.28 GiB > 31.00 GiB`), `#7` (explicit `Ltx25AvBlockRunner` & `head.l0_gemm` drain poisoning), `#8` (lifetime teardown-failure snapshot), `#17` (shared `8,192` audio latent limit rejecting `329f @ 1fps` upfront), `#18` (accurate `audio_overlapped` receipt).
   - **Track C (Kimi K3.2 Flash `--thinking high`):** `#3` (stale-build warnings, GPU offload target checks on all 3 binaries, live `smoke-test.sh` execution, deterministic `.src_sha256` provenance stamps), `#4` (HTTP `SIGTERM → 10s grace → SIGKILL` incl. `BaseException` escalation), `#11` (receipt-strict `media_files`), `#12` (`../lib` `LD_LIBRARY_PATH` + `-Wl,-rpath,$ORIGIN/../lib`), `#13` (3 indexed MiniMax-H3 video VAE shards in catalog), `#14` (Windows `-BuildLtx25` upfront throw), `#16` (HTTP `400` native parameter validation).
   - **Carbon Pro Verification (`48b86d95`):** confirmed `14/18` initially closed and caught 4 crisp residuals (`#2`, `#3`, `#4` `BaseException`, `#7` `head.l0_gemm`) — all 4 patched and verified before tagging.
   - Committed in **`3d21443bb1`** (`24` files, `802+/237-`).

2. **Surgical Legacy Video Cleanup (`fa91320336`):**
   - Pruned **`14,014`** unreferenced legacy files (`experiments/ltx25-b70/` **`597M → 87M`**), keeping both pinned `repro/*` folders (`1.6M`) and all referenced receipts.
   - All validators passed: `check-doc-links.py` (`0` broken / `466` docs), `--all-tracked` (`0` broken / **`8,318`** docs, `0` baseline errors), `check-manifest-paths.py` (`6,961` paths, `0` missing), `validate-repro-guides.py` (`47` guides valid), `validate-recipe-publication.py` (`PASS manifests=7`).

3. **Published Zero-oneAPI GitHub Release — [`arcane-v2.7-universal`](https://github.com/steveseguin/b70-optimization-lab/releases/tag/arcane-v2.7-universal):**
   - Tarball: `arcane-v2.7-universal-bmg_g31-ubuntu2404-x86_64.tar.gz` (`93,549,117` B, `90 MiB`, SHA-256 `c22044aeffe77c3d5530e26be6dd6cc9207c154cfde37a0f0f48f2b40ebe56e5`).
   - `manifest.json`: SHA-256 `7bf6292caca8e8dd3103ccb34182d185e6e651e4fdfb2518e4c560e9e2dc2549`.
   - `bin/arcane`: `2102c837…59bb` (`65` images / `6,218` kernels); `bin/arcane_ltx25`: `322a56b6…3556` (`59/59` **`0/0/0`**); `bin/arcane_minimax_h3`: `b8e0f0d4…87f` (`49/49` **`0/0/0`**).
   - `make-release.sh`: `Arcane smoke-test PASSED cleanly! Zero-oneAPI Arcane verification PASSED cleanly!`
   - Site & CLI refreshed (`cli/b70_cli/catalog.py`, `cli/test_b70.py`, `README.md`, `arcane/README.md`, `cli/README.md`, `docs/README.md`, `index.html`, `downloads.html`, `own-runtime.html`, `llms.txt`, `data/arcane-live-benchmarks.json`): `sync_arcane_site_data.py` `OK: v2.7 Wave-61 · 150 receipts`, `check_site_freshness.py` `OK: Arcane v2.7 Wave-61 · 0 warnings`.

## Post-Fix Live GPU Verification (`TOTAL_NEW_GPU_FAULTS=0`, `dmesg 40 → 40`)

- **MiniMax-H3 Card-4 Block-0 A/B (after `#5` FA2 scale fix):** `rel_l2` vs ESIMD dropped **34.4%** (`1.178181e-03 → 7.729943e-04`), **`312.05 ms` (`1.794×` vs ESIMD `559.92 ms`)**, `L0_GEMM_only rel_l2=0` (`hash_eq=1`), `repeat=1`, `nan=0`.
- **MiniMax-H3 `2× B70` `--steps 1` E2E smoke:** `total=73.40 s`, `dit=15.96 s`, **`vvae=37.89 s`**, `avae=0.69 s`, `VmHWM=2,029.6 MiB`, `99.660%` VRAM freed, valid `ffprobe` MP4.
- **LTX 2.5 `4× B70` final E2E smoke (`322a56b6…3556`):** **`total_generate_ms=4,948.66 ms` (`4.95 s`, `1.059×` vs ComfyUI `4×` `5.2415 s`)**, `audio_overlapped=true`, exact SHA-256 parity vs pre-relink run, `VmHWM=332 MiB`, valid `ffprobe` MP4.
