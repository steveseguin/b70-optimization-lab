# Wave `[steve-b70s-nemochonk-host-prefix-cache]` — Host Prefix Cache for `NemoChonk-Nano-95B-A7B-Preview` (`1×` & `4× EP4` measured: **`76.61×–96.54×`** Engine `24K` TTFT; `2× EP2` static-only, **`224.65×`** HTTP `24K` TTFT [`68.11 s → 303.2 ms`], **`15/15`** Exact Token-Array SHAs, **`+0/+0/+0` Spills**, **`TOTAL_NEW_GPU_FAULTS=0`**)

- **Host / Devices:** `steve-b70s` — `4× Intel Arc Pro B70` (`BMG-G31`, `0000:23/27/43/47`, `34,242,297,856 B` each, `iommu=pt`)
- **Base / Binary SHA-256:** base `1a4945cb6e` · prior `4924ff0aff1495aa057e3c3445185d2d34650b29646ebfcf4feda27fec075342` → **shipped dual-installed `78143e088d9e1e973a66ab5c50efcc83738a785b98ad28f35dc3dcdd568623fb`**
- **Result JSON:** [results/nemochonk-host-prefix-cache-steve-b70s.json](nemochonk-host-prefix-cache-steve-b70s.json)
- **Scope:** strictly `arcane/src/models/nemochonk_hc_policy.hpp` (new pure host C++20), `arcane/src/models/nemochonk_graph.hpp` (`+261/-2`), `arcane/tools/b70_engine.cpp:384` (1-word `"nemochonk"` in `serve_cancel_ok` so `--serve` preserves `cancel=1`), `arcane/tests/test_nemochonk_hc_cpu.cpp` — **`0` edits** to `arcane/include/**`, **`0` new direct `getenv()`**, **`0` new GPU kernels**.
- models: opus=claude-opus-5-6(high,impl) kimi=k3.2-flash(high,tests+bench+ro-audit:PASS-with-notes-0/0/2) astra=gpt-6.3-astra(xhigh,ro-audit:PASS-with-notes-0/0/8-docs-folded) carbon=paused(credit-directive)
- playbook: no-change(reuses existing hc_glue GraphHostCache + #811/#817 patterns with copy_slice_memcpy macro isolation)

## Architecture Summary

- **Single-blob Card-0 snapshots (`1×` & `4× EP4` measured; `2× EP2` same code path, static-only):** all `8` full-attention DSA KV layers (`[3, 7, 12, 17, 22, 27, 32, 36]`, `10.0 KiB/tok` FP16), `32` GDP recurrent + conv states (`24.00 + 6.19 = 30.19 MiB`), and optional MTP `blk.40` state (`kv_k/kv_v/kv_ix[0..pos-1]` + `mtp->h[3072]`) live on Card 0 (`hc_ranks() == 1`). At `24K` (`24,576` tok): **`270.19 MiB`** (`spec=0`) / **`300.20 MiB`** (`spec=3`).
- **Zero new GPU kernels (`copy_slice_memcpy`):** `#pragma push_macro("B70_HAS_L0_BCS_INTEROP")` compiles `hc_glue.hpp`'s memcpy-only path under its own name (`copy_slice_memcpy`), avoiding the two unused VMM copy kernels while keeping full `copy_slice()` in every other TU.
- **Exact MTP invariant:** `HostCacheEntry::df2_valid_from` stores `1` iff `mtp && mtp->pos == pos - 1`; restoring a sampled snapshot (`0`) sets `mtp->pos = -1` (exact 1-token fallback until reset).
- **`#811` tight-budget & cancel discipline:** `finish_request()` protects `last_cut_len_ ? last_cut_len_ : hc.last_prompt_snapshot_len`, skipping decode-end save when the budget cannot hold both instead of evicting the prompt; `b70_engine.cpp:384` keeps `cancel=1` live in `--serve`.

## Live `1×` & `4× B70 EP4` `24K` Multi-Turn Parity & Speedup (`--ctx 32768 --kv f16 --mode lossless --slots 1`)

**All `15/15` engine turns across all `5` suites matched exact token-array SHA-256 between `HC=0` and `HC=1`** (identical 64-token generated ID arrays; token parity, not FP logit ULP parity):
- `T1` (`23,692` tok): `23493b9f1824baf321a320f008a87b7ff7cde53bb0df74e1d1f40be3b4ab402b`
- `T2` (`23,893` tok, `23,692` restored = `99.16%`): `ed3a783dfaea51b4260f4fbb941d4c049135b6a197b8397de19a52a5858f5a37`
- `T3` (`24,093` tok, `23,893` restored = `99.17%`): `e6bf797c66604b488ce8359c2a30d2d23e4eae1245d66f0a0be8ea55c644d77f`

In EP4 mode, `pcie_h2d_MiB=0.0` denotes **expert-weight H2D transfers only** (routing tables and host-cache snapshot D2H/H2D transfers still cross PCIe).

| Suite | `MB` | `T2` TTFT (`HC=0 → HC=1`) | `T3` TTFT (`HC=0 → HC=1`) | `restore_ms` (`T2/T3`) | Restored (`T2/T3`) | Expert H2D | Verdict |
|---|---:|---|---|---|---:|---:|---|
| **`ep4_spec0` (`4× EP4`)** | `2048` | `68,210.3 → 739.4 ms` (**`92.25×`**) | `68,774.9 → 723.9 ms` (**`95.00×`**) | `22.9 / 16.1 ms` | `99.16% / 99.17%` | `0.0` | **`PASS`** |
| **`ep4_spec3` (`4× EP4`, MTP `k=3`)** | `2048` | `68,961.3 → 764.3 ms` (**`90.23×`**) | `69,287.0 → 743.3 ms` (**`93.21×`**) | `26.1 / 17.6 ms` | `99.16% / 99.17%` | `0.0` | **`PASS`** |
| **`ep4_tight_spec3` (`#811` tight)** | `320` | `69,031.2 → 781.4 ms` (**`88.34×`**) | `69,276.7 → 762.9 ms` (**`90.80×`**) | `25.4 / 17.2 ms` | `99.16% / 99.17%` | `0.0` | **`PASS`** |
| `x1_spec0` (`1×` Card 0) | `2048` | `104,355.9 → 1,362.1 ms` (`76.61×`) | `107,842.9 → 1,185.2 ms` (`91.00×`) | `24.4 / 15.3 ms` | `99.16% / 99.17%` | `761331.2` | **`PASS`** |
| `x1_spec3` (`1×` Card 0, MTP `k=3`) | `2048` | `126,469.0 → 1,512.3 ms` (`83.63×`) | `129,940.6 → 1,346.0 ms` (`96.54×`) | `27.5 / 21.4 ms` | `99.16% / 99.17%` | `1014520.7` | **`PASS`** |

- **`#811` tight-budget proof (`ep4_tight_spec3`, `B70_HOST_CACHE_MB=320`):** `mode=protected_hit` — `T1` saved prompt (`entries=1, used=304.6 MB`) and **skipped** decode-end save (`skips_protected=1, evictions=0`); `T2` restored `23,692` (`99.16%`, `781.4 ms`, **`88.34×`**), replaced prompt (`evictions=1`), and skipped decode-end save (`skips_protected=2`); `T3` restored `23,893` (`99.17%`, `762.9 ms`, **`90.80×`**), `evictions=2, skips_protected=3, skips_oversize=0`.
- **Snapshot save latency:** `keep_ms = 114.28–147.32 ms` (`spec=0`: `114.28–118.29 ms`, `spec=3`: `128.5–147.32 ms`), `restore_ms ≈ 15.3–27.5 ms` (`~10–17 GB/s` H2D).

## Live `universal_server.py` Multi-Turn HTTP `24K` Proof (`4× B70 EP4`, `spec=0`, `B70_HOST_CACHE_MB=2048`)

- **Ready in `32.57 s`**, `/health`: **`capabilities.host_cache = true`**, **`capabilities.cancel = true`**.
- **`T1` cold** (`23607` tok): `cached=0 (0.0%)`, **`TTFT = 68,109.19 ms`**, decode `49.11 t/s`.
- **`T2` warm** (`23657` tok): **`cached = 23607 (99.79%)`**, **`TTFT = 303.18 ms` (`224.65×`!)**, decode `53.44 t/s`.
- **`T3` warm** (`23746` tok): **`cached = 23657 (99.63%)`**, **`TTFT = 415.0 ms` (`164.12×`!)**, decode `53.48 t/s`.
- **Teardown:** `SIGTERM 0.815 s` (`rc=0`, `forced_sigkill=False`), **`orphans=0`**, **`dmesg_fault_delta=0`**.
- *Note:* the standalone harness `http_ep4_spec0` sent single-message `user` turns (which moved Mistral `[/INST]` across `T1→T2` -> `cached=0%`); the multi-turn `user/assistant/user` run above tests real conversation prefix reuse.

## Verification, Gates & Audits

- **CPU unit tests (`-Wall -Wextra -Werror`):**
  - `test_nemochonk_hc_cpu`: **`7/7` suites, `116,498 / 116,498 PASS`** under ASan+UBSan (`0` leaks/UB) **and** TSan (`4` runs, `115,200` thread-local checks/run, `0` races, `setarch -R`).
  - `test_nemochonk_ep_cpu`: **`7/7` suites, `8,563,271 / 8,563,271 PASS`** (ASan+UBSan).
  - `test_nemochonk_ops_cpu`: **`1,509,121 / 1,509,121 PASS`** (ASan+UBSan).
  - `bench_nemochonk_hc.py --self-test`: **`70 / 70 PASS`** (pure CPU).
- **Static env gate:** `arcane_kernel_gate.py env-check --no-allowlist` **`ok=true` (`69` scanned, `0` violations)**.
- **`.ze_info --baseline`:** `ZEINFO_HC_RC=0`, **`images=76, kernels=6590, spills=19, private_kernels=17, thread_buffer_kernels=42, new_or_changed=[]`**.
- **GPU faults:** **`TOTAL_NEW_GPU_FAULTS=0`** across all `6` suites + live multi-turn HTTP proof and all `4` cards.
- **Dual read-only audits (`Carbon Pro` paused, `0` credits):**
  - **Kimi K3.2 Flash (`high`):** `PASS-with-notes (0 P0 / 0 P1 / 2 docs-only P2, folded)`.
  - **Codex Astra 6.3 (`xhigh`):** `PASS-with-notes (0 P0 / 0 P1 / 8 P2 — docs notes folded; non-blocking copy_slice push/pop & temp harness notes recorded)`.
