# Wave `[steve-b70s-mistral5-nano-2x-4x-vram]` — 100% VRAM-Resident `2×` & `4×` Intel Arc Pro B70 EP2/EP4 for `NemoChonk-Nano-95B-A7B-Preview` (`4× B70`: **`120.72 tok/s`** coding decode, **`364.41 tok/s`** coding prefill, **`0.0` expert-weight H2D**, **`18/18` exact token-array SHAs**, **`+0/+0/+0` spills**, **`TOTAL_NEW_GPU_FAULTS=0`**)

- **Host / Devices:** `steve-b70s` — `4× Intel Arc Pro B70` (`BMG-G31`, `0000:23/27/43/47`, `34,242,297,856 B` each / `128 GiB` total, `iommu=pt`), `icpx 2026.3.0`, `ocloc 26.44.40734.11`, Level Zero `1.18.40734+11`
- **Base / Binary SHA-256:** base `d50830a13b` · prior dual-installed `ec3708f9ce9065fcb6596d5877c53f4c12b4c37113021c8ffcf2587508921c8b` · v1 audited `902bc148cd757651f48b114b42b248b3ead6ff89b164e33c9652e19c4ff577f8` → **shipped dual-installed v2 `4924ff0aff1495aa057e3c3445185d2d34650b29646ebfcf4feda27fec075342`**
- **Result JSON:** [results/nemochonk-2x-4x-vram-ep-steve-b70s.json](nemochonk-2x-4x-vram-ep-steve-b70s.json) · Prior wave: [results/nemochonk-821-slru-screen-steve-b70s.md](nemochonk-821-slru-screen-steve-b70s.md)
- **Scope / Disjointness:** strictly `nemochonk_tu.o` + `b70_engine.cpp` guard & CLI help + standalone CPU unit test + receipts (`arcane/src/models/nemochonk_ep_policy.hpp`, `arcane/src/models/nemochonk_graph.hpp`, `arcane/src/models/nemochonk_tu.cpp`, `arcane/tools/b70_engine.cpp`, `arcane/tests/test_nemochonk_ep_cpu.cpp`) — **`0` edits** to `arcane/include/**`, **`0` new direct `getenv()`**, **`0` new GPU kernels**, **`1×` path untouched**.
- models: opus=claude-opus-5-6(high,impl) kimi=k3.2-flash(high,tests+bench+ro-audit) astra=gpt-6.3-astra(xhigh,ro-audit-v1+re-audit-v2:PASS-with-notes-0/0/4-docs-folded) carbon=paused(credit-directive)

## Architecture Summary

Master-Worker EP2/EP4 keeps **all `14,336` routed MXFP4 experts (`44.625 GiB`) 100% resident in GDDR6 VRAM** with **`host_experts=0`** and **`0.0 MiB` expert-weight PCIe H2D** — no `ram_experts`, no `d_stage`, and no `ExpertSlru` cache in EP mode:
- **Capacity-aware contiguous partition (`nemochonk_ep_policy.hpp`):** targets balanced `512 / W` (`256/256` on `2×`, `128/128/128/128` on `4×`), spilling any Card-0 deficit cleanly to worker ranks. `local_slot(moe_layer, e)` indexes `[28][count[r]]` directly in `xetile16` layout.
- **Direct Level Zero IPC P2P (`p2p=1`, default via existing `B70_TP_P2P`):** master allocates `[d_latent | d_y]` inside a **single 64B-aligned contiguous device buffer `d_ep_io`** — **1 exported IPC handle shared across peers (1 mapping per peer)**, bidirectional self-test at load with RAII `HostPages` drain/leak guard on exception (`test_ep_p2p()`), never calls `zeMemPutIpcHandle` (avoids NEO FD-reuse aliasing). `close_ep_p2p()` retains `p.p2p_base` on failed close and returns `bool`, checked by `release_ep_p2p()` and `~NemoChonkGraph()`. Workers read `p2p_latent` and write their disjoint `job.out` rows (`3,072 B` stride) directly to `p2p_y` before `peer_ev` waits precede `finish_moe`.
- **Host-staged fallback (`--p2p off` / `B70_TP_P2P=0`):** automatically used if IPC is disabled or peer self-test fails; merges contiguous rank-owned row runs back into master `d_y`.
- **Streaming direct-to-VRAM load:** reads `28` MoE layers sequentially in batches (`POSIX_FADV_DONTNEED` per batch) and packs `xetile16` straight onto owning cards in drained 32-expert batches (`22.7–23.5 s` pack / **`29.05–40.51 s`** warm total load on v2; `ep2_spec3` `40.51 s`, other 4 EP configs `29.05–29.65 s`).

## Live `4× B70` Parity & Performance Matrix (v2 binary, `--ctx 4096 --kv f16 --mode lossless --slots 1`)

**Every single one of the `18` prompt runs (`6` configs × `3` prompts) matched exact token-array SHA-256** (identical generated 128-token ID arrays across all configs and Wave `#821`; token parity, not floating-point logit ULP parity):
- `long_p1024`: `2ff286e126fae3afe6f607800bb42d20e0f49aee96aa09e27a7927ab05a3bfbb`
- `golden_france`: `46ccaa3797d7d17ecd1cd49aaa3711ba3186fa8953e24fa203b8061757253e1f`
- `realistic_coding`: `24e1a8cde9cad595e0134d7c3275642f7a9415357ab579ee5918cafd4d7c50a4`

All `6` configs recorded **`TOTAL_NEW_GPU_FAULTS=0`**. In EP mode, `pcie_h2d_MiB=0.0` denotes **expert-weight H2D transfers only** (routing tables and host-fallback activations still cross PCIe). Aggregate decode lists **emitted-token tok/s (`384` tokens, incl. 1 prefill-supplied token/prompt) / decode-generated tok/s (`381` tokens)**.

| Config | `spec` | `p2p` | Expert Split | Per-Card VRAM (`MiB`) | Total VRAM (`GiB`) | Expert H2D (`MiB`) | Load (`s`) | `long_p1024` Decode | `golden_france` Decode | `realistic_coding` Decode | `pf + dec` (`emit` / `gen` agg) |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| `x1_spec3` (`1×` regr.) | `3` | — | `7116/14336` + `44.62 GiB` RAM | `~0:30095.4`* | `29.39` | `84,028.9` | `40.11` | `62.63 t/s` (`2044 ms`) | `95.19 t/s` (`1345 ms`) | `96.54 t/s` (`1326 ms`) | `11,447.4 ms` (`81.46` / `80.82` t/s) |
| `ep2_p2p_off_spec3` | `3` | `0` | `[0:256,1:256]` | `0:30069.1, 1:22860.1` | `51.69` | **`0.0`** | `29.47` | `67.48 t/s` (`1897 ms`) | `103.09 t/s` (`1242 ms`) | `105.94 t/s` (`1208 ms`) | `9,368.9 ms` (`88.34` / `87.65` t/s) |
| **`ep2_spec3` (`2× EP2`)** | `3` | `1` | `[0:256,1:256]` | `0:30069.1, 1:22860.1` | `51.69` | **`0.0`** | `40.51` | **`72.66 t/s`** (`1762 ms`) | **`111.26 t/s`** (`1150 ms`) | **`114.38 t/s`** (`1119 ms`) | **`8,835.9 ms`** (`95.26` / `94.51` t/s) |
| **`ep4_spec3` (`4× EP4`)** | `3` | `1` | `[0:128,1:128,2:128,3:128]` | `0:18645.1, 1–3:11436.1` | `51.71` | **`0.0`** | `29.65` | **`76.66 t/s`** (`1670 ms`) | **`116.99 t/s`** (`1094 ms`) | **`120.72 t/s`** (`1060 ms`) | **`8,492.2 ms`** (`100.41` / `99.63` t/s) |
| `ep2_spec0` (`2× EP2`) | `0` | `1` | `[0:256,1:256]` | `0:28147.9, 1:22860.1` | `49.81` | **`0.0`** | `29.05` | `62.63 t/s` (`2044 ms`) | `64.20 t/s` (`1994 ms`) | `63.61 t/s` (`2012 ms`) | `10,847.0 ms` (`63.48` / `62.98` t/s) |
| `ep4_spec0` (`4× EP4`) | `0` | `1` | `[0:128,1:128,2:128,3:128]` | `0:16723.9, 1–3:11436.1` | `49.84` | **`0.0`** | `29.61` | `64.08 t/s` (`1997 ms`) | `65.66 t/s` (`1949 ms`) | `64.86 t/s` (`1974 ms`) | `10,573.3 ms` (`64.86` / `64.35` t/s) |

*\*Note: `x1_spec3` `~30095.4 MiB` is an approximate conversion from the rounded `29.39 GiB` banner (`30090.24–30100.48 MiB`). All v2 runs loaded warm from host page cache (`29.05–40.51 s`, `22.7–23.5 s` expert pack). In the earlier v1 sweep, cold RAID NTFS load on `ep2_spec3` was `264.31 s` (`242.2 s` pack) and partially warm `ep4_spec3` was `92.71 s` (`50.0 s` pack).*

### Prefill Comparison (`spec=3`, v2 binary)

| Config | `long_p1024` (1,138 tok) | `golden_france` (6 tok) | `realistic_coding` (517 tok) | Total Prefill (1,661 tok) |
|---|---:|---:|---:|---:|
| `x1_spec3` (`1×` `#821`) | `4,428.96 ms` (`256.95 t/s`) | `98.10 ms` (`61.16 t/s`) | `2,206.11 ms` (`234.35 t/s`) | `6,733.17 ms` (`246.69 t/s`) |
| `ep2_p2p_off_spec3` | `3,462.45 ms` (`328.67 t/s`) | `28.14 ms` (`213.22 t/s`) | `1,531.48 ms` (`337.58 t/s`) | `5,022.07 ms` (`330.74 t/s`) |
| **`ep2_spec3` (`2× EP2`)** | `3,316.46 ms` (`343.14 t/s`) | `25.69 ms` (`233.55 t/s`) | `1,462.56 ms` (`353.49 t/s`) | **`4,804.71 ms`** (`345.70 t/s`, **`1.40×`** vs `1×`) |
| **`ep4_spec3` (`4× EP4`)** | `3,225.83 ms` (`352.78 t/s`) | `23.49 ms` (`255.43 t/s`) | `1,418.72 ms` (`364.41 t/s`) | **`4,668.04 ms`** (`355.82 t/s`, **`1.44×`** vs `1×`) |

- **Direct Level Zero IPC P2P vs host fallback (`2× EP2 spec=3`):** **`+7.8%`** faster aggregate decode (`94.51` vs `87.65 t/s` gen; `95.26` vs `88.34 t/s` emit) and **`+4.5%`** faster aggregate prefill (`345.70` vs `330.74 t/s`).
- **`4× EP4` vs `1×` (`#821`, `spec=3`):** **`+25.0%`** coding decode (`120.72` vs `96.54 t/s`), **`+22.4%`** `long_p1024` decode (`76.66` vs `62.63 t/s`), **`+22.9%`** `golden_france` decode (`116.99` vs `95.19 t/s`), **`1.44×`** faster aggregate prefill, **`1.35×`** faster prefill+decode (`8,492.2` vs `11,447.4 ms`), **`0` host expert RAM**, **`0.0 MiB` expert-weight H2D**.
- **Note on `4×` headroom:** workers hold only **`11.17 GiB` (`11,436.1 MiB`)** and master **`18.21 GiB` (`18,645.1 MiB`)** with `MTP-3`, leaving **`~13–20 GiB/card`** free for long context, concurrent slots, or future full-model TP.

## Verification, Gates & Audits

- **CPU unit tests (ASan+UBSan `-Werror`, pre-v2, unchanged policy/ops):**
  - `test_nemochonk_ep_cpu`: **`7/7` suites, `8,563,271 / 8,563,271 PASS` (`0` failures)**
  - `test_nemochonk_ops_cpu`: **`1,509,121 / 1,509,121 PASS` (`0` failures)**
- **Static env gate:** `arcane_kernel_gate.py env-check --no-allowlist` **`ok=true` (`69` scanned, `0` violations)**.
- **CLI help check:** `b70_engine --help` updated to `nemochonk (NemoChonk-Nano-95B-A7B: 1/2/4 cards, ...)`.
- **`.ze_info --baseline` (v2):** `ZEINFO_V2_RC=0`, **`images=76, kernels=6590, spills=19, private_kernels=17, thread_buffer_kernels=42, new_or_changed=[]`**.
- **Live GPU faults (v2):** `TOTAL_NEW_GPU_FAULTS=0` across all `6` suites and all `4` cards.
- **Inherited out-of-scope caveat:** `nemochonk_graph.hpp:278–281` still calls `release_sampler_scratch()` after `quarantine()`, and `xe2_sampler.hpp:1074–1079` suppresses failed waits before freeing scratch (predates EP).
- **Dual read-only audits (`Carbon Pro` paused, `0` credits):**
  - **Kimi K3.2 Flash (`high`, v1):** `PASS-with-notes (0 P0 / 0 P1 / 3 minor P2)`.
  - **Codex Astra 6.3 (`xhigh`, v1):** `FAIL (0 P0 / 1 P1 / 4 P2)` — P1 (`test_ep_p2p` host buffer RAII drain/leak guard), P2 (`close_ep_p2p` bool return & pointer retention), P2 (`b70_engine.cpp:2831` CLI help), and P2 receipt precision notes all fixed in v2.
  - **Codex Astra 6.3 (`xhigh`, v2 re-audit):** `PASS-with-notes (0 P0 / 0 P1 / 4 docs-only P2)` — all P1/P2 code fixes verified; all 4 docs-only notes folded above.
