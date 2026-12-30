# Issue #587 — Static Audit of Mixed-Slot DFlash-2 / DSpark / Wide-MTP Draft-Row Calculation in Arcane

Date: 2026-12-30  
Scope: Static codebase screening only (zero kernel, graph, or runtime code changes).  
Host: AI-5090 (Windows 11) — full audit across all active Arcane model families (`arcane/src/models/*`, `arcane/include/kernels/*`, `arcane/tools/b70_engine.cpp`, `arcane/serve/universal_server.py`).

## 1. Executive Verdict

**Verdict: `NO-GO` — zero cross-slot draft-row waste exists in any active Arcane path; no follow-up mixed-slot row-budget optimization experiment is warranted.**

1. **Only Qwen4-35B-A3B (`qwen4exp`) supports multi-slot (`wide_slots > 1`) together with speculative drafting/verification** (wide MTP `blk.40` or wide DFlash-2, mutually exclusive with each other). Every other active Arcane model family strictly enforces `--slots 1` whenever DFlash-2, DSpark, MTP, or PromptLookup is attached, at both the CLI (`arcane/tools/b70_engine.cpp`) and graph/factory level.
2. **In Qwen4-35B-A3B, every active mixed-slot stage already performs tight variable-length compaction** (`sum_s (...)`) with **0 cross-slot padding** to `slots * max_k`:
   - Wide DFlash-2 drafter forward: tightly packs `m_tot = sum_j (n_j + 1)` trunk rows and compacts out anchors to `n_tot = sum_j n_j` rows for selector, LM head, top-k, and D2H; context injection packs strictly `n_inj = sum_j nc_j` accepted rows.
   - Wide MTP (`blk.40`) drafter forward: compacts per depth `d` onto only slots with `depths[b] > d` (`live` rows, total `sum_b depths[b]`); post-verify KV replay packs strictly accepted rows.
   - Wide target verifier: packs strictly `rows = sum_{b: max_new[b] > 0} (1 + depths[b])` across trunk, GDN spans, wide QSA, MoE, and LM head.
3. **Only residual / non-mixed-slot extra row calculations exist**, none of which represent cross-slot draft-row waste:
   - Inherent hardware micro-tile rounding applied **once** to the already-packed total `M` (`0..7` zero-filled lanes for 8-row Xe2 XMX/ESIMD subtiles, or `xebit4_xmx_mpad(M) - M` for XeBit4 FWHT-128).
   - Single-slot-only bidirectional block geometry (`B70_MUSE_DFLASH_FULL_FORWARD=1`, default OFF in Muse Glimmer 1.5; `B_` backbone rows when `nd < B_` in single-slot DeepSeek-V4.1 DSpark).
   - Target-only non-speculative Muse `WN` mixed prefill/decode (`any_needed ? B : 0` LM-head rows, 0 draft rows).

---

## 2. Active Model Support & Guard Matrix

Base contract: [`arcane/src/models/model_graph.hpp`](../arcane/src/models/model_graph.hpp) (lines 372–380) defines `virtual bool supports_wide_mtp() const { return false; }` and `virtual void forward_wide_batch_mtp(...)`. Only `Qwen4Graph` overrides them ([`arcane/src/models/qwen4_graph.hpp`](../arcane/src/models/qwen4_graph.hpp), lines 5726 and 13728).

| Model / Architecture | Multi-slot + Speculative Supported? | Exact Guard Citations (CLI + Graph / Factory) |
|---|---|---|
| **Qwen4-35B-A3B** (`qwen4exp`) | **YES** — Wide MTP (`slots 2..8`, `draft <= 3`) OR Wide DFlash-2 (`slots 2..8`, `--spec 1..7`); mutually exclusive with each other | CLI: [`b70_engine.cpp`](../arcane/tools/b70_engine.cpp) L2912–2925 (`--dflash` allows `1..8` slots, `--spec 1..7`, rejects `--mtp > 0`). Graph: [`qwen4_graph.hpp`](../arcane/src/models/qwen4_graph.hpp) L1129–1130 (`MAX_WIDE_MTP_DRAFT = 3`, `MAX_WIDE_MTP_SLOTS = 8`), L4349–4364 (`apply_spec_request`), L4367–4377 (`startup_mtp_depth` clamps wide MTP to `MAX_WIDE_MTP_DRAFT` for `slots <= 8`, disables for `slots > 8`), L4379–4382 (`wide_mtp_loaded`, `wide_df2_loaded`), L5726 (`supports_wide_mtp()`). |
| **Muse Glimmer 1.5** (`muse-glimmer`) | **NO** — Mutually exclusive (`slots 2..16` target-only on 1 card; DFlash-2 / PromptLookup single-slot only) | CLI: [`b70_engine.cpp`](../arcane/tools/b70_engine.cpp) L3651–3659 (`most_slots = cards.size() == 1 && draft_path.empty() ? 16 : 1`). Graph: [`muse_glimmer_graph.hpp`](../arcane/src/models/muse_glimmer_graph.hpp) L2932–2933 (`if (slots_ > 1 && (tp_ != 1 \|\| draft \|\| !vision_path.empty())) throw`), L3660 (`supports_prompt_lookup()` requires `slots_ == 1`), L3804 (`supports_wide_batch()` requires `!assistant_`). |
| **DeepSeek-V4.1** (`deepseek41`) | **NO** — Mutually exclusive (`slots 2..128` target-only; DSpark / PromptLookup single-slot only) | CLI: [`b70_engine.cpp`](../arcane/tools/b70_engine.cpp) L3757–3760 (`slots > 1 && !draft_path.empty()` rejected). Graph: [`deepseek41_graph.hpp`](../arcane/src/models/deepseek41_graph.hpp) L4827–4828 (`if (wide_slots_ > 1) throw std::invalid_argument("DeepSeek41: DSpark --draft requires --slots 1")`), L4861 (`if (wide_slots_ == 1) init_prompt_lookup()`), L10099 (`supports_wide_batch()`). |
| **Inkling-2-Mini** (`inkling2` / `inkling2_loop`) | **NO** — Mutually exclusive (`Inkling2WideGraph` vs single-slot `Inkling2Graph` + DFlash-2) | CLI: [`b70_engine.cpp`](../arcane/tools/b70_engine.cpp) L3425–3429 (`use_wide && !draft_path.empty()` rejected). Factory: [`inkling2_tu.cpp`](../arcane/src/models/inkling2_tu.cpp) L175–176 (`if (!draft_path.empty()) throw`). [`inkling2_wide.hpp`](../arcane/src/models/inkling2_wide.hpp) L1997 (`supports_wide_batch()`). |
| **LFM3 / LFM2 / LFM2.5** (`lfm3`, `lfm2`, `lfm2moe`) | **NO** — Single-slot only (no wide-batch support) | CLI: [`b70_engine.cpp`](../arcane/tools/b70_engine.cpp) L3632–3641 (`slots != 1` rejected), L3834–3837 (DSpark requires `--slots 1`, no `--wide-bench`). Factory: [`lfm3_tu.cpp`](../arcane/src/models/lfm3_tu.cpp) L40–41 (`cards.size() != 1 \|\| num_slots != 1` throws). |
| **Gemma-4** (`gemma4`) | **NO** — Mutually exclusive (wide-batch on `tp == 1 && !swa_ring_.active`; MTP single-slot only) | CLI: [`b70_engine.cpp`](../arcane/tools/b70_engine.cpp) L3872–3875 (`slots != 1 \|\| wide_bench > 0` rejected with `--draft`). Graph: [`gemma4_graph.hpp`](../arcane/src/models/gemma4_graph.hpp) L1724 (`supports_wide_batch()`), L2134–2135 (`attach_mtp`: `if (wide_slots != 1) throw`). |
| **Qwen3.5 / Qwen3.8** (`qwen35`, `qwen35moe`) | **NO** — Single-slot only (no wide-batch support) | CLI: [`b70_engine.cpp`](../arcane/tools/b70_engine.cpp) L3854–3857 (`slots != 1 \|\| wide_bench > 0` rejected with MTP). Engine: [`engine.hpp`](../arcane/src/engine.hpp) L339 (`make_qwen35_graph` takes no `num_slots`). |
| **NemoChonk** (`nemochonk`) | **NO** — Single-slot only (no wide-batch support) | CLI: [`b70_engine.cpp`](../arcane/tools/b70_engine.cpp) L3701–3704 (`requested_slots != 1 \|\| slots != 1` rejected). Factory: [`nemochonk_tu.cpp`](../arcane/src/models/nemochonk_tu.cpp) L44–45 (`cards.size() != 1 \|\| num_slots != 1` throws). |
| **Dense & MLA-MoE** (`dense_graph.hpp`, `mla_moe_graph.hpp`) | **NO** — No DFlash-2/DSpark/MTP; PromptLookup single-slot only | [`dense_graph.hpp`](../arcane/src/models/dense_graph.hpp) L773, L907, L1031 (`lookup_draft_k_` only for `wide_slots == 1`). [`mla_moe_graph.hpp`](../arcane/src/models/mla_moe_graph.hpp) L34, L189, L596 (`wide_slots = 1` fixed). |

---

## 3. Row-Packing Audit of Qwen4-35B-A3B (Sole Multi-Slot Speculative Path)

### 3.1 Server Scheduler & Engine Dispatch
- [`arcane/serve/universal_server.py`](../arcane/serve/universal_server.py) (lines 8482–8486, 8839–8844): separates speculative decode requests (`phase == "decode"` with `min(max_tokens - gen_count, ctx - pos) > 1`) from plain prefill / final-token requests and transmits exact per-slot `max_new = min(draft_k + 1, req.max_tokens - req.gen_count, ctx - req.pos)` via `WM`.
- [`arcane/tools/b70_engine.cpp`](../arcane/tools/b70_engine.cpp) (lines 1618–1660 `WM` handler, lines 1937–1949 `run_wide_bench`): dispatches directly into `eng.graph->forward_wide_batch_mtp(...)`.

### 3.2 Per-Slot Filtering & Mixed-Slot Budget Packing
In `Qwen4Graph::forward_wide_batch_mtp` ([`arcane/src/models/qwen4_graph.hpp`](../arcane/src/models/qwen4_graph.hpp), lines 13728–13787):
- Slots with `max_new[b] == 0` are skipped immediately (0 rows in both drafter and target verifier).
- Per-slot remaining draft budget: `budget = std::min(max_new[b] - 1, slot_ctx - pos - 1)` (line 13750).
- **DFlash-2 eligibility** (lines 13751–13756): only slots with `budget > 0 && pos > 0 && state.valid_from <= std::max(0, pos - qdf2::WIN + 1)` are appended to `df2_items[n_df2_act++]`. Slots with `budget == 0` (e.g. final token `max_new == 1`), `pos == 0`, or stale drafter window are excluded from drafting and receive `depths[b] = 0`.
- **MTP eligibility** (lines 13757–13759): `depths[b] = std::min(mtp_draft, budget)` iff `pos > 0 && slot_has_mtp_h[slot]`, else `0`.

### 3.3 Wide DFlash-2 Drafter Forward & Context Injection
- **Per-slot draft length** ([`qwen4_graph.hpp`](../arcane/src/models/qwen4_graph.hpp) L14482–14540, specifically L14489): `n_j = std::min({it.budget, spec_max, df2_adaptive ? df2_adapt_depth(it.slot) : spec_max})`.
- **Tight variable-length packing** in `forward_topk_batch_rank` ([`arcane/src/models/qwen4_dflash2.hpp`](../arcane/src/models/qwen4_dflash2.hpp), lines 2462–2474):
  - `mbs[j] = n_j + 1` (1 anchor + `n_j` mask rows; anchor is required for bidirectional block attention), `ns[j] = n_j`.
  - `args.row_off[j] = args.m_tot; args.m_tot += mbs[j];` → **`m_tot = sum_{j=0}^{n_act-1} (n_j + 1)`**.
  - `args.mask_off[j] = args.n_tot; args.n_tot += ns[j];` → **`n_tot = sum_{j=0}^{n_act-1} n_j`**.
- **Drafter 5-layer trunk** (`qwen4_dflash2.hpp` L2487–2625): embed, RMSNorm, `cproj_conv0_batch`, `wq`, `wkv`, `QkNormRopeBatchK`, `wo`, `wgu+SiLU`, and `wdown` execute on tightly packed `m_tot`; attention loops per slot `j` over exact `mb = mbs[j]` at `args.row_off[j]` (L2521–2532 fused, L2576–2593 non-fused); final norm compacts out anchor rows into strictly `n_tot` rows (`compact_out = true` at L2549–2550, or per-slot `ns[j]` at L2618–2622).
- **Selector, LM head, Top-K, D2H** (`qwen4_dflash2.hpp` L2629–2664, L3538–3625): all operate strictly on `n_tot = sum_j n_j` rows (LM head batches contiguous slots sharing the same `LmSlice` shortlist with `cn = sum ns[j]`).
- **Context injection on commit** (`qwen4_graph.hpp` L13421–13446, `qwen4_dflash2.hpp` L2030–2109): `inject_rows_batch_rank` packs strictly `n_inj = sum_j nc_j` accepted rows (`nc = accepted[b] + 1 - skip`), never rejected drafts.
- **Cross-slot draft-row waste:** **0 rows**.

### 3.4 Wide MTP (`blk.40`) Drafter Loop & KV Replay
- **Per-depth compaction** ([`qwen4_graph.hpp`](../arcane/src/models/qwen4_graph.hpp), lines 13809–13837): for `d = 0 .. mtp_draft - 1`, compacts only slots with `depths[b] > d` into `live` contiguous rows (`dt[0..live-1]`, `ds`, `dp`), breaking immediately if `!live`. Total drafter rows = **`sum_{b=0}^{B-1} depths[b]`**.
- **Post-verify KV replay** (`commit_wide_rows_rank`, `qwen4_graph.hpp` L13447–13473): tightly packs strictly accepted rows (`k = (drafted[b] > 0 ? 1 : 0) .. accepted[b]`).
- **Cross-slot draft-row waste:** **0 rows**.

### 3.5 Wide Target Verifier Forward
- **Row packing** ([`qwen4_graph.hpp`](../arcane/src/models/qwen4_graph.hpp), lines 13788–13806):
  - `offsets[b + 1] = offsets[b] + (max_new[b] == 0 ? 0 : 1 + depths[b])`
  - `const int rows = offsets[B];` → **`rows = sum_{b: max_new[b] > 0} (1 + depths[b])`**.
  - Every row in `[0, rows)` is consumed: `target[first + k]` (`0 <= k < depths[b]`) verifies draft `k+1`, and `target[first + depths[b]]` supplies the bonus token on full acceptance.
- **Target kernels** (`qwen4_graph.hpp` L13274–13365): `run_wide_target(..., rows, ...)` passes exact `rows` into trunk layers and LM head; GDN spans ([`gdn_spans.hpp`](../arcane/src/models/gdn_spans.hpp) L185: `"The functor consumes the real span length, never padded rows"`) and wide QSA ([`qwen4_wide_qsa_fast.hpp`](../arcane/src/models/qwen4_wide_qsa_fast.hpp) L26) operate on exact flattened `rows`.
- **Cross-slot draft-row waste:** **0 rows**.

---

## 4. Residual / Non-Mixed-Slot Padding Inventory

No cross-slot `sum_s (max_k - k_s)` padding exists anywhere. For completeness, all remaining extra/padded row calculations in active paths are cataloged below:

| Path & Exact Citations | Extra-Row Formula | Trigger Conditions | Follow-Up Verdict |
|---|---|---|---|
| **Qwen4 DFlash-2 Wide Q4_0_P DPAS** ([`qwen4_df2_wide.hpp`](../arcane/src/models/qwen4_df2_wide.hpp) L34–169, `WideQ40PK`) | `(8 - (m % 8)) % 8` (`0..7` zero-filled DPAS lanes per `<= 32`-row chunk, masked on store) | `m_tot >= 9`, `B70_QWEN4_DF2_WIDE_DPAS=1` (default ON), non-verify mode | **NO-GO** — Inherent 8-row Xe2 XMX DPAS hardware subtile width applied once to tightly packed `m_tot`. |
| **Qwen4 Wide Q8_0_P ESIMD** ([`qwen4_df2_wide.hpp`](../arcane/src/models/qwen4_df2_wide.hpp) L176–259; [`qwen4_wide_verify_fast.hpp`](../arcane/src/models/qwen4_wide_verify_fast.hpp) L123, L168; [`qwen4_wide_verify_p3.hpp`](../arcane/src/models/qwen4_wide_verify_p3.hpp) L249) | `(8 - (m % 8)) % 8` (`0..7` branchless tail-tile overlap rows via `m0 = M - 8`, store-masked via `m0 + m >= own`) | `M ∈ [9, 64]` with `M % 8 != 0`, Q8_0_P drafter LM head or wide verify dense/down | **NO-GO** — Deliberate branchless 8-row ESIMD tail-tile overlap on tightly packed `M`. |
| **Qwen4 XeBit4 FWHT + XMX** ([`xe2_xebit4.hpp`](../arcane/include/kernels/quant/xe2_xebit4.hpp) L2110–2112; [`qwen4_dflash2.hpp`](../arcane/src/models/qwen4_dflash2.hpp) L3455, L3482; [`qwen4_wide_verify_xmx.hpp`](../arcane/src/models/qwen4_wide_verify_xmx.hpp) L108–135, L244–253) | `xebit4_xmx_mpad(M) - M`, where `mpad = (M >= 64) ? ceil(M/64)*64 : ceil(M/32)*32` | XeBit4 target/head with `M >= 9` | **NO-GO** — Hardware 32/64-row XMX activation-plane padding on tightly packed `M`; rows `>= M` are zero-filled and never stored. |
| **Muse Glimmer 1.5 Single-Slot Full-Forward** ([`muse_glimmer_graph.hpp`](../arcane/src/models/muse_glimmer_graph.hpp) L1279–1283, L4056–4057, L4099–4101; [`muse_glimmer_dflash_host.hpp`](../arcane/src/models/muse_glimmer_dflash_host.hpp) L534–567; [`muse_glimmer_dflash.hpp`](../arcane/src/models/muse_glimmer_dflash.hpp) L1699–1806) | `unused_tail = min(16, max_new, remaining_ctx) - (verify_cap + 1)` backbone-only rows (LM head, selector, top-k, and target verify run strictly on `n = verify_cap`) | **Single-slot only**, opt-in `B70_MUSE_DFLASH_FULL_FORWARD=1` (**default OFF**, #590) | **NO-GO** — Single-slot, default OFF, intentional bidirectional block quality opt-in. |
| **DeepSeek-V4.1 Single-Slot DSpark** ([`deepseek41_dspark.hpp`](../arcane/src/models/deepseek41_dspark.hpp) L695–745, `draft_block`) | `B_ - nd` backbone-only rows when `nd < B_` (`B_ = --spec`, default 5); `project_head` and `launch_markov_head` run on `nd` rows only | **Single-slot only**, only when `nd < B_` (`B70_DSV41_DSPARK_VERIFY_CAP < dspark_k_` or final tokens near `max_new`/`max_ctx`) | **NO-GO** — Single-slot only, architectural bidirectional block size `B_`; normal decode has `nd == B_` (`0` extra rows). |
| **Muse Glimmer 1.5 Non-Speculative `WN`** ([`muse_glimmer_graph.hpp`](../arcane/src/models/muse_glimmer_graph.hpp) L3878–3925, `forward_wide_batch_masked`) | `sum_{b: needs_logits[b] == 0} 1` LM-head rows when at least one other slot needs logits (0 draft rows; target-only) | Muse `--slots 2..16`, mixed `WN` batch (prefill + decode) | **NO-GO** — Not speculative/drafting; intentional weight-bandwidth-bound design (`any_needed ? B : 0`). |

---

## 5. Gate Decision

Close Issue #587's static screen as **verified clean (`NO-GO`)**:
- Existing Arcane packers already eliminate all cross-slot draft-row waste across mixed slots in Qwen4-35B-A3B (the only active multi-slot speculative architecture).
- All other model families prohibit mixing multi-slot with DFlash-2, DSpark, or MTP at both CLI and graph layers.
- Zero kernel changes or follow-up experiments are needed.
