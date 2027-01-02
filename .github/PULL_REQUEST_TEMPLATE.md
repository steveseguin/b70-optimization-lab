## Purpose

Describe the focused change and why it is useful. Link the issue, experiment,
or result packet where applicable.

## Fast CPU CI & Hygiene Checklist

- [ ] **Scope:** Only files needed for this PR are modified; unrelated workflows,
      external trees, and generated artifacts are untouched.
- [ ] **Zero-PII receipts:** Any added/edited `results/*.json` or `results/*.md`
      contain no local home paths (`/home/<user>`, `C:\Users\<user>`), emails,
      IPs, serials, or credentials (`bash tools/contrib_kit.sh --self-test`).
- [ ] **Win11/Linux parity:** `arcane/tests/test_capability_matrix.py` passes
      (no untracked `#if.*__linux__` guards or undocumented capability gaps).
- [ ] **IKC & Xe2 audit:** Kernel packs, `.ze_info` reports, and `.spv` binaries
      pass `tools/audit_xe2_pack.py` (`grf == 256` with `wg <= 512`, `0 spill`,
      `0 Float64`); IKC changes pass `tools/ikc/lint_core.py` and `ikc_selftest.c`.
- [ ] **Exact verification commands** (run locally before requesting review):
  ```bash
  python3 -B tools/ikc/lint_core.py
  gcc -std=c99 -O2 -Wall -Wextra -Werror -pedantic -DIKC_HOST_ONLY -DIKC_NO_FMA -ffp-contract=off spec/ikc/reference/ikc_selftest.c -o /tmp/ikc_selftest -lm && /tmp/ikc_selftest
  python3 -B tools/audit_xe2_pack.py --self-test
  bash tools/contrib_kit.sh --self-test
  PYTHONPATH=arcane/serve:cli python3 -B -m unittest arcane/tests/test_audit_xe2_pack.py arcane/tests/test_capability_matrix.py
  ```

## Provenance And Rights

- Base commit:
- Candidate commit / patch path:
- Upstream or third-party sources and licenses:
- [ ] I have the right to submit this material under the repository `LICENSE`.
- [ ] I removed secrets, private data, model weights, and unrelated artifacts.

## Test Identity And Evidence

- GPU model/count/VRAM/interconnect (including negotiated PCIe generation/width per card and shared uplinks/risers/external enclosures):
- OS/kernel/driver/compiler/accelerator runtime:
- Model and exact revision:
- Quantization (including KV/draft model):
- Engine/runtime commits and local patches:
- Exact command and environment:
- Prompt/output/context, batch, concurrency, repeats:
- Cold/warm/cache/speculation policy:
- Metric definition and result:
- Quality gate and result:
- Result JSON/log paths:
- Closest known-good result:
- Exact delta from that baseline:
- Exact contribution to credit (patch, recipe delta, measurement, or intake lead):

If a field does not apply, explain why rather than deleting it.

## Safety And Scope

- [ ] I inspected the diff for unintended or generated changes.
- [ ] I preserved relevant negative/superseded evidence and did not overwrite an
      older result silently.
- [ ] I did not expose credentials or require unnecessary privilege.
- [ ] I did not disturb the active Qwen 27B INT4 TP=2 lane, its processes, or
      modified external vLLM/XPU-kernel trees.
- [ ] I labeled contributor-reported and independently verified claims
      distinctly.

Review and hardware validation are manual and task-specific. Submission does
not guarantee execution, ranking, merge, support, or LocalMaxxing publication.
