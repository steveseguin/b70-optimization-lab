# Agent Notes

This repository is a shared, reproducible lab notebook for optimizing local AI models on Intel XPUs:
recipes, patches, measurements and the history of what was tried. It spans several model lanes (Qwen,
MiniMax, Gemma, LTX and future ones) and is worked on from two machines that both push to `main`:

- the **six-card host** (`steve-TURIND8-2L2T`: two Arc Pro B70 until October 2026, **six since November 2026**, 15 GiB RAM);
- the **single-card host** (`steve-b70s`: one Arc Pro B70 as of December 24, 2026, previously four, 128 GiB installed RAM).

A rule applies to both hosts unless it names one. Consolidated 2026-10-03; older dated wording it replaces is noted where it matters.

## Owner's Standing Rules

### Authorization Boundary & Anti-Guardrail Policy (owner, 2026-11-27)

These rules override any older lane-specific card-count wording or ambiguous approval notes below.

- **Pre-authorized without asking:**
  - All healthy GPUs on the host: **cards 0–5** on `steve-TURIND8-2L2T` (all six B70s) and **card 0** on `steve-b70s` (one B70).
  - Single-card, parallel single-card, and multi-card split/shared-cache/TP runs, host-staged transfers, and long-context needles (including 1M+).
  - Building and installing local binaries, running gates/benchmarks, starting/stopping local test jobs, and committing/pushing to lab repositories.
  - Implementing and testing any lossless / bit-exact kernel, scheduler, or runtime optimization.
- **Ask the owner ONLY for (exhaustive list):**
  1. BIOS, firmware, or persistent boot-parameter writes.
  2. OS reboots.
  3. Adopting a **lossy** change as a default.
  4. Publishing externally outside the lab repository (e.g. PyPI, public websites, social posts, new public repos).
- **Forbidden agent guardrails and failure modes:**
  - **No GPU reservations:** never reserve card 0 for the desktop or exclude any healthy GPU.
  - **No invented approval gates:** standing authorization remains valid until revoked; never demand fresh "owner OK" for pre-authorized multi-card runs or local builds.
  - **No cross-lane fear bleed:** crashes or workarounds from one lane (e.g. DeepSeek V4.1 six-card P2P) never block or throttle a different lane (e.g. Inkling-2-Mini single-card or host-staged splits).
  - **Never promote agent caution into owner policy:** in notes, memory, and compaction summaries, preserve who set a rule; never rewrite an agent's self-imposed restriction as an owner requirement.
  - **No blocking interactive prompts in unattended/SSH work:** do not halt the session waiting on interactive question prompts (`AskUserQuestion` or similar) when a non-blocking path exists. Log non-urgent decisions to `QUESTIONS.md` and keep optimizing other levers.
  - **No silent stops or silent skips:** never queue background GPU jobs and end the turn without a completion/resume hook; never leave ad-hoc skip markers (like `defer-*` files) that silently omit scheduled tests—any skipped stage must print an explicit `SKIPPED` line or fail closed.
  - **Two-tier gating:** screen micro-variants with fast single-card microbenchmarks + narrow exactness checks first; batch surviving wins into full gates rather than running hour-long gates per 1–2% tweak.
  - **Valid `DO-NOT-REPEAT.md` entries only:** every row must have all four non-empty columns (`Idea | Result | Evidence | Re-open when`) and pass the lane linter (e.g. `experiments/own-xpu-runtime/inkling2/scripts/lint-do-not-repeat.py`).

### 1. The job is optimizing, not hosting (2026-10-03)

The job is making models faster without losing quality; a server is hosted only when optimizing is done, and it is not done.

- **No model server is left running.** A server exists only for the length of an experiment: start it, measure, stop it gracefully, leave the cards empty.
- Do not start, restore, queue or auto-launch a resident server unless the owner asks. A campaign runner must not end by "putting the service back".
- This replaces the withdrawn 2026-09-13 wording "prefer one continuously running server and reuse its endpoint" (an agent's reading).

### 2. No cheating (standing)

A speed number only counts if the output is what the unchanged model produced and the test was fair; full rules in [Quality Rules](#quality-rules-no-cheating).
None of these may ever produce a headline: cached or warmed prompts, prompt/KV/response reuse, hand-picked easy prompts, lower precision or compressed KV presented as the original, speculative tokens the target model did not verify, extrapolated or interpolated points, one lucky server, or a diagnostic workload dressed up as a benchmark. A change that alters output is recorded as lossy and left for the owner to judge, never adopted quietly.

**KV cache stays at full 16-bit precision** (BF16, or FP16 where the runtime uses that) by default (owner, 2026-10-03). An FP8 or otherwise compressed KV cache is cheating and is never a default or headline. Use one only when a 16-bit cache is not available for that model or when the owner explicitly says so. If something specifically should not be BF16, raise it with the owner instead of working around it.

### 3. Keep the machine safe (2026-09-13, clarified 2026-09-14 and 2026-10-03)

- **Power settings are off limits.** Never change ASPM, PCIe power management, CPU governors, GPU clocks or power limits, or any other power setting, including changing one back as cleanup.
- **No automatic reboot or driver reset.** A reboot always needs the owner's explicit authorization. Follow the evidence-first recovery sequence in `docs/local-ops.md` (includes historical four-card recovery). Never clear a device coredump before copying it out.
- **Host memory, swap and page-cache settings change only with the owner's approval**, recorded in `CURRENT.md`. No swap toggles, cache drops or host-controlled benchmark wrappers. Owner-approved settings are under [Host Facts](#host-facts).
- **No restart loops.** Nothing restarts or retries a failed server automatically, and a failed client request never cycles a server. A preregistered campaign runner may start and stop the servers its stages need, each exactly once.
- **A controlled reload inside authorized work does not need an approval pause** (2026-09-14). Explain it in plain words, distinguish it from restarting the computer, and continue optimizing afterwards.
- **One fault does not end the session** (owner, 2026-10-03). On the first `Fault response`, CAT error, engine reset, timed-out job or coredump line: stop new launches, save evidence, never retry in a loop. Then recover without reboot: run one bounded health probe (`docs/local-ops.md`; on the six-card host `scripts/check-qwen36-xpu-xccl-health.sh`). If it passes and kernel log stays clean, carry on and note the fault in `CURRENT.md` without asking first. No one-experiment-per-boot rule exists.
- **Software faults are fixed, not waited out** (owner, 2026-10-17). A fault our own software caused (a kill, hang, bad input, wrong launch) does not stop work even on the second or later occurrence on the boot: save evidence, find and fix the cause (while unknown, add what the next occurrence needs to pin it and change one suspect at a time), run the bounded health probe, and carry on. Tell the owner a reboot is needed only when the card itself is faulty beyond our fix: health probe fails, or card stays wedged, missing, or faulting on the probe's own small work.
- **Stop GPU jobs gracefully.** Hard-killing a busy GPU process (cgroup kill, `docker rm -f`, watchdog group kill) logs fault lines by itself on this driver; it is the last resort and is handled as a fault above.
- **Never give a container a memory limit below what the job touches while also allowing it swap.** Launchers use `--memory-swap` equal to `--memory`; too-low caps cause memory pressure rather than safety.
- **One kernel, driver or firmware change per boot,** each measured before the next (`scripts/fp8-start-cycle-soak.sh` on the six-card host). Symptoms, counts and checks: `docs/host-stability-and-fault-diagnosis.md`.
- Historical recipes are preserved as evidence, not as current operating instructions.

### 4. Never stop optimizing; report in plain words (2026-10-03, strengthened 2026-10-04)

- **When the task is optimizing, keep optimizing until the owner says stop.** Never stop, pause or offer to stop because a result looks maxed out: "at its limit" only means the levers tried so far are used up and the job is to find new ones. Never list "stop here" as an option or ask whether to continue.
- **A lever can be closed. A lane is never finished.** When a lever is spent, say so in a line and move to the next. If the narrow number stops moving, widen the target rather than stopping: more concurrent users, faster prefill, longer context, lower memory, faster start, better stability, another kernel or runtime path, or another model in scope.
- **Carry on without being asked.** After a batch is done and reported, start the next lever in the same turn. Pause only for an owner's decision (reboot, publishing, quality judgement): say exactly what is needed and keep working on everything that does not depend on the answer.
- **Reports to the owner use plain, everyday words: simple and direct.** Say what happened, then what you are doing next. Details, commands and experiment IDs go in lane notes, and `CURRENT.md` is written the same way.
- **Stay on the goal; do not rabbit-hole.** Before starting a lever, ask what it can be worth. A change that can only move a result by a percent or two is closed quickly or skipped for a bigger lever—never a reason to stop.

### 5. Build our own model-specific runtimes for Intel Xe (2026-10-10)

- Long-running objective: our own inference runtimes, one per model family, for Intel XPU/Xe and mainly the B70. Our own project: other projects (Strata, llama.cpp, vLLM, SGLang, etc.) are read for ideas and credited, never used as the base of our code. Intel platform libraries are ordinary dependencies.
- Weights come from the official publisher, Unsloth or Intel (owner, 2026-10-11: "i now trust Intel and I trust unsloth; I also trust the original author"). Any other source needs written justification and the owner's approval before download. Quantizations we produce from an official release are our own work.
- Current certified lanes keep running and publishing; our runtime earns its place stage by stage against them. Full text and plan: `docs/own-xpu-runtime-objective.md`.

## First Read

Read these in order before changing runtime behavior:

1. `CURRENT.md`
2. Playbook: `playbook/PATTERNS.md`, `playbook/ANTI-PATTERNS.md`, and active `playbook/hardware/intel-bmg-g31.md` (Arc Pro B70)
3. Active lane's handoff, notes and `DO-NOT-REPEAT.md` (linked from `CURRENT.md`)
4. `README.md`
5. `docs/current-reproducibility-map.md`
6. `docs/model-optimization-guide.md`
7. `docs/model-effort-index.md`
8. `docs/host-stability-and-fault-diagnosis.md`
9. `docs/local-ops.md`
10. `docs/localmaxxing.md`
11. A model packet, e.g. `results/gemma4-26b-a4b-q8-b70/` (`HANDOFF.md`, `README.md`, `reproduce.md`)

`AGENT_HANDOFF.md` is only a pointer to this list. Model weights, secrets and the full raw `/mnt/fast-ai/bench-results` tree are not in GitHub; the repo includes the scripts, patches, summarized results, payloads and notes needed to rebuild or review work.

Folder conventions:
- `playbook/` — curated model/hardware-agnostic KB (`PATTERNS.md`, `ANTI-PATTERNS.md`, `hardware/<arch>.md`); merge in place, never append wave logs.
- `notes/` — chronological experiment notes, including negatives.
- `patches/` — patch snapshots and source deltas.
- `data/` — trackable structured run summaries, payloads, responses and logs.
- `results/` — promoted or summarized model result packets.
- `scripts/` — reusable harnesses and submission helpers.
- `model-intake/` — revision-pinned candidates, external-store planning and discovery-to-validation queue.
- `experiments/` — active research lanes that are not production recipes.
- `repro/` — runnable promoted reproduction recipes.
- `packages/` — user-facing package manifests the site is built from.
- `audits/` — weekly efficiency audit and triage (`audits/efficiency/TRIAGE-2026-10-03.md`).
- `community/` — outside contributions at any evidence level. Stays here until reproduced on B70: never move unverified work into `results/` or `repro/`, nor record a contributor's claim as a lab measurement.

## Live State Authority

`CURRENT.md` is the sole cross-repository authority for what is loaded on each host's cards (normally nothing), the active optimization lane, protected work and immediate next actions; evidence lives in the linked lane handoff and result packet.

Never infer live state from a deployable recipe, old handoff, service unit, historical note or result packet. Verify git status, relevant processes and the actual endpoint before operational changes. Preserve paths marked active or protected in `CURRENT.md`; never disturb shared runtime trees or GPU work merely because another lane has a runnable recipe.

Update `CURRENT.md` in the same commit whenever ground truth changes. Entries waiting on the owner carry their date and are updated once work moves past them.

## Source of Truth and Attribution

This repository is the source of truth for the lab's recipes, patches, measurements and optimization history. External repositories are research inputs or provenance records, never the primary guide for a lab lane.

- Ingest useful external knowledge as a pinned patch, focused note, runnable recipe or result packet with local evidence.
- Credit an external author at the exact point a concrete original patch or technique is adopted: name the delta, pin its identity and record the measured effect on our lane. Do not give broad provenance for material that repackages work already present here.
- Keep intake snapshots and unverified reports under `community/`; never put them on the landing page as recommended paths or imply authority for lab-developed lanes.
- Never use a lab measurement to confirm an outside claim unless model, checkpoint, quantization, runtime, patch set, GPU topology, metric and quality gate all match. A similar speed on a different lane is not confirmation.
- Public pages link lab rows to `results/`, `repro/`, `experiments/`, `patches/` or `data/` in this repo, linking externally only where needed to credit a specific contribution.

For outside patches, recipes, results, model leads or PRs, use `$review-model-contribution` (intake, safe review, matched validation, boost calculation, guide/package updates, durable credit without changing evidence boundaries).

For packages, public guides, deployment variants, featured benchmarks or context-performance graphs, use `$publish-model-package`: closed in-repo dependencies, exactly scoped measurements, honest pending states, live-site verification, and never extrapolate/interpolate curves or invent unmeasured context points.

Publicly reproducible recipes follow `docs/recipe-publication-standard.md` with a validated `publication-manifest.json` and pass local and remote modes of `tools/validate-recipe-publication.py`. A local image, host binary or hand-kept hash list is not publication; mark `published` only after every release asset is downloaded from its public URL and re-hashed.

## Quality Rules: No Cheating (Summary)

- Never promote a speed or context result unless quality is labeled and tested (exact-token, semantic, arithmetic, or task gate).
- **Full 16-bit KV cache** (BF16/FP16) by default; compressed KV (FP8/TurboQuant) is never a headline unless explicitly requested.
- Speculative/MTP tokens must be verified by the unchanged target model. Never warm caches, cherry-pick prompts, or extrapolate unmeasured context points.
- Detailed realistic-suite final gate, LocalMaxxing attestation, neural.download plain-language rules, and ML Bottleneck bridge rules live verbatim in [`docs/AGENTS-historical-rules.md`](docs/AGENTS-historical-rules.md).

## Working Rules

### Playbook Knowledge Base Policy (Mandatory)

- **Pre-work & Scout gate:** Every new session, new model lane, and Design Scout MUST read `playbook/PATTERNS.md`, `playbook/ANTI-PATTERNS.md`, and the active `playbook/hardware/<arch>.md` before proposing work. Do NOT re-propose a closed anti-pattern unless its explicit `Re-open when:` hardware, compiler, or workload trigger is met.
- **Keep layers decoupled:** `PATTERNS.md` and `ANTI-PATTERNS.md` stay hardware- and model-agnostic (principles, mechanisms, bottleneck classes); silicon numbers and compiler ceilings live exclusively in `playbook/hardware/<arch>.md`.
- **Wave close-out curation:** Every wave close-out (receipt turn) MUST evaluate whether the wave produced a generalizable win, dead-end, audit trap, or changed hardware/compiler ceiling. If yes, merge/refine the relevant `playbook/` file in place (never append chronological logs). If no, explicitly justify skipping.
- **Mandatory receipt stamp:** Every wave's `CURRENT.md` entry and receipt MUST include a `playbook: updated(<files>)` or `playbook: no-change(<reason>)` stamp alongside `models:`.

### Intel Xe Kernel Blueprint

- Spec-first kernel plan: [`docs/intel-xe-kernel-blueprint.md`](docs/intel-xe-kernel-blueprint.md) — Tier A header-only (`>= 99%` peak per workload bucket), incremental G0–G4 graduation (`stable` requires `>= 2` real consumers).
- Shared bijective layout registry: `arcane/include/kernels/registry/xetile16_v0.hpp` (`@status: stable` after Pilot #2).
- Static/ISA/spill gates: `arcane/tests/arcane_kernel_gate.py` (`env-check --strict-allowlist`, `g0-validate`, `isa-diff`, `spill-check`).

### Rolling Upstream And Optimization Overlay Policy

Old Docker/nightly upstream-image overlay policy (still applies to Docker lanes such as Qwen3.8 27B FP8 and MiniMax-H3) is archived verbatim in [`docs/AGENTS-historical-rules.md`](docs/AGENTS-historical-rules.md).

### Main-Only Git Policy

Work directly on `main` only. Never create or maintain feature, experiment, promotion, temporary, maintenance or agent branches or secondary worktrees. Preserve alternate implementations and recovery points as focused commits, patches, bundles, configs, notes, tags and result artifacts. Pull `main` before starting and push focused verified commits back to `main` rather than accumulating unpublished side histories. The only branches that exist are outside contributors' pull requests.

Both hosts push to the same `main`. Before rebasing onto incoming commits, check `git diff --stat` for unexpected deletions or emptied files (one host commit once zeroed 302 files).

- Commit regularly with focused commits and explicit paths; never use broad `git add -A` in a mixed experiment tree.
- Record commands, logs, result paths, patches and caveats. Put scripts and patches in GitHub whenever needed to reproduce a result.
- Preserve experiment patches and results, including failed patches, so future agents do not rediscover dead ends. Promote successful patches only after verification while keeping the experiment record linked.
- On campaign or lever close, write an evidence-linked closeout via `experiments/CLOSEOUT-TEMPLATE.md` linked from the lane README/handoff or negative index: question/identity, outcome, mechanisms, failures/uncertainty, retained evidence/patches, revisit conditions. Use a `closeout`/`closure` filename or template marker for CI; frozen closeouts keep original bytes.
- Keep generated caches out of Git. Hygiene CI flags new/changed files >= 1 MiB for retention review: record why needed and how to restore; size or duplication alone never justifies discarding evidence. Archive consolidation verifies every member's original bytes and updates consumers before removing originals.
- Check the lane's `DO-NOT-REPEAT.md` before opening an experiment arm, and add a row when an arm closes.
- A `package.json` dependency and the file it points at land in the same commit, or CI fails that commit.
- Never call a concurrency level, compressed-KV mode or offload path production-ready until its documented blockers are cleared.
- When a verified realistic-suite run breaks a real LocalMaxxing record for a matching 1/2/3/4 GPU configuration, submit it with model, quantization, GPU count, mode, run identity, throughput, correctness status, prompt/output hashes and supporting artifact links. Never submit warmed/history, synthetic-only or lower-precision side-lane results as the Q8/INT8 headline. If the owner runs the publish steps themselves, do not run the same external step in parallel.

### Diagnosis And Campaign Speed Rules (2026-09-02)

Binding on every lane and both hosts (from the Qwen3.8 FP8 R64–R146 defect settled by census + chained campaign):

1. **Census before bisection.** When greedy output flips with batch shape, prompt length or concurrency, run every production GEMM shape through the one-card kernel invariance/determinism sweep first (`experiments/qwen38-27b-b70/scripts/qwen38-fp8-kernel-batch-invariance-census.py` and `qwen38-fp8-kernel-determinism-sweep.py`; adapt shapes per model). No server launch for localization until every kernel is cleared or blamed. Token-stream bisection on a fixed prompt pair is a one-coin detector and closed as a method.
2. **An oracle is bound to a kernel identity.** Gate a row-invariant or re-ordered kernel against a same-image oracle regenerated on that kernel, never against an oracle from prior arithmetic; frozen oracles are localization tools only.
3. **No speed verdict from fewer than two fresh servers,** and speed is never a gate on an identity experiment, only recorded. Control-vs-control drift here is ~3% back-to-back and up to 10% across a session.
4. **Preregister the whole campaign, run it as one unattended runner.** The runner owns preflight, every server stage, comparisons, health postflights and abort rules; the human reviews once at the end. One server per preregistration with a human round trip between is not the default.
5. **Fast-fail GPU faults.** Poll the kernel journal during server startup and abort on the first `Fault response`, CAT error, engine reset or coredump line rather than waiting for health timeout. Filter specific signatures; generic `hang` matches unrelated lines.
6. **Stop searching when a candidate passes its gate.** First arm meeting its preregistered operator gate goes to the endpoint the same day; the endpoint result, not further geometry sweeps, decides next steps.
7. **Delegate read-only work while GPUs are busy.** Recipe audits, preregistration drafting and result summarization run in parallel via `codex exec --sandbox read-only` or a subagent; they never wait on a GPU.
8. **One lane per host at a time.** GPU faults and reboots from one lane cost the other lane its boot. Before GPU work, check what else runs on that host and what `CURRENT.md` marks active there.

### Process Hygiene

- **Long GPU jobs run in their own systemd user unit** (`systemd-run --user`), not in an agent shell: the harness kills long jobs.
- **Kill by pid, never by pattern.** Capture pid with `$!` at launch, or search separately and kill printed pids in the next command. `pgrep -f`/`pkill -f` matches the calling shell's own command line if a path/script name appears in it (exit 144 = killed yourself; happened 3x on 2026-09-05).
- A queued wrapper past its wait loop has already spawned its campaign; killing the wrapper does not stop the child. Check for the child first.
- Never put `cut`, `head` or another block-buffered stage in a Monitor pipeline (a verdict sat unseen for an hour behind `cut`, R211).
- Profiling is never the first stage of a campaign and never a speed measurement. On the six-card host a profiler window is ~8 steps, not 30 (`experiments/qwen38-27b-b70/notes/2026-10-03-fp8-comm5-attempt1-guard-kill.md`).
- Container-written caches and state directories are owned by root; a user-level `rm -rf` fails silently per file.

## Host Facts

Check `hostname`, `b70 doctor` and the runtime device list before choosing a recipe. Older notes call `steve-TURIND8-2L2T` the two-card host and `steve-b70s` the four-card host; on `steve-b70s` use single-card recipes with one rank. Old SC117 LAN, LTX splits and four-card probes assume the former layout.

| | Six-card host | Single-card host |
| --- | --- | --- |
| Hostname | `steve-TURIND8-2L2T` | `steve-b70s` |
| Cards | six B70 since November 2026 (`0000:03`, `23`, `43`, `83`, `a3`, `e3:00.0`); two before (`03`, `e3`) | one 32 GiB B70 at `0000:43:00.0` on December 24, 2026 |
| Host memory | 15 GiB, ECC, error counters work. Card memory must never spill into it: one SYCL context per card, check free card memory before loading (`experiments/own-xpu-runtime/notes/2026-11-09-dsv41-device-load-host-memory.md`) | 128 GiB, **no ECC**, one module has a bad chip (see the stability guide) |
| Sudo password file | `/home/steve/SUDO_PASSWORD.txt` | `/home/steve/SUDOPASSWORD.txt` (as `docs/local-ops.md` records it; check which exists) |
| Active lanes | Inkling-2-Mini one-card engine (`experiments/own-xpu-runtime/inkling2`, cards 0-5, since 2026-11-22; the DeepSeek V4.1 LAN server is paused for it), DeepSeek V4.1 own engine (six cards), Qwen3.8 27B FP8, MiniMax-H3 | Single-card Arcane checks. Earlier LTX 2.5 and Flash-Next work is historical. |

On the 15 GiB `steve-TURIND8-2L2T` host, one host-memory-heavy job runs at a time (never beside a build container), and MiniMax-H3 GPU work goes only through `experiments/minimax-h3-b70/scripts/smoke_h3.sh` (its memory watchdog is not optional). Owner-approved sysctl/apt/kernel settings and `steve-b70s` workarounds are in [`docs/AGENTS-historical-rules.md`](docs/AGENTS-historical-rules.md) (`steve-b70s` also in `docs/host-stability-and-fault-diagnosis.md`).

## Lane Decisions And Historical Technical Notes

- **Quantized releases are separate models:** hold each quant (e.g. UD-IQ4_XS, UD-IQ3_XXS) to strict lossless/bit-exact parity against its own weights.
- **All active optimization lanes are lossless by default** unless the owner explicitly approves a lossy default.
- Historical lane decisions (SC117 Oct 25 notes, MiniMax-H3 pruned BF16 approval, Qwen 27B FP8 DFlash exclusion, and Qwen3.8 vLLM Dynamo notes) are preserved verbatim in [`docs/AGENTS-historical-rules.md`](docs/AGENTS-historical-rules.md).

## Publication Checklist

- Publication surface in order: `experiments/.../data/*-result.json` + note, `repro/.../README.md`, `publication-manifest.json` chain entry (refresh sha256 after editing evidence), `packages/.../package.json` (commands exactly benchmark/health/launch/preflight/stop; `dependencies` git-tracked), sync `packages/catalog.json` (embed + keep `manifest`), `python3 tools/build-model-pages.py`, `python3 tools/validate-repro-guides.py`, top `README.md`, `CURRENT.md`. LocalMaxxing: queue JSON in `data/`, `--server-dry-run`, then submit; record `data/localmaxxing-responses/` and `results/localmaxxing-submissions.md`.
- Before pushing published surfaces, run `python3 tools/check-doc-links.py` (repo-relative Markdown links) and `python3 tools/check-manifest-paths.py` (repo-relative paths in `families/*.json`, `packages/*/package.json`, `packages/catalog.json` — JSON evidence lists and `dependencies` are how readers reach supporting files, so stale entries are broken claims). Both take seconds.
- Run `python3 tools/check-pinned-hashes.py` after editing `tools/` or `scripts/` a packet might pin: unexercised SHA256 pins can silently go unrunnable. Keep raw check failures visible; historical drift is not license to replace frozen pins — use `--historical-manifest audits/repository-cleanup/2026-10-10/pin-audit.json` (see the [October 10 pin audit archive](docs/AGENTS-historical-rules.md)).
- When rewriting a JSON manifest programmatically, dump with `ensure_ascii=False` (default `json.dumps` escaped 55 non-ASCII labels in one commit on 2026-09-08; content was fine, diff was not).
- CI is `.github/workflows/guides.yml`. Before pushing a package, guide, model page or pinned evidence change, run each of its `run:` lines locally.

## Local Secrets

Never print, paste or commit local credentials. Hugging Face download token lives outside the repo at:

```text
/home/steve/.config/huggingface/token
```

Scripts needing faster HF downloads read it into `HF_TOKEN` locally (covered by repo/global Git ignores).

LocalMaxxing guidance is in `docs/localmaxxing.md`; its key lives outside Git at `/home/steve/.config/localmaxxing/api_key` or as `LMX_API_KEY`. Never print or commit it.

The local sudo password file lives outside the repo with a host-specific name (see [Host Facts](#host-facts)); guidance in `docs/local-ops.md`. Use only for local driver/runtime/recovery tasks truly requiring sudo, passed via `sudo -S` on stdin. Never print or commit the password or a copy.

## Cross-Agent Delegation

When Claude/OpenCode orchestrates, delegate concrete research, audit, patch and validation tasks to Codex/GPT via CLI (GPT tokens are less constrained here; Claude/OpenCode manage/review). Decisions and GPU actions stay with the orchestrating agent.

Useful forms (repository is `/home/steve/b70-optimization-lab`):

```bash
codex exec --sandbox read-only -C /home/steve/b70-optimization-lab "audit the FP8 package docs and list stale numbers"
codex exec --sandbox workspace-write -C /home/steve/b70-optimization-lab "edit ONLY <files>; do not commit; do not run docker or GPU commands"
codex review -C /home/steve/b70-optimization-lab
codex resume --last
```

Give a delegated agent only its allowed files, tell it not to commit or run GPU/docker/systemd commands, and verify reports before relying on them. Use subagents for parallel source audits, independent risky-change reviews, log/result classification and research synthesis; the main agent still owns final edits, verification and safety around active experiment processes.

Use repository-local skills under `.agents/skills/`: `$review-model-contribution` (outside patches, recipes, results, PRs) and `$publish-model-package` (packages, public guides, featured benchmarks).
