# Windows long-path archive plan (issue #604, Phase 1)

Status: **proposal only — Phase 1 moves zero files.**
GitHub issue: [#604 — Windows checkout still fails on deeply nested historical archive paths](https://github.com/steveseguin/b70-optimization-lab/issues/604).

Phase 1 delivers the read-only audit CLI, unit tests, and a dry-run migration
manifest. Moving the 6,682 long historical archive files is **Phase 2** and
requires review of this plan first. No `core.longpaths`, `LongPathsEnabled`,
registry, or Windows setting change is part of the proposal.

## 1. Live inventory on HEAD `769bcbaa6d`

Measured with `git ls-files -z` on commit `769bcbaa6dfe4ede8ca5f9fec21a4d4b774fa45d`
using the default GitHub Actions runner checkout root
`D:\a\b70-optimization-lab\b70-optimization-lab` (length 46) and limit `260`.

The counts below are the historical Phase 1 inventory. Subsequent audits count UTF-16 units rather than Python code points, which can differ for non-BMP characters.

A Windows absolute path for a tracked repo-relative path `rel` is computed as
`win_root.rstrip("\\/") + "\\" + rel.replace("/", "\\")`. A path is counted as
over limit when its Windows absolute length in UTF-16 code units is **>= 260** (Windows `MAX_PATH`
allows 259 usable characters plus the NUL terminator), matching the issue's
`ABSOLUTE_260_PLUS` metric. This is a static path-length count, not an observed
per-file checkout error count.

| Metric | Value |
| --- | --- |
| `total_tracked` | 264,858 |
| `colon_paths` (tracked paths containing `:`) | 0 |
| `absolute_260_plus` (Windows abs path length >= 260) | 6,682 |
| `live_build_input` over-limit (outside `archive/`) | 0 |
| `historical_archive` over-limit (under `archive/`) | 6,682 |
| Non-`archive/` tracked files | 76,693 (all below 260; longest is 247 chars under `experiments/`) |
| `archive/` tracked files | 188,165 (6,682 over limit = 3.55% of archive files) |
| `longest_path` length (Windows absolute) | 462 chars (415-char repo-relative path) |
| `archive_refs` in live scan scope | 0 |

`longest_path` (415 chars relative, 462 chars absolute):

```text
archive/own-xpu-runtime-legacy/stage2/packet178-onecard-portable/one-card/native-portable/experiments/own-xpu-runtime/stage2/packet165-warm-prefill/one-card/native-source/repo/experiments/own-xpu-runtime/stage2/packet58aj-onecard-resident/frozen-inputs/repo/experiments/own-xpu-runtime/stage2/packet58j-onecard-port/build/checked/experiments/own-xpu-runtime/stage2/packet58j-onecard-port/request_state_inventory.hpp
```

### Breakdown by top-level directory

Every one of the 6,682 over-limit paths sits under
`archive/own-xpu-runtime-legacy` (nested copies of `experiments/own-xpu-runtime`
trees inside archived build/staging packets). All 36 non-`archive` top-level
buckets have `absolute_260_plus = 0` and `colon_paths = 0`:

| Top-level bucket | Tracked files | Over-limit (>= 260) | Colon paths |
| --- | ---: | ---: | ---: |
| `archive` | 188,165 | 6,682 | 0 |
| `experiments` (live) | 55,857 | 0 | 0 |
| `data` | 14,794 | 0 | 0 |
| `patches` | 1,337 | 0 | 0 |
| `notes` | 989 | 0 | 0 |
| `arcane` | 765 | 0 | 0 |
| `repro` | 827 | 0 | 0 |
| `scripts` | 410 | 0 | 0 |
| `tools` | 241 | 0 | 0 |
| `docs` | 221 | 0 | 0 |
| `results` | 210 | 0 | 0 |
| `.github` | 14 | 0 | 0 |
| `README.md` / all other root files (grouped as `(root)`) | 29 | 0 | 0 |
| Remaining 24 top-level directories (all individually `0` over-limit) | 999 | 0 | 0 |
| **Total** | **264,858** | **6,682** | **0** |

(The full per-bucket table with all 37 buckets is in the JSON report produced by
`--json-out`; the non-zero live buckets above cover 96%+ of non-archive files and
every other bucket has 0 over-limit paths.)

Distribution of the 6,682 over-limit Windows absolute lengths:

- 260–299 chars: 4,400 paths
- 300–349 chars: 1,366 paths
- 350+ chars: 916 paths (maximum 462)

### Classification rule

- `historical_archive`: `rel == "archive"` or `rel.startswith("archive/")`.
  These are immutable historical snapshots (archived build trees, frozen input
  copies, captured packets), not live engine/build inputs.
- `live_build_input`: everything outside `archive/`. Any over-limit file here
  is a live checkout blocker that `--check-live-only` fails on immediately.

## 2. Live cross-references to over-limit archive paths

`archive_refs` in the live build-script / CI / docs / tools scan scope:
**0 references found.**

Scan scope: tracked files under `arcane/scripts/`, `scripts/`, `.github/`,
`docs/`, `tools/`, plus `README.md`. Three Phase 1 self-referential files are
excluded so the audit tool, its tests, and this plan do not flag their own
quoted example paths:
`tools/audit_windows_long_paths.py`,
`tools/test_audit_windows_long_paths.py`, and this document.

What counts as a reference (checked in one pass per line containing `archive/`
or `archive\`, normalizing backslashes to `/`):

1. An exact literal match to one of the 6,682 over-limit `archive/` file paths
   (`match_type: "path"`); or
2. The **immediate parent directory** of at least one over-limit archive file
   (there are 1,249 such directories), matched either alone or as a prefix of a
   longer path (`match_type: "parent_dir"`).

Broad lane roots such as `archive/own-xpu-runtime-legacy` are intentionally
**not** treated as a parent-directory match: those directories also contain
thousands of short, non-over-limit files, and live scripts legitimately name the
lane root without touching the deep leaf paths (for example in
`.github/workflows/own-engine-cpu.yml` path filters and
`arcane/scripts/build.sh` comments).

As an extra Phase 2 cross-check, a one-off scan of non-archive tracked Markdown,
JSON, Python, shell, YAML, text, and TOML files outside the live scan scope also
found **0** literal exact-path references to any of the 6,682 over-limit paths.
Moving only those 6,682 leaf files (leaving short siblings and parent directory
trees in place where non-over-limit siblings exist) therefore does not break
live build scripts, CI filters, or doc links to those leaf paths.

## 3. Shallow layout design (Phase 2 manifest-backed migration)

### Target layout

Each of the 6,682 over-limit `archive/` files maps to:

```text
archive/r/<hash12>/<basename_truncated_with_ext>
```

- `<hash12>` = first 12 lowercase hex characters of the SHA-256 of the **full
  original repo-relative path** (UTF-8). Hashing the original path — not the
  blob SHA — guarantees two distinct original locations with identical content
  or identical basenames land in different `archive/r/<hash12>/` buckets.
- `<basename_truncated_with_ext>`: original basename with Windows-invalid
  characters replaced by `_`, Windows reserved stems (`CON`, `NUL`, `COM1`, …)
  escaped with an `_` before the first extension, trailing dots/spaces stripped,
  and the stem rechecked after truncation so the full Windows absolute path is **<= 180 UTF-16 code units**
  while keeping the file extension (`.hpp`, `.json`, `.gz`, etc.). A rare
  12-hex hash-prefix collision is resolved deterministically by extending the
  hex prefix by 4 chars (in sorted `old_path` order).
  The dry run also reserves every existing `archive/r/` bucket in the pinned
  source tree (including retained files, directories inferred from descendants,
  symlinks and submodule gitlinks), case-insensitively. A blocked bucket uses
  a longer digest; a blocked parent or exhaustion fails the plan rather than
  proposing an overwrite. This is a preventative check, not a claim of
  occupied targets in the historical inventory.
- Only over-limit `archive/` files move. Short archive files stay at their
  original paths, so existing broad `archive/...` references and non-long
  archive contents keep working unchanged.

### Dry-run verification on this inventory

Generated with `git ls-tree -r -z HEAD` for exact git blob SHAs and
`git cat-file --batch-check` for byte sizes:

- Entries: **6,682** (every over-limit `archive/` path).
- Target collisions (exact): **0**. Case-insensitive collisions (Windows NTFS):
  **0**.
- Max proposed Windows absolute length: **180 chars** (limit 180, comfortably
  below 260 at the normal 46-char checkout root). Proposed paths only touch
  3 directory levels / 4 total path segments (`archive/r/<12hex>/file`), with
  6,682 distinct buckets.
- Blob identity: moving a file with unchanged bytes preserves its git blob SHA
  (git blobs hash content, not path). No file is rewritten.
- **Symlinks (`120000`) in the move set:** **834** of the 6,682 over-limit
  entries are git symlinks (`5,848` regular `100644` files + `834` `120000`
  symlinks: `586` absolute + **`248` relative**). Moving a relative symlink from
  depth ~18 to `archive/r/<hash12>/...` preserves its git blob SHA (the target
  string bytes) **but breaks its relative resolution target on disk**. Phase 2
  MUST preserve `mode` (`100644` vs `120000`) in `archive/MANIFEST.json` and
  explicitly decide whether to (a) rewrite relative symlink targets to resolved
  repo paths (preferred if link dereferencing matters, recording the original
  target in the manifest) or (b) keep original target bytes verbatim and treat
  `archive/r/` entries as opaque historical snapshots accessed via
  `pinned_url` / `git show <pre_migration_commit>:<old_path>`.

### `archive/MANIFEST.json` (Phase 2 committed artifact)

Phase 2 commits a manifest at `archive/MANIFEST.json` (its own Windows path at
the default root is 68 chars, well under every limit) containing one record
per migrated file:

| Field | Meaning |
| --- | --- |
| `old_path` | Exact original repo-relative path (`archive/...`) |
| `new_path` | New repo-relative path (`archive/r/<hash12>/<basename>`) |
| `mode` | Exact git tree mode (`100644` regular file or `120000` symlink) |
| `blob_sha` | 40-hex git blob object ID from pre-migration `git ls-tree -r HEAD` |
| `size` | Exact byte size of the blob |
| `pinned_url` | `https://github.com/steveseguin/b70-optimization-lab/blob/<pre_migration_commit>/<url-encoded old_path>` |

Why old links and history are not erased:

- Phase 2 is an ordinary commit on top of `main`, **not** a history rewrite.
  Every previously published `blob/<old_commit>/<old_path>` URL on GitHub and
  every git commit SHA keeps resolving to the exact historical bytes forever.
- `archive/MANIFEST.json` gives a machine-readable forward lookup from any old
  path to its new location, original blob SHA, size, and pinned pre-migration
  URL. A small Phase 2 helper (or `git log --follow --find-renames`) can resolve
  old paths locally.

### Reproducing the Phase 1 report and dry-run manifest

When `--plan-manifest-out` is requested, both the manifest and any accompanying
JSON audit use a single committed HEAD tree captured at command start, identified
by the same commit hash. Paths, existing destinations, blob IDs, sizes, and
literal live references are read from that tree; local edits, staged changes,
and sparse checkout omissions do not change the snapshot. References are
scanned from regular committed files (symlinks are not dereferenced); unreadable
required Git blobs fail the audit instead of counting as zero references.
The report identifies this scope as `source: commit_tree`. Without a manifest,
the ordinary checkout audit retains the index inventory and working-tree
reference scan (`source: index_and_worktree`); its HEAD hash is context only.
In particular, the standalone `--check-live-only` CI gate still checks staged
paths, whereas a combined manifest and live-only check evaluates the pinned tree.


Both output paths below point outside the repo (or any untracked scratch path)
so the worktree stays clean:

```bash
python3 -B tools/audit_windows_long_paths.py \
  --check-live-only \
  --json-out /tmp/windows-long-path-audit.json \
  --plan-manifest-out /tmp/archive-shallow-plan.json
```

`--check-live-only` exits `0` on HEAD `769bcbaa6d`. It exits non-zero if any
tracked file outside `archive/` has Windows absolute length `>= --limit` or if
any tracked file (including under `archive/`) contains `:`.

## 4. Interim Arcane-only Windows route (until Phase 2 lands and is verified)

Plain Windows checkouts still fail today on default settings. Until Phase 2 is
merged and proven with a full native checkout, Windows users must keep using the
interim routes already documented in
[windows-port-and-validation-plan.md — 1. Get the Windows build sources](windows-port-and-validation-plan.md#1-get-the-windows-build-sources):

- **Targeted Arcane-only export** with `git clone --bare --depth 1 --filter=blob:none`
  followed by `git --git-dir=arcane-source.git archive --prefix=arcane/ ... main:arcane`
  and `Expand-Archive`, plus the optional `cli` and two doc exports for host checks; or
- **Sparse working copy** (`git sparse-checkout set arcane cli docs tools`) for
  contributions, which intentionally omits `archive/` and all other unselected
  directories.

Do not treat a passing Arcane-only export or sparse checkout as proof of a full
repository checkout, and do not shorten `--win-root` or enable long-path settings
as a substitute for Phase 2 acceptance.

## 5. Review checklist before approving Phase 2

- [ ] Review `docs/windows-long-path-archive-plan.md` and confirm moving only
  over-limit `archive/` files to `archive/r/<hash12>/...` is acceptable (it
  flattens deep historical directory structure on disk while preserving exact
  bytes, git blob SHAs, `archive/MANIFEST.json` provenance, and git history).
- [ ] Confirm 0 `live_build_input` over-limit files and 0 `colon_paths` on current
  `main` (re-run `tools/audit_windows_long_paths.py --check-live-only` on the
  Phase 2 base commit, since file counts drift).
- [ ] Re-generate the dry-run plan on the exact Phase 2 base commit and review
  summary counts (`file_count` == over-limit archive count, `collisions == 0`,
  `case_insensitive_collisions == 0`, max proposed Windows abs length `<= 180`).
- [ ] Decide how to handle Phase 2 execution on hosts with limited RAM/disk:
  `git mv` per mapped pair (batched), never rewriting file bytes, never touching
  non-over-limit archive paths, and never amending existing commits.
- [ ] Confirm no frozen verifier or manifest hash pins a *path* that moves:
  `blob_sha` values do not change on a pure move, but path-based allow-lists
  (`packages/`, `families/`, `tools/check-manifest-paths.py`,
  `tools/check-pinned-hashes.py`) must be re-checked after migration.

## 6. Phase 2 verification steps (acceptance gates)

Run all of these on the Phase 2 commit; do not enable `core.longpaths` or
`LongPathsEnabled` for the checkout test.

1. **Plain fresh native Windows checkout at default runner root** (same method
   as issue #604's failing run):
   - Fresh NTFS folder `D:\a\b70-optimization-lab\b70-optimization-lab` (or run
     on a `windows-latest` GitHub Actions runner at its default workspace root).
   - Verify `git config --get core.longpaths` is unset/`false` and registry
     `HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem\LongPathsEnabled` is `0`
     (default); change neither.
   - Run the exact default `git init`, shallow partial fetch, and
     `git checkout --detach FETCH_HEAD` sequence from #604.
   - Require exit code `0` (no `Filename too long`, no exit 128), clean
     `git status --short`, and re-run the inventory script on the checked-out
     tree (`git ls-files -z`) to confirm `absolute_260_plus == 0` (or only
     explicitly documented residual archive paths if any were intentionally
     left, with target `0` for full default-root success) and `colon_paths == 0`.

2. **Content, blob SHA, and manifest parity (Linux and Windows)**:
   - Compare `git ls-tree -r HEAD` blob SHAs for the moved set before and after:
     each `new_path` blob SHA must equal its recorded `blob_sha`, and byte size
     on disk must equal `size`.
   - Check `archive/MANIFEST.json` has exactly one entry per moved path, zero
     duplicate `old_path` or `new_path` values (case-sensitive and
     case-insensitive), and every `pinned_url` points at the pre-migration
     commit (spot-check HTTP 200 on several raw/blob URLs).
   - Run `git fsck` and verify total tracked file count is unchanged by the
     moves (`264,858` plus/minus intentional unrelated commits, plus
     `archive/MANIFEST.json` and helper files if added).

3. **Linux archive reproducibility and lab integrity checks**:
   - From repo root on Linux:
     `python3 -B tools/audit_windows_long_paths.py --check-live-only` (exit 0).
   - Run `python3 tools/check-doc-links.py`,
     `python3 tools/check-manifest-paths.py`, and
     `python3 tools/check-pinned-hashes.py` (compare against the historical pin
     baseline; pure moves do not change file SHA-256 content hashes).
   - Re-run any archived test/benchmark replay packet that originally read files
     from one of the 1,249 source directories, resolving through
     `archive/MANIFEST.json` where the leaf moved.

4. **CI pass**:
   - Full `repository-hygiene.yml` green on `main`/PR, including the new
     `Test Windows long-path audit and shallow archive plan on CPU` unit-test
     step.
   - Recommended Phase 2 addition: run
     `python3 -B tools/audit_windows_long_paths.py --check-live-only` (and
     assert `absolute_260_plus == 0` once archive migration is complete) in CI
     so new over-limit paths cannot regress the plain Windows checkout.
   - Existing Windows Arcane-only export and sparse-checkout jobs must stay
     green unchanged.
