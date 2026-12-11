# Archived own-XPU-runtime silos (Wave-16A, 2026-12-11)

These directories are the October/November 2026 own-runtime experiments: `engine`, `inkling2`, `stage1`, `stage2`,
`research`, `gsq-rco-iq3s`, `ops`, `serving`, `integration`, `common`, `notes`, `data`, and the old top-level plans
(`README.md`, `HANDOFF.md`, `DESIGN.md`, ...). They moved here with `git mv` from `experiments/own-xpu-runtime/`, so
`git log --follow` keeps their history. They are evidence, not current operating instructions.

The shipping engine is [`arcane/`](../../arcane/ARCHITECTURE.md). The Inkling-2 lane's `DO-NOT-REPEAT.md` and
`data/scoreboard.csv` stay here as its ledger; `arcane/scripts/lint-do-not-repeat.py` lints that ledger by default.

Every old path still resolves: `experiments/own-xpu-runtime/<name>` is a committed symlink to `<name>` here, and
`b70-engine` / `shared` here point back to `arcane/`, so relative paths inside archived scripts keep working.
