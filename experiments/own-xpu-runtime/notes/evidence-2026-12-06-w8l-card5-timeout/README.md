# Card 5 (0000:e3:00.0) compute timeouts, 2026-12-06 15:16-15:28 local

Cause: our own test kernels, an ablation build of GdnXmxFusedKernel with the Gram call removed (abl8 / abl8b / abl8c /
dbg9 under /tmp/w8l). The hang is deterministic for that build. All 16 Q/V helper threads stall in loop iteration -3.
Extra stores in the loop remove it, so it is a code-generation / hardware hazard, not a logic error. Details are in
../2026-12-06-w8l-gdn-xmx-prefill.md.

Files:
- devcoredump.txt: first coredump (15:16:07, "Timedout job", process abl8), copied with sudo before anything cleared it.
  devcoredump-2.txt is the same dump read again later; no new dump was created while the first was held.
- kernel-log.txt / kernel-log-1516-now.txt: kernel log around the faults.
  - CCS engine resets at 15:16:07, 15:20:09, 15:23:17, 15:24:15 and 15:28:09.
  - One BCS page fault at 15:24:55, from my test driver reading past a 1 MiB host array (fixed). Its engine reset
    followed at 15:25:10.

Health: a bounded probe on card 5 (16M-element write/read-back) passed after the first fault and again after the copy
fault. The kernel log stayed clean afterwards, and all later accuracy and timing runs (60 accuracy configs, 12 timing
rows) completed normally.
