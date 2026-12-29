# Muse Wave-2AV Track B: GQA16 Q8 M=2..16 K-thread split (NOT WIRED, loss)

`kern.inc` goes inside `namespace b70::muse` after `muse_glimmer_gqa16_decode.hpp`; `hook.hpp` is the test hook
(`-DB70_2AV_TEST_GQA16_M16 -DB70_2AV_GQA16_WIRED -DB70_2AV_GQA16_M16_HOOK_HEADER='"<path>/hook.hpp"'`, `-I<this dir>`,
test `arcane/tests/test_muse_2av_gqa16_m16_split_gpu.cpp`). `kern_v1.inc`: before global loads moved ahead of the barrier.
The hook reads W_ROWS (rows up to which RowsS8 runs; 0 = never), W_RS, W_BS, W_KL, W_ABL from the environment. Test scaffolding only.

Cold us, Roles / candidate (S = 131072): 
- `EsimdGqa16M16S8Kernel` (FP16 DPAS, 32 K threads + 32 V threads, 16 splits, 29.0 KiB SLM), 8 reps:
  M=2 467 / 664, M=8 477 / 677, M=16 620 / 813. 0.69x-0.79x in all nine cells. Oracle 305/305.
- `EsimdGqa16RowsS8Kernel` (Wave-2AO tile per row, s8 DPAS), 64 splits, 2 reps:
  M=2 468 / 302 (1.55x), M=8 524 / 643, M=16 651 / 1347. Fails the 3e-3 oracle cap at M=2 (3.27e-3).

Ablation of the first at M=16, S=131072 (Roles about 600): no V work 610, no K work 708, neither (stage, loads, barriers) 285.
So K alone already costs what Roles does. K_LOADS=4 needs a thread buffer and is slower.
