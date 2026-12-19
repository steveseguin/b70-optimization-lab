# Glimmer 1.5: card exchange in one launch (closed)

<!-- campaign-closeout -->

## Question and identity

On two and four cards, every Glimmer layer gathers four sets of columns from the other cards. Each gather is two launches on each card. The first is a one-thread mailbox kernel that signals the peers and waits for their signals. The second is a copy kernel that reads the peers' columns. A four-card step makes 208 gathers. A [probe](muse-glimmer-15/probes/gather_steps.cpp) measured about 7.6 µs per gather above a local copy, so about 1.6 ms per four-card step.

Can one launch do both? In the candidate, the first work-item of every copy work-group signals and waits, and then its group copies. No group waits for another group of the same launch, so the launch cannot stall on an unscheduled group. The [patch](muse-glimmer-15/probes/gather-one-launch.patch) applied the change up to eight rows and kept two launches above that. `B70_TP_GATHER_FUSED=0` restored two launches. This was a standalone kernel test, not a model run.

## Outcome

Closed. The copied values were identical, but one launch was 7 to 40 times slower.

| Cards | Rows | Two launches, ms per step | One launch, ms per step | Change |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 1 | 2.37 | 17.67 | +647% |
| 4 | 4 | 3.04 | 99.10 | +3,163% |
| 4 | 5 | 3.28 | 135.22 | +4,024% |
| 2 | 1 | 1.54 | 13.09 | +751% |
| 2 | 4 | 2.00 | 49.80 | +2,396% |
| 2 | 5 | 2.15 | 62.15 | +2,792% |

A step is 52 layers of four producer launches and four gathers at Glimmer's column widths. Each cell is the median of two runs per arm in the order two, one, one, two launches, 40 steps per run, on cards 2 to 5 and 2 to 3. Every run of both arms ended with the same checksum of all gathered buffers.

## What worked

The single-launch protocol kept the results exact and never hung.

## What failed or remains uncertain

The cost grows with the number of work-groups, which grows with the row count. Each group polls the mailbox with system-scope loads. Hundreds of pollers on one cache line appear to slow the signal for everyone. We did not test a variant where one group polls while the others copy unchecked data. That variant would let groups wait for other groups.

## Evidence and patches

The probe source is [gather_steps.cpp](muse-glimmer-15/probes/gather_steps.cpp), with usage `gather_steps CARDS ROWS STEPS`. The tested change is [gather-one-launch.patch](muse-glimmer-15/probes/gather-one-launch.patch), which applies to commit `dc8178e2b2`. The runtime kept the two-launch exchange.

## When to revisit

Revisit if the driver gains a cheap device-wide wait primitive, or if a gather can be scheduled with a single polling group.
