# C1 check: PostgreSQL-side boundary census against the Qdrant C1 re-run (2026-12-05)

**What is compared.** Correction C1 (PREREGISTRATION.md, 2026-12-04) replaced the floating-point test of mean recall
against 0.90 by the exact integer rule (S * 10 >= 9 * n * k). The Qdrant re-run of every affected analysis is job
26281195 (`$ROOT/final-benchmark-20261126/c1/c1-fcce523eefb2-26281195.pbs-m1.metacentrum.cz`, keyed diffs in `diff/`).
The census is Codex's independent read-only scan, job 26281765 (scanner `boundary_scan.py`, PostgreSQL repository
commit c5b1bac, stage `$ROOT/final-benchmark-20261126/a12/codex-independent-20261204/boundary-retry-c5b1bac-ioPr72`).
The comparison was done by the Qdrant agent at the author's request (Codex was unable to complete it).

## Census validity
- Output checksum `f717834f…2fe7` verified (`sha256sum -c`); the seven staged inputs' checksums verified; the scanner's
  four unit tests passed in the job.
- Coverage: 233 manifest entries (A12 39, A8 96, A9 84, A10.1 14), **0 errors**, **5,779 batch/panel groups**, equal to
  the expected count fixed before the job. Supersedes 26281211 and 26281419 (failed while writing JSON) and
  26281570 (W3 supplement with the old writer; not used).

## Boundary cells (full sample)
Exactly **one** distinct cell has mean recall exactly 0.90, and its first-crossing selection flips:
W1, seed 20261201, HNSW, batch 3, test panel, ef = 30: 27,000 hits; the float mean fell below 0.90, so the first
grid point was 45 under the old comparison and 30 under C1. It appears in two manifests (A12 and A8; the primary
analysis reads the same run).

## Every change in the C1 diffs, classified
Rule: a change is traced if it belongs to the boundary cell, if it is a bootstrap quantity (CI bounds or
`resamples_not_reached`, which change when a resample's mean lands exactly on 0.90; the census sees only the full
sample), or if it is rounding noise (relative difference <= 1e-12).

| Diff | From the cell | Bootstrap (max rel.) | Rounding (max rel.) | Untraced |
|---|---|---|---|---|
| primary W1/W2 | 10 | 0 | 5 (1.2e-15) | 0 |
| primary W3/W4/W5 | 0 | 0 | 6 (2.1e-15) | 0 |
| primary W3r/W4 | 0 | 0 | 4 (7.4e-16) | 0 |
| A8 | 5 | 0 | 42 (4.4e-15) | 0 |
| A9 | 0 | 21 (CI bounds <= 0.2%; resamples not reached 194 -> 190, 201 -> 198, 870 -> 858) | 7 (2.6e-15) | 0 |
| A10.1 | 0 | 1 (1.3e-5) | 5 (1.2e-15) | 0 |
| A12 | 12 | 0 | 0 | 0 |

- **No untraced change; no decision or reading changed** in any analysis. The two entries the diff tool lists under
  "decisions" in primary W1/W2 are `B_info.kind` of the boundary batch (interpolated -> upper_bound), with the
  `fraction` field dropped accordingly; they are not family decisions.
- **Every boundary cell appears in the diffs:** the primary (W1 HNSW latency R 14.0318 -> 13.9864, batch 3 becomes
  `upper_bound`, work value unchanged), A12 (W1 HNSW cell; QF* against DLI-best 0.030667 -> 0.030675), A8 (batch 3 added
  to `upper_bound_batches` in the four comparisons against W1 HNSW, seed 20261201).
- The census computes the old and new first crossings with its own code and agrees with the re-run on the flip
  (30 vs 45).

## What this does and does not establish
It establishes that the C1 re-run changed exactly what the boundary census predicts and nothing else. It is not the
A9.6d two-analyzer agreement on the corrected values. That still needs an independent recomputation of the few
values that moved beyond rounding:
1. primary W1/20261201 HNSW latency R and CIs;
2. the A12 W1 HNSW cell and its break-even values;
3. the A9 imagenet CIs.
These values are not to be printed in the results documents before that recomputation agrees (1e-9 relative,
identical decisions).

## Two-analyzer agreement (2026-12-05)
**AGREE on all three groups.** PostgreSQL-side job 26296594 recomputed the A12 cells and break-even values (57/57
cells, 45/45 break-even rows, 1,289 checks, maximum relative difference 3.3e-15) and the A9 values (24 rows, 0
mismatches). Its primary check disagreed on the four CI endpoints of the W1 HNSW latency ratio (up to 3.1e-4
relative; R and all 20 batches equal): its checker restarted the seeded bootstrap stream at HNSW, whereas the frozen
estimator (`../analyze_final.py`) creates one stream per plan seed and carries it through the comparisons in order.
After that correction, retry 26301624 agreed (maximum 2.55e-16). Both attempts are disclosed in the PostgreSQL repo
(`docs/research/C1_A12_INDEPENDENT_2026-12-05.md`, commits 87c88a5 and f8478ca).
- **Printed values updated:** only `RESULTS_A9_CROSS_DATASET.md` printed values that move (seven imagenet rows). The
  primary results document does not print the W1 HNSW latency R (now 13.986, CI95 [13.934, 14.036]); the A8
  document does not list upper-bound batches; A12 has no results document yet.
