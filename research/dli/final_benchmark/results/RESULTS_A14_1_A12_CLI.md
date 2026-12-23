# A14.1 A12 for the CLI arms, results (Qdrant)

> **DLI-best's search cost corrected on 2026-12-23 ([PREREGISTRATION.md](../PREREGISTRATION.md) A17).** Its SC in §2 now comes from the A11 rerun that builds only the top 30 hits; the first release built a hit
> for every scored vector. Its MC is the released one, because the setting affects searches only; the rerun's own MC is 12.64 s (W1) and 8.90 s (W2) per batch, not used. AC, QPS and the break-evens with DLI-best are
> recomputed. §1 and every other arm are unchanged. **Withdrawn: "C-CLI is the cheapest learned arm per query".** Two analyzers agree (593 checks with A11, at most 2.1e-14 relative). Output
> [`A14_1_topk.json`](../derived/a11_topk/A14_1_topk.json).

**Status: COMPLETE (2026-12-07), descriptive.** Values agreed by two independent analyzers (A12.4): the PostgreSQL
side's analyzer recomputed all 366 values (24 A12.1 cells, 8 production-path cells, 12 break-even rows) to 4.0e-15
relative, with no mismatch (`../crosschecks/A14_CROSS_CHECK_REQUEST.md`; PostgreSQL repository
`docs/research/a14_independent/README.md`).
- **Protocol.** [PREREGISTRATION.md](../PREREGISTRATION.md) §A14.1 (frozen 2026-12-06, before any A14 data), with A12's
  definitions unchanged ([RESULTS_A12_SECONDARIES.md](RESULTS_A12_SECONDARIES.md) gives them in full). No new runs.
- **Sources.** A12.1 cells: the A8 rows of CLI (MLP routing) and C-CLI (centroid routing), Stage B harness, on every
  A8 workload and seed. Production-path cells: the A11 runs (`Collection::search`) of CLI, C-CLI, DLI-best and HNSW on
  W1 and W2, seed 20261201.
- **Analysis.** MetaCentrum job 26333985. Output [`../derived/a14_1.json`](../derived/a14_1.json), sha256 `1b5e613c…7706`.

## 1. A12.1 for the CLI arms: recall at the fixed budget, and the work at 0.90
- **R@30 at 50K** (A12.1a): mean, minimum and maximum over batches 1–20, by interpolation in mean work.
- **At W@0.90** (A12.1b, A12.1d): the G1 recall at the grid point that first reaches 0.90, the same queries against
  the source gold, and the vectors scored there, means over the batches.
- Every cell reaches 0.90 in all 20 batches. On W3, batch 1 already reaches the 50K budget's recall below 50K of work
  (`<= 50K`); the other 19 batches are interpolated.

| Workload | Seed | Arm | R@30 at 50K, mean [min, max] | G1 at W@0.90 | Source gold at W@0.90 | Scored at W@0.90 |
|---|---|---|---|---|---|---|
| W1 | 20261201 | CLI | 0.9773 [0.9650, 0.9958] | 0.9166 | 0.9141 | 14,782 |
| W1 | 20261201 | C-CLI | 0.9941 [0.9922, 0.9977] | 0.9139 | 0.9114 | 5,685 |
| W1 | 20261205 | CLI | 0.9778 [0.9657, 0.9959] | 0.9139 | 0.9114 | 13,681 |
| W1 | 20261205 | C-CLI | 0.9941 [0.9922, 0.9977] | 0.9139 | 0.9114 | 5,685 |
| W2 | 20261201 | CLI | 0.9983 [0.9976, 0.9988] | 0.9205 | 0.9181 | 6,892 |
| W2 | 20261201 | C-CLI | 0.9993 [0.9991, 0.9995] | 0.9090 | 0.9070 | 3,667 |
| W2 | 20261205 | CLI | 0.9981 [0.9976, 0.9985] | 0.9173 | 0.9150 | 7,295 |
| W2 | 20261205 | C-CLI | 0.9993 [0.9991, 0.9994] | 0.9086 | 0.9066 | 3,664 |
| W3 mq | 20261201 | CLI | 0.9263 [0.8833, 1.0] | 0.9140 | 0.9120 | 45,291 |
| W3 mq | 20261201 | C-CLI | 0.9768 [0.9697, 1.0] | 0.9115 | 0.9096 | 15,146 |
| W3 mq | 20261205 | CLI | 0.9541 [0.9155, 1.0] | 0.9151 | 0.9116 | 28,733 |
| W3 mq | 20261205 | C-CLI | 0.9864 [0.9728, 1.0] | 0.9179 | 0.9145 | 13,472 |
| W3 ids | 20261201 | CLI | 0.9729 [0.9532, 1.0] | 0.9146 | 0.9120 | 18,146 |
| W3 ids | 20261201 | C-CLI | 0.9918 [0.9883, 1.0] | 0.9130 | 0.9103 | 7,650 |
| W3 ids | 20261205 | CLI | 0.9775 [0.9570, 1.0] | 0.9158 | 0.9136 | 14,912 |
| W3 ids | 20261205 | C-CLI | 0.9929 [0.9869, 1.0] | 0.9153 | 0.9131 | 6,914 |
| W3 ood | 20261201 | CLI | 0.8729 [0.8063, 1.0] | 0.9189 | 0.9168 | 84,040 |
| W3 ood | 20261201 | C-CLI | 0.9460 [0.9211, 1.0] | 0.9169 | 0.9148 | 34,294 |
| W3 ood | 20261205 | CLI | 0.9174 [0.8694, 1.0] | 0.9137 | 0.9112 | 52,279 |
| W3 ood | 20261205 | C-CLI | 0.9687 [0.9560, 1.0] | 0.9114 | 0.9088 | 18,891 |
| W4 | 20261201 | CLI | 0.9790 [0.9666, 0.9960] | 0.9158 | 0.9132 | 13,983 |
| W4 | 20261201 | C-CLI | 0.9942 [0.9925, 0.9980] | 0.9115 | 0.9091 | 5,584 |
| W5 | 20261201 | CLI | 0.9848 [0.9746, 0.9969] | 0.9126 | 0.9104 | 11,282 |
| W5 | 20261201 | C-CLI | 0.9954 [0.9939, 0.9985] | 0.9129 | 0.9107 | 5,109 |

- **C-CLI's two W1 seeds are identical.** W1's second seed reuses the same plan (`RESULTS_PRIMARY.md` §2), and
  centroid routing then gives the same answers. CLI's two W1 runs differ (14,782 and 13,681 vectors scored); the cause
  was not examined.
- **At the theses' fixed budget the CLI arms look good everywhere except under shift.** C-CLI's R@30 at 50K is 0.946
  or more in every cell, and at least 0.99 on W1, W2, W4, W5 and W3 ids. CLI is lower on every shift panel; its
  lowest is 0.873 on W3 ood (minimum 0.806 in one batch).
- **Source gold against G1** (A12.1b): at the W@0.90 point, recall against the source gold is 0.0019–0.0035 below
  G1 in every cell.

## 2. A12.2 on the production path: single-query cost, maintenance, and break-even
Definitions (A14.1, A12.2):
- **SC** is the mean over batches 1–20 of A11's per-batch median latency at the arm's W@0.90 grid point.
- **MC** is the mean over batches 1–20 of writes plus maintenance seconds per batch, averaged over the arm's
  query-range parts.
- **AC(QF) = SC + MC / (QF · I)** is the cost per query when QF queries are served per inserted point, with I = 45,000
  inserts per batch.
- **Translations** (single thread): QPS = 1 / SC, IPS = I / MC, and on W2 DPS = deletes per second.

A11's host caveat applies: its runs used five CPU models.

| Workload | Arm | A11 parts | SC, ms | MC, s per batch | AC at QF = 1, ms | QPS | IPS | DPS |
|---|---|---|---|---|---|---|---|---|
| W1 | CLI | 5 | 30.26 | 48.73 | 31.34 | 33.1 | 923 | — |
| W1 | C-CLI | 5 | 10.01 | 178.92 | 13.99 | 99.9 | 252 | — |
| W1 | DLI-best | 3 | **5.43** (was 26.21) | 13.10 | **5.72** (was 26.50) | **184.1** (was 38.2) | 3,435 | — |
| W1 | HNSW | 1 | 0.65 | 6.51 | 0.80 | 1,533 | 6,908 | — |
| W2 | CLI | 3 | 14.27 | 19.37 | 14.70 | 70.1 | 2,323 | 2,323 |
| W2 | C-CLI | 3 | 7.89 | 35.53 | 8.68 | 126.7 | 1,266 | 1,266 |
| W2 | DLI-best | 1 | **3.04** (was 8.75) | 7.84 | **3.22** (was 8.92) | **328.5** (was 114.3) | 5,737 | 5,737 |
| W2 | HNSW | 1 | 0.66 | 10.90 | 0.90 | 1,521 | 4,130 | 4,130 |

**Break-even QF\*** (the QF at which two arms' AC are equal), for every pair among the four arms:

| Workload | Pair (X, Y) | QF\* | Reading |
|---|---|---|---|
| W1 | CLI, C-CLI | 0.143 | CLI cheaper below QF\* |
| W1 | CLI, DLI-best | — | CLI never cheaper |
| W1 | CLI, HNSW | — | CLI never cheaper |
| W1 | C-CLI, DLI-best | — | **C-CLI never cheaper** (superseded: cheaper above 0.228) |
| W1 | C-CLI, HNSW | — | C-CLI never cheaper |
| W1 | DLI-best, HNSW | — | DLI-best never cheaper |
| W2 | CLI, C-CLI | 0.056 | CLI cheaper below QF\* |
| W2 | CLI, DLI-best | — | CLI never cheaper |
| W2 | CLI, HNSW | — | CLI never cheaper |
| W2 | C-CLI, DLI-best | — | **C-CLI never cheaper** (superseded: cheaper above 0.718) |
| W2 | C-CLI, HNSW | — | C-CLI never cheaper |
| W2 | DLI-best, HNSW | **0.0284** (superseded: 0.0084) | DLI-best cheaper below QF\* |

## 3. What it shows
*Rewritten 2026-12-23 with the corrected DLI-best search cost.*
- **DLI-best is the cheapest learned arm on the production path, at every QF.** It has both the lowest search cost and the lowest maintenance cost of the three: 5.4 ms and 13 s per batch on W1, against 10.0 ms and 179 s for C-CLI and
  30.3 ms and 49 s for CLI. So neither CLI arm is ever cheaper than DLI-best.
- **C-CLI searches faster than CLI and is slower to maintain.** It is the cheaper of the two above about 0.14 (W1) and 0.06 (W2) queries per inserted point.
- **HNSW is cheaper than every learned arm at every QF on W1.** On W2 only DLI-best undercuts it, and only below 0.028 queries per inserted point, where maintenance dominates.
- **Production path against A12's in-process table.** A12 found DLI-best cheaper than HNSW below 0.03-0.10 queries per inserted point on W1 and W2 (in-process). On the production path that range is gone on W1; on W2 it ends at
  0.028. These cells sit beside A12's table, not inside it (A14.1).

## 4. What it does not claim
- Descriptive only (A12, A14.1): no decision family.
- A12.1 comes from the Stage B harness (A8 rows); A12.2's production-path cells come from one seed (20261201), on
  five CPU models (A11's host caveat).
- QF is a model of the query load, not a measured deployment.
