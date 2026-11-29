# Final benchmark, primary results (Qdrant): PARTIAL

**Status: PARTIAL (2026-11-29).** This document is analysed from completed, gate-passing arms only. It is updated as
the remaining arms finish.
- **Protocol.** [PREREGISTRATION.md](PREREGISTRATION.md), with amendments A1–A7. Test panels, G1 recall.
- **The metric.** W@0.90: vectors scored to reach mean Recall@30 = 0.90, by the first measured crossing.
- **Ratios.** R(X, Y) = mean_t W_X / mean_t W_Y, from a batch-stratified paired query bootstrap (10,000 resamples,
  seed 20261204).

| Workload | Seed 20261201 | Seed 20261205 |
|---|---|---|
| W1 Insert-only | complete | complete |
| W2 Constant-R (100% deletes) | complete | complete |
| W3 Shift (mq, ids, ood) | complete | **running**: E1, DLI-best, S-LMI, IVF (HNSW done) |
| W4 10% deletes (A6) | E1, DLI-best, HNSW done; **S-LMI, IVF running** | — |
| W5 50% deletes (A6) | complete | — |

- **Gates.** Every analysed arm passes every §6 gate: 33 arms (20 W1/W2, 5 W3, 3 W4, 5 W5).
- **Analysis files:**
  - `derived/primary_W1W2.json` (`95a61795…`);
  - `derived/primary_W3W4W5.json` (`538b8b95…`);
  - `derived/primary_delete_rate_trend.json` (`12cdcf24…`).
- **The underlying runs** are archived on MetaCentrum storage with their `SHA256SUMS`. This analysis read only the
  files it needs, after verifying them.

## 1. Family A: is DLI-best cheaper than E1? (hypothesis: R ≤ 0.90 and CI upper bound < 1)
| Workload / panel | R (DLI-best / E1), seed 20261201 | Seed 20261205 | Decision |
|---|---|---|---|
| W1 test | **0.774** [0.766, 0.783] | 0.775 [0.767, 0.784] | supported, replicated |
| W2 test | **0.650** [0.643, 0.658] | 0.648 [0.641, 0.656] | supported, replicated |
| W3 mq | 0.933 [0.924, 0.941] | pending | **not supported** (R > 0.90) |
| W3 ids | 0.890 [0.882, 0.898] | pending | supported |
| W3 ood | 0.843 [0.836, 0.852] | pending | supported |
| W4 test (10% deletes) | 0.796 [0.786, 0.807] | — | supported (single seed) |
| W5 test (50% deletes) | 0.826 [0.817, 0.837] | — | supported (single seed) |

- **Where DLI-best helps.** It improves on E1 by 7–35% everywhere, and by most under heavy deletes (W2, −35%),
  where consolidation helps most.
- **Where it falls short.** On Shift's drifting-cluster panel (mq) it misses the preregistered 10% threshold
  (−6.7%).

## 2. Family B: DLI-best against the baselines, work and latency (no direction)
Every work comparison is **worse** for DLI-best, with intervals far above 1.05:

| Workload / panel | vs S-LMI (rebuilt per batch) | vs IVF | vs HNSW m = 16 |
|---|---|---|---|
| W1 (both seeds) | 4.80× | 8.93× | 27.2–27.7× |
| W2 (both seeds) | 4.45–4.46× | 9.6–9.7× | 1.25–1.70× |
| W3 mq | 9.09× [8.94, 9.27] | 34.6× [34.1, 35.3] | 15.0× [14.8, 15.1] |
| W3 ids | 14.8× [14.4, 15.2] | 29.5× [28.8, 30.3] | 8.40× [8.29, 8.51] |
| W3 ood | 3.98× [3.89, 4.07] | 11.1× [10.9, 11.4] | 12.4× [12.3, 12.6] |
| W4 | running | running | 2.95× [2.89, 3.00] |
| W5 | 6.44× [6.31, 6.60] | 12.3× [12.1, 12.6] | 4.00× [3.93, 4.08] |

- **Latency.** Single-thread, at the grid point nearest above 0.90. It is also **worse** in every comparison but
  one: W2 seed 20261205 against IVF, 0.66×, "better". That one is not replicated (seed 20261201 gives 1.23×,
  worse).
- **HNSW.** Its W is an `upper_bound` in many uniform batches, because ef cannot go below k = 30 (A2). The W1 HNSW
  ratios therefore understate HNSW's advantage.
- **Replication.** Every W1/W2 work verdict replicates across both seeds. The W3 replication is pending.

## 3. The delete-rate sweep (A6; seed 20261201, test panels; descriptive)
Mean W@0.90 per arm, over the batches of each comparison where both arms attain:

| Deletes per batch (vs inserts) | Final live | E1 | DLI-best | S-LMI | IVF | HNSW |
|---|---|---|---|---|---|---|
| 0% (W1) | 1,000,000 | 21,736 | 16,829 | 3,504 | 1,885 | 619 † |
| 10% (W4) | 910,000 | 20,697 | 16,480 | running | running | 5,594 |
| 50% (W5) | 550,000 | 19,968 | 16,493 | 2,561 | 1,340 | 4,124 |
| 100% (W2) | 100,000 | 11,293 | 7,339 | 1,648 | 756 | 5,866 |

† HNSW on W1 is mostly `upper_bound` (A2), so the true W is lower still.

- **Live size confounds deletes.** The delete rate changes the live set (1M down to 100K), so the trend mixes the
  effect of deletes with the effect of index size.
- **The learned and partition indexes** (E1, DLI-best, S-LMI, IVF) score fewer vectors as the live set shrinks.
- **HNSW** goes the other way, scoring more under deletes. At 10–100% deletes its W rises from about 600 to
  4,000–5,900. This is consistent with a graph degrading under tombstones.
- **DLI-best's gap to HNSW** therefore narrows sharply under deletes: from 27× at 0% to 1.3–4× at 10–100%.

## 4. What the primary shows so far
1. **The DLI variant is a real, replicated improvement.** DLI-best scores 18–35% fewer vectors than Sommerová's E1 on
   uniform workloads, and 7–16% under Shift.
2. **But dynamic learned indexes are not competitive at matched recall.** Rebuilding a static learned index each
   batch (S-LMI) needs 4–15× less work than DLI-best, and IVF 9–35× less. HNSW needs far less on insert-only data,
   but its advantage shrinks to 1.3–4× under deletes.
3. **Deletes matter in opposite directions.** They shrink the work of partition-based indexes and grow the work of
   HNSW.

## 5. Still to come
- **W3 seed 20261205:** four arms, which give the W3 replication.
- **W4:** the S-LMI and IVF arms.
- **The CLI arms:** amendment A8 (draft), after the Stage B pilot (`research/dli/cli/CLI_PILOT_PREREGISTRATION.md`
  §13).
