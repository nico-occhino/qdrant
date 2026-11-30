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
| W1 test | **0.774** [0.766, 0.783] | 0.775 [0.767, 0.784] | supported; re-run on the same plan (see §2) |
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
- **Correction (2026-11-30): W1's two seeds are the same plan.** The insert-only stream does not depend on the plan
  seed: `uniform_batches` inserts rows in order and uses the seed only to choose deletes, and the uniform query
  panels are shared by design (§2.2).
  - **Checked:** all 21 W1 batches have identical live sets in `plans/W1-20261201` and `plans/W1-20261205`. W2's
    differ in 20 of 21.
  - **What W1's "replication" measures** is therefore run-to-run variation (training randomness, host) on one
    plan, not variation across workload draws.
  - **What still holds:** W2, and W3 when complete, are true replications. W1's agreement (0.774 against 0.775)
    shows the result is stable under re-running.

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

## 4. Memory footprint and maintenance (descriptive; not preregistered estimands)
From the same 34 completed arms (33 analysed above, plus W3 HNSW seed 20261205), by
[`space_maintenance.py`](space_maintenance.py); output `derived/primary_space_maintenance.json` (`79350a45…`).

- **Maintenance** is the measured wall time of each batch's ingest after the build: writes, plus the arm's index
  maintenance (DLI insert/retrain, or the full S-LMI/IVF rebuild, or HNSW insertion). It sums batches 1–20, divided
  by 20. Jobs ran on different nodes, so seed-to-seed spread includes node speed.
- **Index overhead** is an **estimate** from each run's final topology, not a measured allocation: model or
  centroid parameters, bucket postings (4 B per stored point, live and deleted) and bucket offsets; for HNSW,
  links of m = 16 per layer plus per-point metadata. Vector storage (Float16, 1,536 B per live point) is shared by
  every arm and excluded.
- **Peak job memory** is PBS `resources_used.mem` for the whole job (harness, plans, gold sets and evaluation
  included), only where PBS history still holds it. It does **not** isolate the index.

| Workload | Arm | Maintenance, s per batch | Index overhead, MiB (B per live point) | Peak job memory, GB |
|---|---|---|---|---|
| W1 (1M live) | E1 | 13.2–15.5 | 5.5 (5.8) | — |
| | DLI-best | 14.7–17.0 | 5.5 (5.8) | 10.2–10.3 |
| | S-LMI | 1,459–2,749 | 9.2 (9.6) | 12.4–12.5 |
| | IVF | 1,155–1,902 | 33.2 (34.8) | 11.5–11.6 |
| | HNSW | 20.3–23.4 | 133.8 (140.3) | 10.8 |
| W2 (100K live) | E1 | 5.7–6.9 | 1.5 (16.1) | — |
| | DLI-best | 7.1–8.6 | 1.2 (12.9) | — |
| | S-LMI | 550–612 | 5.8 (60.3) | — |
| | IVF | 472–1,156 | 29.8 (312.4) | 5.2 |
| | HNSW | 10.8–11.6 | 12.4 (130.5) | — |
| W3 (seed 20261201) | E1 / DLI-best | 16.7 / 17.5 | 4.8 (5.5 / 5.4) | 6.8 / 8.8 |
| | S-LMI / IVF | 2,105 / 1,851 | 8.9 (10.1) / 32.9 (37.3) | 10.4 / 9.5 |
| | HNSW (both seeds) | 10.1–16.4 | 118–122 (139–140) | 11.2 |
| W4 (910K live) | E1 / DLI-best / HNSW | 16.0 / 17.2 / 11.5 | 5.3 / 4.8 / 121.7 (6.1 / 5.6 / 140.3) | 6.1 / 9.9 / — |
| W5 (550K live) | E1 / DLI-best | 16.6 / 16.4 | 4.0 / 4.1 (7.7 / 7.8) | 9.0 / 9.6 |
| | S-LMI / IVF / HNSW | 2,251 / 1,754 / 12.5 | 7.5 / 31.5 / 75.2 (14.2 / 60.1 / 143.5) | 8.8 / 8.6 / — |

- **Maintenance.** E1 and DLI-best spend about 6–17 s per batch; HNSW 10–23 s. Rebuilding S-LMI or IVF every
  batch costs **470–2,750 s**, about **55–200×** the DLI arms (paired by workload and seed). Over 20 batches that is roughly 3–15 h against
  2–6 min.
- **Index overhead.** The DLI arms are the smallest: about **5–8 B per live point** at 550K–1M live (16 B at 100K,
  where the fixed model weights dominate). S-LMI is about 10–14 B, IVF about 35–60 B (its 768-d centroids are a
  fixed 29 MiB), and HNSW about **140 B per point**, 20–25× the DLI arms. Against the 1,536 B per point of vector
  storage, every arm except HNSW is below 4% overhead; HNSW is about 9%.
- **Peak job memory** (5–12.5 GB) is dominated by the harness and does not separate the arms; it is recorded for
  resource planning only.

## 5. What the primary shows so far
1. **The DLI variant is a real, replicated improvement.** DLI-best scores 18–35% fewer vectors than Sommerová's E1 on
   uniform workloads, and 7–16% under Shift.
2. **But dynamic learned indexes are not competitive at matched recall.** Rebuilding a static learned index each
   batch (S-LMI) needs 4–15× less work than DLI-best, and IVF 9–35× less. HNSW needs far less on insert-only data,
   but its advantage shrinks to 1.3–4× under deletes.
3. **What DLI buys instead is cheap maintenance and a small index.** It maintains itself 55–200× faster than the
   rebuilt baselines, and its estimated overhead is about 5–8 B per point against HNSW's 140 B (§4).
4. **Deletes matter in opposite directions.** They shrink the work of partition-based indexes and grow the work of
   HNSW.

## 6. Still to come
- **W3 seed 20261205:** four arms, which give the W3 replication.
- **W4:** the S-LMI and IVF arms.
- **The CLI arms:** amendment A8 (draft), after the Stage B pilot (`research/dli/cli/CLI_PILOT_PREREGISTRATION.md`
  §13).
