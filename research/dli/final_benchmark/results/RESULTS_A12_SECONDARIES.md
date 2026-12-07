# A12 secondaries, amortized cost and translation to the prior theses, results (Qdrant)

**Status: COMPLETE (2026-12-05), descriptive; reviewed by the author.** Values agreed by two independent analyzers (A12.4):
the PostgreSQL side recomputed every A12.1a, A12.1b and A12.2 value from the same rows and logs (job 26296594, 57/57
cells, 45/45 break-even rows, 1,289 checks, maximum relative difference 3.3e-15; PostgreSQL repo
`docs/research/C1_A12_INDEPENDENT_2026-12-05.md`).
- **Protocol.** [PREREGISTRATION.md](../PREREGISTRATION.md) §A12 (frozen 2026-12-04, before any A12 number was
  computed). A12.1 fulfils §4's promise of secondaries made before any data; **A12.2 and A12.3 are post hoc and
  descriptive**: their definitions and grids were fixed before computing, every cell is reported, no decision follows.
- **Values.** The C1 re-run of A12 (job 26281195, `new/A12.json`, sha256 `27cc1ff1…6caa`), which supersedes the first
  A12 job 26277124 only in the W1 seed 20261201 HNSW cell and its break-even (the C1 boundary batch;
  `C1_CENSUS_CHECK.md`). Code
  `../a12_secondaries.py`, inputs `../a12_inputs.json`.
- **Scope.** The 39 admitted primary runs (W1, W2, W3 on both seeds; W4, W5 on seed 20261201), test panels, batches
  1–20 (W3: its three panels mq, ids, ood). That gives 57 cells and 45 break-even rows. W3 seed 20261205 IVF failed its
  gate (A7.5) and is not among the admitted runs, so it has no cell.

## 0. What each quantity is
- **R@30 at 50K (A12.1a):** mean G1 Recall@30 at 50,000 vectors scored, by linear interpolation between the two grid
  points that bracket 50K, per batch, then averaged over batches. If an arm never scores 50K in a batch, its recall at
  the largest grid point is used and the cell is marked (‡ in every batch, ¶n in n batches). This is the prior theses'
  fixed-budget view (n_candidates = 50K), translated to work.
- **Recall at W@0.90 (A12.1b):** at each arm's first grid point reaching mean G1 recall 0.90 (C1 rule), its G1 recall
  and its recall against the Phase 3 source gold (plain top-30, no ties).
- **Counters (A12.1d):** means at that grid point. *Live scored* = live vectors scored in the arm's own structure;
  *dead scored* = deleted postings scored; *plain scored* = vectors scored in Qdrant's unindexed plain segments.
  HNSW records no posting counters ("unknown").
- **Amortized cost (A12.2):** AC(QF) = SC + MC / (QF · I) in seconds per query, with SC the mean single-thread p50
  latency at the W@0.90 point, MC the mean maintenance seconds per batch (writes plus index maintenance or rebuild),
  I = 45,000 inserted points per batch and QF the queries served per inserted point. Break-even QF* for DLI-best
  against Y = (MC_DLI − MC_Y) / (I · (SC_Y − SC_DLI)).
- **Translation (A12.3):** QPS = 1 / mean latency at the W@0.90 point; IPS = I / mean (writes + maintenance) seconds
  per batch; DPS likewise for deleted points (W2: 45,000 per batch, so DPS = IPS; W4: 4,500; W5: 22,500).

## 1. The secondaries (A12.1)
### 1a. Recall@30 at 50K
At the prior theses' budget, the arms are hard to tell apart on the stationary workloads and far apart under Shift.

| Workload (seed 20261201) | DLI-best | E1 | S-LMI | IVF | HNSW ‡ |
|---|---:|---:|---:|---:|---:|
| W1 (insert-only) | 0.972 | 0.963 | 0.994 | 0.998 | 0.998 |
| W2 (100% deletes) | 0.997 | 0.995 | 1.000 | 1.000 | 0.999 |
| W4 (10% deletes) | 0.973 | 0.965 | 0.995 | 0.998 | 0.998 |
| W5 (50% deletes) | 0.975 | 0.968 | 0.997 | 0.999 | 0.998 |
| W3 mq (Shift, drifting clusters) | 0.777 | 0.752 | 0.977 | 0.994 | 0.994 |
| W3 ids (Shift, in-distribution) | 0.875 | 0.859 | 0.994 | 0.998 | 0.997 |
| W3 ood (Shift, out-of-distribution) | 0.781 | 0.747 | 0.945 | 0.977 | 0.973 |

‡ HNSW never scores 50K vectors (its largest ef stays below), so its value is the recall at its largest grid point.

- **On W1, W2, W4 and W5 every arm is at 0.96–1.00.** DLI-best's 4–12× work against S-LMI and IVF at matched recall
  (`RESULTS_PRIMARY.md` §2) is invisible at this budget: 50K is more than every arm needs for 0.90, so the fixed-budget view saturates.
  This is the methodological point of §1 of `COMPARISON_WITH_PRIOR_THESES.md`, now measured on the same runs.
- **Under Shift the DLI arms fall to 0.75–0.89** (both seeds), with single batches down to 0.47–0.51 (mq; appendix),
  while S-LMI, IVF and HNSW stay at 0.95–1.00. DLI-best is above E1 on every Shift panel and seed (by 0.02–0.06).
- Seed 20261205 gives the same picture (appendix). On W1 the two seeds are the same plan (`RESULTS_PRIMARY.md` §2).

### 1b. Recall against the source gold at W@0.90
At every cell's W@0.90 point, recall against the Phase 3 source gold (plain top-30) is 0.0019–0.0088 below the G1
recall (ties counted). Every arm and panel moves by the same small amount, so the gold definition does not change any
reading at 0.90.

### 1c. Space
- **Index overhead** (estimated from final topology) and **PBS peak job memory** are already reported in
  `RESULTS_PRIMARY.md` §4 and repeated in the translation table (§3). DLI arms about 5–8 B per live point at
  550K–1M live (13–16 B at 100K), S-LMI 10–14 B (60 B at 100K), IVF 35–60 B (312 B at 100K), HNSW 131–144 B.
- **Peak RSS: not recorded.** The primary jobs ran without `/usr/bin/time`, so §A12.1c's maximum resident set size
  does not exist for them. Not reconstructed.

### 1d. Counters at W@0.90
- **Posting entries equal distinct offsets in every cell:** no arm scores a vector twice.
- **Dead postings scored** (only workloads with deletes; seed 20261201):
  - W2: DLI-best 1,000 of 9,550 postings (10.5%), E1 6,494 of 19,565 (33.2%);
  - W4: DLI-best 278 of 18,594 (1.5%), E1 458 of 24,648 (1.9%);
  - W5: DLI-best 1,704 of 20,685 (8.2%), E1 2,054 of 26,118 (7.9%);
  - S-LMI and IVF score none (rebuilt every batch).
  DLI-best scores far fewer dead postings than E1 on W2 (10% against 33%); on W4 and W5 the shares are similar.
- **Plain-segment scoring** appears where Qdrant left recent points unindexed (`RESULTS_PRIMARY.md` §3a): HNSW on
  W2, W4, W5 and W3 seed 20261201 (3,487–5,757 vectors per query, against 531–3,417 in its graph), and the DLI arms
  on W3, both seeds (1,251–4,245). It is zero on W1 for every arm and zero for S-LMI and IVF everywhere.
- **Exact fallbacks:** no counter in the primary rows; not reported.

### 1e. Concurrent service runs
**Not run** (author's decision 2026-12-04, option ii): a deviation from §4. No concurrent-load claim is made. A11
measures single-query latency on the production path only.

## 2. Amortized cost per query (A12.2, post hoc, descriptive)
### 2a. The two components (seed 20261201)
| Workload | | DLI-best | E1 | S-LMI | IVF | HNSW |
|---|---|---:|---:|---:|---:|---:|
| W1 | SC (ms) | 4.40 | 5.01 | 1.23 | 1.46 | 0.31 |
| | MC (s/batch) | 14.7 | 13.2 | 1,459 | 1,155 | 20.3 |
| W2 | SC (ms) | 1.63 | 2.52 | 0.69 | 1.32 | 0.54 |
| | MC (s/batch) | 8.6 | 6.9 | 612 | 472 | 10.8 |
| W3 (mq / ids / ood) | SC (ms) | 21.7 / 12.2 / 25.0 | 23.8 / 13.0 / 27.4 | 3.1 / 1.3 / 9.6 | 2.0 / 1.7 / 4.4 | 0.81 / 0.69 / 1.40 |
| | MC (s/batch) | 17.5 | 16.7 | 2,104 | 1,851 | 10.1 |
| W4 | SC (ms) | 3.90 | 5.09 | 3.03 | 2.98 | 0.56 |
| | MC (s/batch) | 17.2 | 16.0 | 8,107 | 5,718 | 11.5 |
| W5 | SC (ms) | 3.93 | 4.89 | 1.11 | 1.54 | 0.52 |
| | MC (s/batch) | 16.4 | 16.6 | 2,251 | 1,754 | 12.5 |

- **Maintenance separates the arms into two groups:** the incremental arms (DLI-best, E1, HNSW) at 6–23 s per batch
  (W3 seed 20261205: 55–65 s for the DLI arms), and the rebuilt arms (S-LMI, IVF) at 470–8,100 s, 55–470× DLI-best's.
- **Search separates them differently:** HNSW is fastest everywhere; S-LMI and IVF are 1.2–3.6× faster than DLI-best
  on W1, W2 and W5, 2.6–11× on W3, and close on W4 (3.0 against 3.9 ms).
- **DLI-best's maintenance is not below HNSW's in Qdrant.** It is lower on W1 and W2 (14.7 against 20.3 s; 8.6
  against 10.8 s) and higher on W3, W4 and W5 (16–18 against 10–13 s; seed 20261201).

### 2b. Break-even against each baseline
| DLI-best against | W1 | W2 | W3 (mq / ids / ood) | W4 | W5 |
|---|---|---|---|---|---|
| S-LMI | cheaper below QF* 10.1 (seed 2: 21.8) | below 14.3 (16.0) | below 2.5 / 4.3 / 3.0 (seed 2: 4.7 / 6.4 / 5.6) | below 207 | below 17.6 |
| IVF | below 8.6 (18.2) | below 34.2 (seed 2: always cheaper) | below 2.1 / 3.9 / 2.0 | below 137 | below 16.2 |
| HNSW | below 0.031 (0.036) | below 0.045 (0.099) | never cheaper (both seeds) | never cheaper | never cheaper |
| E1 | above 0.053 (0.030) | above 0.041 (0.030) | above 0.010 / 0.022 / 0.008 (seed 2: always cheaper) | above 0.021 | always cheaper |

QF* is in queries per inserted point. Seed 20261205 in parentheses where it exists; full rows in the appendix.

- **Against the rebuilt baselines, DLI-best is cheaper per query whenever the stream serves fewer than about 2–34
  queries per inserted point** (W4: 137–207). Above that, the rebuild cost is amortized and their faster search wins.
- **Against Qdrant's HNSW, DLI-best is cheaper only below 0.03–0.10 queries per inserted point** (W1, W2), that is at
  fewer than one query per 10–33 inserts, and **never** on W3, W4 and W5, where HNSW also maintains faster.
- **Against E1, DLI-best is cheaper above 0.008–0.053 queries per inserted point, or always** (W5, W3 seed 2): its
  search saving outweighs its slightly higher maintenance at almost any query rate.
- **So the "cheap maintenance" case for DLI holds against rebuilt indexes, not against an incrementally maintained
  graph in this engine.** Qdrant builds HNSW segments in bulk on build threads, so its IPS is 1,900–4,500 here, while
  the prior theses' HNSW inserts one by one (Sommerová: 50–75 IPS, §3).

### 2c. Caveats (stated with the table, §A12.2)
- Maintenance and latency were measured on different nodes; maintenance uses the arms' build threads
  (`QDRANT_DLI_BUILD_CPUS`), latency one thread.
- MC is the ingest time the runs recorded. For HNSW, Qdrant leaves up to about 10,000 recent points unindexed
  (`RESULTS_PRIMARY.md` §3a); that part of its indexing is not in MC and is paid at search time, in SC.
- W3 seed 20261205 IVF is excluded (A7.5). A work-based variant (SC replaced by W@0.90) is in `A12.json`; it has no
  MC term and is not tabulated here.

## 3. Translation to the prior theses' units (A12.3, descriptive)
### 3a. This thesis (seed 20261201, test panels; SISAP23 LAION 1M, Qdrant, AMD EPYC nodes, one query thread)
| Workload | Arm | R@30 at 50K | QPS (1 thread, at W@0.90) | IPS | DPS | Index overhead (B per live point, estimate) |
|---|---|---:|---:|---:|---:|---:|
| W1 | DLI-best | 0.972 | 227 | 3,071 | – | 5.8 |
| W1 | E1 | 0.963 | 200 | 3,408 | – | 5.8 |
| W1 | S-LMI | 0.994 | 812 | 31 | – | 9.6 |
| W1 | IVF | 0.998 | 684 | 39 | – | 34.8 |
| W1 | HNSW | 0.998 | 3,180 | 2,218 | – | 140.3 |
| W2 | DLI-best | 0.997 | 615 | 5,240 | 5,240 | 12.9 |
| W2 | E1 | 0.995 | 396 | 6,506 | 6,506 | 16.1 |
| W2 | S-LMI | 1.000 | 1,454 | 74 | 74 | 60.3 |
| W2 | IVF | 1.000 | 756 | 95 | 95 | 312.4 |
| W2 | HNSW | 0.999 | 1,858 | 4,175 | 4,175 | 130.5 |
| W3 mq | DLI-best | 0.777 | 46 | 2,566 | – | 5.4 |
| W3 mq | E1 | 0.752 | 42 | 2,702 | – | 5.5 |
| W3 mq | S-LMI | 0.977 | 318 | 21 | – | 10.1 |
| W3 mq | IVF | 0.994 | 498 | 24 | – | 37.3 |
| W3 mq | HNSW | 0.994 | 1,241 | 4,471 | – | 138.6 |
| W3 ids | DLI-best | 0.875 | 82 | 2,566 | – | same run as mq |
| W3 ids | E1 | 0.859 | 77 | 2,702 | – | same run as mq |
| W3 ids | S-LMI | 0.994 | 769 | 21 | – | same run as mq |
| W3 ids | IVF | 0.998 | 606 | 24 | – | same run as mq |
| W3 ids | HNSW | 0.997 | 1,447 | 4,471 | – | same run as mq |
| W3 ood | DLI-best | 0.781 | 40 | 2,566 | – | same run as mq |
| W3 ood | E1 | 0.747 | 37 | 2,702 | – | same run as mq |
| W3 ood | S-LMI | 0.945 | 104 | 21 | – | same run as mq |
| W3 ood | IVF | 0.977 | 229 | 24 | – | same run as mq |
| W3 ood | HNSW | 0.973 | 716 | 4,471 | – | same run as mq |
| W4 | DLI-best | 0.973 | 256 | 2,621 | 262 | 5.6 |
| W4 | E1 | 0.965 | 196 | 2,806 | 281 | 6.1 |
| W4 | S-LMI | 0.995 | 330 | 6 | 1 | not estimated |
| W4 | IVF | 0.998 | 336 | 8 | 1 | not estimated |
| W4 | HNSW | 0.998 | 1,802 | 3,912 | 391 | 140.3 |
| W5 | DLI-best | 0.975 | 254 | 2,749 | 1,375 | 7.8 |
| W5 | E1 | 0.968 | 205 | 2,716 | 1,358 | 7.7 |
| W5 | S-LMI | 0.997 | 904 | 20 | 10 | 14.2 |
| W5 | IVF | 0.999 | 648 | 26 | 13 | 60.1 |
| W5 | HNSW | 0.998 | 1,912 | 3,595 | 1,797 | 143.5 |

### 3b. The prior theses, as printed
**Sommerová, Table 4.8** (LAION2B-10M, 20 batches, n_candidates = 50K; Faiss IVFFlat and HNSW M = 16, LMI rebuilt
every 4 batches; Mem/MB as printed):

| Scenario | Index | Mem/MB | IPS | QPS | Avg recall |
|---|---|---:|---:|---:|---:|
| Insert-only | DLI OPT | 38.44 | 5,380.03 | 52.01 | 92.18 |
| Insert-only | HNSW | 701.79 | 74.68 | 799.94 | 93.99 |
| Insert-only | IVFFlat | 41.59 | 6,615.29 | 60.50 | 91.62 |
| Insert-only | LMI | 42.79 | 3,693.08 | 17.35 | 96.65 |
| Shift-ID / Shift-M / Shift-OOD | DLI OPT | 31.86 / 32.49 / 35.96 | 4,447 / 3,476 / 4,354 | 49.67 / 34.54 / 41.71 | 78.25 / 68.78 / 53.63 |
| Shift-ID / Shift-M / Shift-OOD | LMI | 42.56 / 43.04 / 42.36 | 3,388 / 3,748 / 3,406 | 14.42 / 15.96 / 12.24 | 94.40 / 90.28 / 83.94 |
| Shift-ID / Shift-M / Shift-OOD | IVFFlat | 41.21 / 42.14 / 40.76 | 6,800 / 8,319 / 9,141 | 13.15 / 9.06 / 12.83 | 86.81 / 84.27 / 74.65 |
| Shift-ID / Shift-M / Shift-OOD | HNSW | 696.36 / 710.24 / 687.86 | 64.38 / 64.36 / 68.01 | 411.30 / 524.65 / 737.53 | 86.44 / 84.17 / 65.76 |

**Sommerová, Table 4.9** (delete workloads HI/RD, MI/RD, CI/RD; same setting):

| Index | Mem/MB | IPS | DPS | QPS | Avg recall |
|---|---:|---:|---:|---:|---:|
| DLI OPT | 20.13–38.70 | 6,161–7,566 | 7,407–8,211 | 55.24–100.41 | 92.27–96.35 |
| HNSW | 2,087–13,983 | 50.03–51.04 | — (soft deletes) | 357.86–411.66 | 84.64–93.76 |
| IVFFlat | 12.13–42.67 | 6,000–6,481 | 403–1,324 | 46.28–94.19 | 93.90–98.68 |
| LMI | 27.13–36.06 | 3,832–4,038 | 9,090–10,200 | 12.35–17.83 | 96.72–98.84 |

**Plhák, §5.1.4 and §5.2** (Rust DLI, a = 10, bucket 10K, n_candidates = 50K, k = 30; Faiss IVFFlat; LMI retrained
incrementally):
- 100M LAION-5B, dynamic, 20 batches: Rust DLI 415.34 → 248.22 QPS (mean 265.77) [§5.1.4].
- 100M, static: DLI 176.4 QPS against IVFFlat 77.5 at n_candidates = 50K; IVFFlat recall 0.938 on LAION-5B, the
  highest [§5.2.1].
- 10M LAION-5B, 50% of each batch deleted: DPS DLI about 26K, LMI about 13K, IVFFlat 95.1 [§5.2.3].
- 10M memory (RSS): DLI 21,324 MB mean (peak 34,974), IVFFlat 45,138 (68,727), LMI 78,152 (91,307) [§5.2.4].

### 3c. Directions only
Scale (1M against 10M/100M), engine, budget (matched recall against fixed 50K), hardware and the meaning of memory
differ, so only directions are compared (A12.3).
- **QPS, HNSW against DLI: same direction, similar size.** Ours 14× (W1: 3,180 against 227); Sommerová 15× on
  insert-only (800 against 52) and 4–18× across her scenarios.
- **QPS, rebuilt LMI and IVF against DLI: opposite direction.** Ours: S-LMI 3.6× and IVF 3.0× faster than DLI-best on
  W1. Sommerová: LMI 0.33× and IVFFlat 1.2× DLI OPT's QPS; Plhák: IVFFlat 0.44× at 100M. At a fixed 50K budget each
  index scores what its buckets hold and reaches a different recall (LMI 96.65 against DLI 92.18); at matched recall
  DLI-best scores 4.8× S-LMI's and 8.9× IVF's work on W1 (`RESULTS_PRIMARY.md` §2), so the rebuilt indexes are faster.
- **IPS: the direction follows the maintenance policy, not the index family.**
  - Ours: DLI-best 2,600–6,300 (814 on W3 seed 20261205), HNSW 1,900–4,500, S-LMI and IVF 6–95 (rebuilt from
    scratch every batch).
  - Sommerová: IVFFlat 6,000–9,100 (incremental add), DLI 3,500–7,600, LMI 3,400–4,000 (rebuilt every 4 batches),
    HNSW 50–75 (one-by-one Faiss inserts).
  - The two HNSW numbers differ by 30–90×: Qdrant indexes segments in bulk, Sommerová's Faiss HNSW inserts one by one.
- **DPS: same direction for IVF, not for LMI.** Ours W2: DLI-best 5,240, HNSW 4,175, S-LMI 74, IVF 95. Plhák: DLI
  26K, LMI 13K, IVFFlat 95.1; Sommerová: LMI 9–10K, DLI 7.4–8.2K, IVFFlat 0.4–1.3K. Our rebuilt S-LMI pays its rebuild
  per batch; their LMIs delete incrementally. (Our IVF's 95 and Plhák's 95.1 are a coincidence of different
  mechanisms.)
- **Memory: same direction.** HNSW's index structure is the largest everywhere: ours about 24× the DLI's per live
  point (140 against 5.8 B on W1); Sommerová 18× (701.8 against 38.4 MB on insert-only; at about 3.8 B per point her
  Mem/MB cannot include the vectors). Plhák's figures are process RSS including the vectors, which ours are not.
- **Recall at 50K under shift: same direction.** Ours: DLI-best 0.78–0.88 against S-LMI 0.95–0.99 on W3. Sommerová:
  DLI OPT 53.6–78.3 against LMI 83.9–94.4 on her Shift scenarios. Both show the learned dynamic index losing most
  under shifted and out-of-distribution queries.

## 4. What the results show
- **The secondaries confirm the primary's reading from the prior theses' angle.** At a fixed 50K budget every arm
  looks alike on stationary data (0.96–1.00), which is why fixed-budget tables could not show the 4–12× work gaps
  to S-LMI and IVF that the primary measures at matched recall.
- **Under Shift the fixed-budget view and the matched-recall view agree:** DLI-best and E1 reach only 0.75–0.89 at
  50K, against 0.95–1.00 for the rebuilt and graph indexes.
- **The amortized cost turns the primary's trade-off into numbers.** DLI-best is cheaper per query than S-LMI and IVF
  when the stream serves fewer than about 2–34 queries per inserted point (W4 up to 207), and dearer above. Against
  Qdrant's HNSW it is cheaper only below 0.03–0.10 queries per insert, and never on W3–W5.
- **DLI-best is cheaper than E1 at almost every query rate** (above 0.008–0.053 queries per insert, or always),
  consistent with Family A.
- **The prior theses' "balance" argument holds against indexes rebuilt from scratch.** It does not hold against
  an engine whose graph index is maintained incrementally in bulk: Qdrant's HNSW keeps IPS within 1.4× of DLI-best's
  (higher on W3–W5) and searches 3–27× faster.

## 5. Limits
- **Post hoc and descriptive** (A12.2, A12.3): no confidence intervals, no decisions; every cell is reported.
- **One corpus** (SISAP23 LAION 1M); prior theses at 10M and 100M. A13 tests the insert-only directions at 100M.
- **Peak RSS is missing** for the primary jobs; space is index-overhead estimates plus PBS job memory.
- **Maintenance and latency come from different nodes and thread counts** (§2c); A10.2 and A11 measure latency on
  other paths and are not mixed in here.
- **The prior theses' numbers are as printed;** their hardware and memory definitions are not reproduced here, so
  §3c compares directions only.

## Appendix A. All 57 cells
‡ The arm never reaches 50K in any batch (value at its largest grid point). ¶n: the same in n batches.

| Workload | Seed | Panel | Arm | R@30 at 50K: mean [min, max] | G1 / source gold at W@0.90 | Live scored | Dead scored | Plain scored | SC (ms) | MC (s/batch) | AC, QF 0.001 (s) | AC, QF 1 (ms) | AC, QF 1000 (ms) |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| W1 | 20261201 | test | DLI-best | 0.972 [0.944, 0.994] | 0.9128 / 0.9103 | 18,825 | 0 | 0 | 4.398 | 14.65 | 0.3300 | 4.723 | 4.398 |
| W1 | 20261201 | test | E1 | 0.963 [0.945, 0.988] | 0.9172 / 0.9147 | 25,177 | 0 | 0 | 5.006 | 13.21 | 0.2985 | 5.300 | 5.007 |
| W1 | 20261201 | test | S-LMI | 0.994 [0.989, 0.999] | 0.9264 / 0.9239 | 4,975 | 0 | 0 | 1.231 | 1,459.36 | 32.4315 | 33.661 | 1.263 |
| W1 | 20261201 | test | IVF | 0.998 [0.996, 1.000] | 0.9272 / 0.9248 | 2,596 | 0 | 0 | 1.462 | 1,154.55 | 25.6581 | 27.119 | 1.488 |
| W1 | 20261201 | test | HNSW | 0.998 [0.997, 0.999] ‡ | 0.9240 / 0.9203 | 723 | unknown | 0 | 0.314 | 20.29 | 0.4512 | 0.765 | 0.315 |
| W1 | 20261205 | test | DLI-best | 0.972 [0.944, 0.994] | 0.9128 / 0.9103 | 18,825 | 0 | 0 | 4.248 | 17.04 | 0.3829 | 4.627 | 4.249 |
| W1 | 20261205 | test | E1 | 0.963 [0.945, 0.988] | 0.9173 / 0.9148 | 25,176 | 0 | 0 | 5.420 | 15.47 | 0.3491 | 5.764 | 5.420 |
| W1 | 20261205 | test | S-LMI | 0.994 [0.989, 0.999] | 0.9264 / 0.9239 | 4,976 | 0 | 0 | 1.459 | 2,749.15 | 61.0936 | 62.551 | 1.520 |
| W1 | 20261205 | test | IVF | 0.998 [0.996, 1.000] | 0.9272 / 0.9248 | 2,596 | 0 | 0 | 1.949 | 1,902.14 | 42.2717 | 44.218 | 1.991 |
| W1 | 20261205 | test | HNSW | 0.998 [0.997, 0.998] ‡ | 0.9233 / 0.9199 | 709 | unknown | 0 | 0.306 | 23.41 | 0.5205 | 0.826 | 0.307 |
| W2 | 20261201 | test | DLI-best | 0.997 [0.996, 0.998] | 0.9141 / 0.9117 | 8,550 | 1,000 | 0 | 1.625 | 8.59 | 0.1925 | 1.816 | 1.625 |
| W2 | 20261201 | test | E1 | 0.995 [0.990, 0.997] | 0.9152 / 0.9127 | 13,072 | 6,494 | 0 | 2.524 | 6.92 | 0.1562 | 2.678 | 2.524 |
| W2 | 20261201 | test | S-LMI | 1.000 [0.999, 1.000] | 0.9145 / 0.9125 | 1,856 | 0 | 0 | 0.688 | 611.63 | 13.5925 | 14.280 | 0.701 |
| W2 | 20261201 | test | IVF | 1.000 [1.000, 1.000] | 0.9410 / 0.9390 | 1,148 | 0 | 0 | 1.323 | 472.35 | 10.4980 | 11.820 | 1.334 |
| W2 | 20261201 | test | HNSW | 0.999 [0.999, 0.999] ‡ | 0.9170 / 0.9136 | 531 | unknown | 5,335 | 0.538 | 10.78 | 0.2401 | 0.778 | 0.538 |
| W2 | 20261205 | test | DLI-best | 0.997 [0.997, 0.998] | 0.9137 / 0.9113 | 8,547 | 1,002 | 0 | 1.414 | 7.11 | 0.1594 | 1.572 | 1.414 |
| W2 | 20261205 | test | E1 | 0.995 [0.990, 0.997] | 0.9147 / 0.9122 | 13,081 | 6,481 | 0 | 2.423 | 5.73 | 0.1298 | 2.551 | 2.423 |
| W2 | 20261205 | test | S-LMI | 1.000 [0.999, 1.000] | 0.9140 / 0.9121 | 1,851 | 0 | 0 | 0.662 | 549.52 | 12.2123 | 12.874 | 0.674 |
| W2 | 20261205 | test | IVF | 1.000 [1.000, 1.000] | 0.9403 / 0.9382 | 1,147 | 0 | 0 | 2.154 | 1,156.39 | 25.6997 | 27.851 | 2.180 |
| W2 | 20261205 | test | HNSW | 0.999 [0.999, 0.999] ‡ | 0.9143 / 0.9111 | 531 | unknown | 3,804 | 0.408 | 11.58 | 0.2578 | 0.666 | 0.409 |
| W3 | 20261201 | mq | DLI-best | 0.777 [0.513, 1.000] ¶1 | 0.9228 / 0.9209 | 115,043 | 0 | 1,261 | 21.706 | 17.54 | 0.4114 | 22.095 | 21.706 |
| W3 | 20261201 | mq | E1 | 0.752 [0.506, 1.000] ¶1 | 0.9256 / 0.9236 | 127,641 | 0 | 1,261 | 23.752 | 16.66 | 0.3939 | 24.122 | 23.752 |
| W3 | 20261201 | mq | S-LMI | 0.977 [0.953, 1.000] ¶1 | 0.9177 / 0.9157 | 13,328 | 0 | 0 | 3.146 | 2,104.48 | 46.7694 | 49.912 | 3.192 |
| W3 | 20261201 | mq | IVF | 0.994 [0.989, 1.000] ¶1 | 0.9202 / 0.9183 | 3,725 | 0 | 0 | 2.009 | 1,851.02 | 41.1358 | 43.143 | 2.050 |
| W3 | 20261201 | mq | HNSW | 0.994 [0.991, 0.997] ‡ | 0.9176 / 0.9157 | 1,333 | unknown | 5,757 | 0.806 | 10.06 | 0.2245 | 1.030 | 0.806 |
| W3 | 20261201 | ids | DLI-best | 0.875 [0.665, 1.000] ¶1 | 0.9194 / 0.9168 | 60,563 | 0 | 1,261 | 12.159 | 17.54 | 0.4019 | 12.549 | 12.159 |
| W3 | 20261201 | ids | E1 | 0.859 [0.650, 1.000] ¶1 | 0.9148 / 0.9120 | 65,937 | 0 | 1,251 | 13.038 | 16.66 | 0.3832 | 13.408 | 13.039 |
| W3 | 20261201 | ids | S-LMI | 0.994 [0.989, 1.000] ¶1 | 0.9264 / 0.9239 | 5,096 | 0 | 0 | 1.300 | 2,104.48 | 46.7675 | 48.067 | 1.347 |
| W3 | 20261201 | ids | IVF | 0.998 [0.996, 1.000] ¶1 | 0.9311 / 0.9285 | 2,612 | 0 | 0 | 1.651 | 1,851.02 | 41.1354 | 42.785 | 1.693 |
| W3 | 20261201 | ids | HNSW | 0.997 [0.996, 0.999] ‡ | 0.9197 / 0.9109 | 715 | unknown | 5,757 | 0.691 | 10.06 | 0.2243 | 0.915 | 0.691 |
| W3 | 20261201 | ood | DLI-best | 0.781 [0.598, 1.000] ¶1 | 0.9246 / 0.9224 | 127,108 | 0 | 1,261 | 24.984 | 17.54 | 0.4147 | 25.374 | 24.984 |
| W3 | 20261201 | ood | E1 | 0.747 [0.566, 1.000] ¶1 | 0.9228 / 0.9205 | 148,898 | 0 | 1,261 | 27.373 | 16.66 | 0.3975 | 27.743 | 27.373 |
| W3 | 20261201 | ood | S-LMI | 0.945 [0.897, 1.000] ¶1 | 0.9325 / 0.9303 | 41,772 | 0 | 0 | 9.609 | 2,104.48 | 46.7758 | 56.376 | 9.656 |
| W3 | 20261201 | ood | IVF | 0.977 [0.957, 1.000] ¶1 | 0.9234 / 0.9212 | 13,352 | 0 | 0 | 4.374 | 1,851.02 | 41.1381 | 45.507 | 4.415 |
| W3 | 20261201 | ood | HNSW | 0.973 [0.958, 0.994] ‡ | 0.9087 / 0.9061 | 3,417 | unknown | 5,757 | 1.396 | 10.06 | 0.2250 | 1.620 | 1.397 |
| W3 | 20261205 | mq | DLI-best | 0.808 [0.472, 1.000] ¶1 | 0.9243 / 0.9208 | 80,589 | 0 | 4,245 | 32.652 | 55.26 | 1.2606 | 33.880 | 32.653 |
| W3 | 20261205 | mq | E1 | 0.780 [0.490, 1.000] ¶1 | 0.9225 / 0.9189 | 97,233 | 0 | 4,207 | 37.870 | 65.02 | 1.4827 | 39.315 | 37.872 |
| W3 | 20261205 | mq | S-LMI | 0.986 [0.956, 1.000] ¶1 | 0.9246 / 0.9213 | 11,817 | 0 | 0 | 5.613 | 5,763.93 | 128.0930 | 133.701 | 5.742 |
| W3 | 20261205 | mq | HNSW | 0.999 [0.998, 1.000] ‡ | 0.9126 / 0.9085 | 1,025 | unknown | 0 | 0.441 | 16.41 | 0.3650 | 0.805 | 0.441 |
| W3 | 20261205 | ids | DLI-best | 0.888 [0.601, 1.000] ¶1 | 0.9153 / 0.9130 | 52,512 | 0 | 4,245 | 22.004 | 55.26 | 1.2500 | 23.232 | 22.005 |
| W3 | 20261205 | ids | E1 | 0.846 [0.575, 1.000] ¶1 | 0.9278 / 0.9255 | 80,618 | 0 | 4,224 | 31.650 | 65.02 | 1.4765 | 33.095 | 31.651 |
| W3 | 20261205 | ids | S-LMI | 0.995 [0.991, 1.000] ¶1 | 0.9227 / 0.9205 | 4,015 | 0 | 0 | 2.323 | 5,763.93 | 128.0897 | 130.410 | 2.451 |
| W3 | 20261205 | ids | HNSW | 0.998 [0.997, 1.000] ‡ | 0.9238 / 0.9179 | 694 | unknown | 0 | 0.322 | 16.41 | 0.3649 | 0.686 | 0.322 |
| W3 | 20261205 | ood | DLI-best | 0.839 [0.614, 1.000] ¶1 | 0.9183 / 0.9157 | 85,110 | 0 | 4,245 | 33.617 | 55.26 | 1.2616 | 34.845 | 33.618 |
| W3 | 20261205 | ood | E1 | 0.782 [0.601, 1.000] ¶1 | 0.9239 / 0.9213 | 138,139 | 0 | 4,245 | 51.239 | 65.02 | 1.4961 | 52.684 | 51.240 |
| W3 | 20261205 | ood | S-LMI | 0.970 [0.942, 1.000] ¶1 | 0.9354 / 0.9328 | 24,164 | 0 | 0 | 10.848 | 5,763.93 | 128.0983 | 138.935 | 10.976 |
| W3 | 20261205 | ood | HNSW | 0.985 [0.980, 0.995] ‡ | 0.9149 / 0.9118 | 2,439 | unknown | 0 | 1.165 | 16.41 | 0.3658 | 1.529 | 1.165 |
| W4 | 20261201 | test | DLI-best | 0.973 [0.945, 0.995] | 0.9122 / 0.9097 | 18,316 | 278 | 0 | 3.901 | 17.17 | 0.3855 | 4.282 | 3.901 |
| W4 | 20261201 | test | E1 | 0.965 [0.947, 0.989] | 0.9165 / 0.9140 | 24,191 | 458 | 0 | 5.091 | 16.04 | 0.3614 | 5.447 | 5.091 |
| W4 | 20261201 | test | S-LMI | 0.995 [0.990, 0.999] | 0.9275 / 0.9250 | 4,682 | 0 | 0 | 3.033 | 8,107.34 | 180.1662 | 183.196 | 3.213 |
| W4 | 20261201 | test | IVF | 0.998 [0.996, 1.000] | 0.9288 / 0.9264 | 2,446 | 0 | 0 | 2.976 | 5,717.75 | 127.0641 | 130.037 | 3.103 |
| W4 | 20261201 | test | HNSW | 0.998 [0.997, 0.999] ‡ | 0.9216 / 0.9181 | 743 | unknown | 4,941 | 0.555 | 11.50 | 0.2562 | 0.811 | 0.555 |
| W5 | 20261201 | test | DLI-best | 0.975 [0.956, 0.996] | 0.9147 / 0.9124 | 18,982 | 1,704 | 0 | 3.931 | 16.37 | 0.3677 | 4.295 | 3.932 |
| W5 | 20261201 | test | E1 | 0.968 [0.941, 0.990] | 0.9178 / 0.9156 | 24,064 | 2,054 | 0 | 4.885 | 16.57 | 0.3731 | 5.253 | 4.885 |
| W5 | 20261201 | test | S-LMI | 0.997 [0.994, 0.999] | 0.9216 / 0.9194 | 3,272 | 0 | 0 | 1.107 | 2,251.14 | 50.0264 | 51.132 | 1.157 |
| W5 | 20261201 | test | IVF | 0.999 [0.998, 1.000] | 0.9216 / 0.9194 | 1,652 | 0 | 0 | 1.543 | 1,754.29 | 38.9858 | 40.528 | 1.582 |
| W5 | 20261201 | test | HNSW | 0.998 [0.998, 0.999] ‡ | 0.9248 / 0.9217 | 744 | unknown | 3,487 | 0.523 | 12.52 | 0.2787 | 0.801 | 0.523 |

## Appendix B. All 45 break-even rows (DLI-best = X)
| Workload | Seed | Panel | Y | QF* | Reading |
|---|---|---|---|---:|---|
| W1 | 20261201 | test | E1 | 0.0529 | DLI-best cheaper above QF* |
| W1 | 20261201 | test | S-LMI | 10.1 | DLI-best cheaper below QF* |
| W1 | 20261201 | test | IVF | 8.63 | DLI-best cheaper below QF* |
| W1 | 20261201 | test | HNSW | 0.0307 | DLI-best cheaper below QF* |
| W1 | 20261205 | test | E1 | 0.0298 | DLI-best cheaper above QF* |
| W1 | 20261205 | test | S-LMI | 21.8 | DLI-best cheaper below QF* |
| W1 | 20261205 | test | IVF | 18.2 | DLI-best cheaper below QF* |
| W1 | 20261205 | test | HNSW | 0.0359 | DLI-best cheaper below QF* |
| W2 | 20261201 | test | E1 | 0.0413 | DLI-best cheaper above QF* |
| W2 | 20261201 | test | S-LMI | 14.3 | DLI-best cheaper below QF* |
| W2 | 20261201 | test | IVF | 34.2 | DLI-best cheaper below QF* |
| W2 | 20261201 | test | HNSW | 0.0448 | DLI-best cheaper below QF* |
| W2 | 20261205 | test | E1 | 0.0303 | DLI-best cheaper above QF* |
| W2 | 20261205 | test | S-LMI | 16 | DLI-best cheaper below QF* |
| W2 | 20261205 | test | IVF | – | always cheaper |
| W2 | 20261205 | test | HNSW | 0.0989 | DLI-best cheaper below QF* |
| W3 | 20261201 | mq | E1 | 0.00958 | DLI-best cheaper above QF* |
| W3 | 20261201 | mq | S-LMI | 2.5 | DLI-best cheaper below QF* |
| W3 | 20261201 | mq | IVF | 2.07 | DLI-best cheaper below QF* |
| W3 | 20261201 | mq | HNSW | – | never cheaper |
| W3 | 20261201 | ids | E1 | 0.0223 | DLI-best cheaper above QF* |
| W3 | 20261201 | ids | S-LMI | 4.27 | DLI-best cheaper below QF* |
| W3 | 20261201 | ids | IVF | 3.88 | DLI-best cheaper below QF* |
| W3 | 20261201 | ids | HNSW | – | never cheaper |
| W3 | 20261201 | ood | E1 | 0.0082 | DLI-best cheaper above QF* |
| W3 | 20261201 | ood | S-LMI | 3.02 | DLI-best cheaper below QF* |
| W3 | 20261201 | ood | IVF | 1.98 | DLI-best cheaper below QF* |
| W3 | 20261201 | ood | HNSW | – | never cheaper |
| W3 | 20261205 | mq | E1 | – | always cheaper |
| W3 | 20261205 | mq | S-LMI | 4.69 | DLI-best cheaper below QF* |
| W3 | 20261205 | mq | HNSW | – | never cheaper |
| W3 | 20261205 | ids | E1 | – | always cheaper |
| W3 | 20261205 | ids | S-LMI | 6.45 | DLI-best cheaper below QF* |
| W3 | 20261205 | ids | HNSW | – | never cheaper |
| W3 | 20261205 | ood | E1 | – | always cheaper |
| W3 | 20261205 | ood | S-LMI | 5.57 | DLI-best cheaper below QF* |
| W3 | 20261205 | ood | HNSW | – | never cheaper |
| W4 | 20261201 | test | E1 | 0.0212 | DLI-best cheaper above QF* |
| W4 | 20261201 | test | S-LMI | 207 | DLI-best cheaper below QF* |
| W4 | 20261201 | test | IVF | 137 | DLI-best cheaper below QF* |
| W4 | 20261201 | test | HNSW | – | never cheaper |
| W5 | 20261201 | test | E1 | – | always cheaper |
| W5 | 20261201 | test | S-LMI | 17.6 | DLI-best cheaper below QF* |
| W5 | 20261201 | test | IVF | 16.2 | DLI-best cheaper below QF* |
| W5 | 20261201 | test | HNSW | – | never cheaper |
