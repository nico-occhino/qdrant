# A10.1 filter selectivity, results (Qdrant)

**Status: COMPLETE (2026-12-04).** Analysis agreed by two independent analyzers (A9.6d, applied by A10.4).
- **Protocol.** [PREREGISTRATION.md](../PREREGISTRATION.md) §A10.1, A10.4, A10.6, A10.7a and A10.8. Test panels only,
  filtered G1 gold, W@0.90 (first crossing), R(X, Y) = mean_t W_X / mean_t W_Y over the batches t ≥ 1 where both arms
  reach 0.90, batch-stratified paired query bootstrap (10,000 resamples, seed 20261204), one seed (plan seed 20261201).
- **Corpus and workloads.** SISAP23 LAION 1M, the primary's plan stream. W1 (insert-only) and W2 (constant size,
  100% deletes), 1 + 20 batches each.
- **The filter.** Every point carries r = splitmix64(id) mod 10,000, independent of its vector; a query with
  selectivity s keeps the points with r < 10,000·s. Every arm has a Qdrant payload index on r. Recall is
  recall30_g1 / k_eff with k_eff = min(30, live matches), from the plan.
- **Arms.** E1, DLI-best, HNSW (m = 16, Qdrant's filterable HNSW) and S-LMI/4 (static LMI rebuilt every 4 batches).
- **Selectivities.** W1: s ∈ {1, 0.3, 0.1, 0.03, 0.01, 0.003}. W2: the same without 0.003 (A10.7a). s = 1 is the
  unfiltered control. The correlated sets cor 0.1 and cor 0.01 (W1) are exploratory (A10.6).

## 0. Jobs, gates and analysis
- **Runs.** 14 run jobs cover the 8 (workload, arm) pairs; W1 arms were split by selectivity group to stay within
  24 h. The frozen input list is [`../a10/a10_inputs.json`](../a10/a10_inputs.json).
  - **E1 W1 g2** (job 26235206) ran out of its 20 h walltime, as projected; it was replaced by g2a/g2b (26248905,
    26248906), recorded in the manifest. It is excluded from the inputs.
  - **The filtered DLI route** re-scored the exact-plan members on every widening (found by the smoke gate). It was
    fixed (`d3ba978b2`) and re-smoked (26226878) before any E1 or DLI-best run.
- **Gates.** Every run was re-gated inside the analysis job (admission) with the frozen A10.8 monotone rule and the
  A10.1 filtered known answer: **14 of 14 pass**. Every filtered known-answer check is 1.0 at the exhaustive
  budget, k_eff is consistent with the plan, and every segment carries the payload index.
- **Analysis.** `../a10/a10_analyze.py` at `8c36b568b` (estimator `../analyze_final.py`, unchanged), MetaCentrum job
  26260691. Output: [`../derived/primary_A10_F.json`](../derived/primary_A10_F.json) (sha256 `7c6c48d8…d64a`),
  65 comparisons. The job exited 1 after writing every output: its final checksum line named `admission.json` at
  the wrong path (fixed in `0d7b58ecd`, not rerun; checksums in the manifest).
- **Agreement (A9.6d).** Codex's independent analyzer (`codex-analyzer/independent-primary-20261203`, on the
  MetaCentrum side) produced the same 65 comparisons. Every R and 95% interval endpoint agrees to 3.7e-14 relative
  (limit 1e-9), all 55 confirmatory decisions are identical, and the 110 Bonferroni endpoints of the confirmatory
  rows agree. Codex confirmed this with its own comparison (PostgreSQL repo `3102966`,
  `A10_INDEPENDENT_REVIEW_2026-12-04.md`).
  - **One field differs, and is undefined by the protocol:** the Bonferroni interval of the 10 exploratory correlated
    rows (20 endpoints). A10.6 gives that family no decisions and no family size, so it has no multiplicity
    adjustment. The Qdrant output fills the field with the unadjusted 95% interval (family size 1); the independent
    output applied the F-A or F-B adjustment. Neither value is used or reported; the correlated rows report R and
    the 95% CI only (§4), on which the two sides agree.
- **Families and decisions** (A10.1, A10.7a):
  - **F-A** (11 cells): *supported* if R(DLI-best, E1) ≤ 0.90 **and** the 95% CI upper bound is < 1.
  - **F-B** (44): R(DLI-best, HNSW) and R(DLI-best, S-LMI/4), work and latency: *better* if the CI upper bound is
    < 0.95, *worse* if the lower bound is > 1.05, *equivalent* inside [0.95, 1.05], otherwise *inconclusive*.
  - **Upper-bound rule (A2):** when an arm's cheapest grid point already reaches 0.90, its W is an upper bound. A
    decision survives only if moving R in the possible direction cannot change it; otherwise it is *not decidable
    (upper bound)*.
  - The ordinary 95% CI decides; the Bonferroni interval is in the JSON and never decides.
- **What is not claimed** (A10.0): one corpus, one seed, one filter family (independent of the vectors). The claims
  are about the conditions run, not about filtering in general.

## 1. Family F-A: is DLI-best at least 10% cheaper than E1 under a filter?
**Supported in 6 of 11 cells**, not supported in 2, not decidable in 3.

| s | W1: R [95% CI] | W1 | W2: R [95% CI] | W2 |
|---|---|---|---|---|
| 1 (control) | 0.775 [0.767, 0.784] | **supported** | 0.638 [0.631, 0.647] | **supported** |
| 0.3 | 0.596 [0.590, 0.604] | **supported** | 0.475 [0.470, 0.481] | **supported** |
| 0.1 | 0.785 [0.761, 0.810] | **supported** | 0.822 [0.813, 0.831] | **supported** |
| 0.03 | 0.990 [0.979, 1.000] | not supported | 0.989 [0.987, 0.990] | not supported |
| 0.01 | 1.002 [1.000, 1.004] | not decidable (upper bound) | 1.058 [1.056, 1.059] | not decidable (upper bound) |
| 0.003 | 1.011 [1.009, 1.012] | not decidable (upper bound) | — (dropped, A10.7a) | — |

- **The control reproduces the primary.** At s = 1, W1 gives 0.775 (primary 0.774) and W2 0.638 (primary 0.650).
  DLI-best's per-batch W at s = 1 equals the primary's to within 0.1% in every batch.
- **Down to s = 0.1, the learned routing keeps its advantage** (18–52% less work than E1), and the largest gain is
  at s = 0.3 on both workloads.
- **At s ≤ 0.03 the two arms converge** (R 0.99–1.06): both resolve most queries with the same exact filtered plan,
  whose cost does not depend on the routing model.
- **The three undecided cells** have DLI-best's W as an upper bound in 2–16 of 20 batches: its cheapest budget
  already reaches 0.90, because the exact plan scores only the few hundred matching points.

## 2. Family F-B: DLI-best against HNSW and S-LMI/4 (work and latency, no direction)
**12 better, 20 worse, 12 not decidable** (of 44).

| Workload, s | vs HNSW work | vs HNSW latency | vs S-LMI/4 work | vs S-LMI/4 latency |
|---|---|---|---|---|
| W1, 1 | 4.07 worse | 7.63 worse | 0.240 **better** | 1.44 worse |
| W1, 0.3 | 5.44 worse | 3.98 worse | 0.308 **better** | 0.412 **better** |
| W1, 0.1 | 5.51 worse | 6.97 worse | 0.649 **better** | 1.13 worse |
| W1, 0.03 | 8.52 worse | 6.39 worse | 1.74 worse | 0.803 **better** |
| W1, 0.01 | 1.87 n.d. | 0.888 n.d. | 1.03 n.d. | 0.714 **better** |
| W1, 0.003 | 0.914 n.d. | 0.671 n.d. | 1.11 n.d. | 0.653 **better** |
| W2, 1 | 1.39 worse | 1.19 worse | 0.192 **better** | 0.246 **better** |
| W2, 0.3 | 1.47 worse | 1.69 worse | 0.259 **better** | 0.323 **better** |
| W2, 0.1 | 4.94 worse | 3.56 worse | 1.16 worse | 0.562 **better** |
| W2, 0.03 | 0.829 n.d. | 1.12 worse | 1.09 worse | 0.273 n.d. |
| W2, 0.01 | 0.967 n.d. | 1.63 n.d. | 1.22 n.d. | 0.128 n.d. |

n.d. = not decidable (upper bound). The 95% intervals are in Appendix A.

- **Against HNSW,** DLI-best is worse in every decidable cell, on work and latency (1.1–8.5×). Below s = 0.03 every
  HNSW cell is not decidable: HNSW's W is an upper bound in most batches (ef cannot go below k = 30, A2), and
  DLI-best's in many.
- **Against S-LMI/4,** DLI-best needs much less work at s ≥ 0.3 (R 0.19–0.31) and more at s = 0.03 (W1 1.74, W2
  1.09) and W2 s = 0.1 (1.16). DLI-best's latency is better in 7 of the 9 decidable latency cells, and worse at W1
  s = 1 and s = 0.1.
- **S-LMI/4 is not the primary's S-LMI.** The primary rebuilt S-LMI after every batch; A10 uses S-LMI/4 (A9.4), whose
  appendable plain segment between rebuilds is scanned in full. The two ratios are not comparable.

## 3. HNSW's unindexed tail under the filter (descriptive, not preregistered)
- **What prompted it.** At s = 1, R(DLI-best, HNSW) on W1 work is 4.07, against 27.2 in the primary on the same
  plan, while DLI-best's W matches the primary in every batch.
- **The segment topology** (`run/batch_NN/topology.json`) shows the effect of the primary's §3a, now on W1 as well:
  Qdrant left an appendable **plain segment** of 5,000 or 10,000 points in 8 of W1's 20 analysis batches (2–7,
  16, 17) and of 3,400–7,000 points in 15 of W2's. The primary's W1 HNSW run had no tail.
- **At s = 1 the tail accounts for the jump exactly.** HNSW's W minus the tail size is 989–1,289 on W1 and 964–990
  on W2 in every batch.

| s = 1 | Mean W HNSW | Batches with a tail | Mean W − tail | R system (preregistered) | R graph only |
|---|---|---|---|---|---|
| W1 | 4,135 | 8 of 20 | 1,135 | 4.07 | 14.8 |
| W2 | 5,286 | 15 of 20 | 976 | 1.39 | 7.5 |

- **Below s = 1 the tail is not subtracted.** A plain segment with a payload index scores only its matching points,
  so the tail's cost falls with s; it is not measured per query.
- **Open.** HNSW's graph-only work at s = 1 (about 1,000–1,140) is about 1.8× the primary's (W1 mean 619, W2 531). The arms
  differ only by the payload index and the filter condition; why they cost more is not determined. Why the tail now
  appears on W1 is also not determined.
- **Reading,** as in the primary: the preregistered verdicts describe HNSW as Qdrant runs it at this indexing
  threshold; the graph-only column is a descriptive decomposition.

## 4. Correlated filters (exploratory, A10.6; W1 only, R and 95% CI, no decision)
| Set | vs E1 work | vs HNSW work | vs HNSW latency | vs S-LMI/4 work | vs S-LMI/4 latency |
|---|---|---|---|---|---|
| cor 0.1 | 0.906 [0.895, 0.916] | 16.0 [15.8, 16.3] | 12.2 [12.1, 12.2] | 1.13 [1.11, 1.14] | 0.836 [0.834, 0.841] |
| cor 0.01 | 1.005 [1.004, 1.007] | 3.52 [3.49, 3.56] | 1.44 [1.44, 1.44] | 1.02 [1.02, 1.02] | 0.700 [0.697, 0.702] |

- At cor 0.1, the matching points sit together in vector space. DLI-best's advantage over E1 shrinks to 9%
  (against 21% for the independent s = 0.1), and HNSW's lead grows to 16×.

## 5. What A10.1 shows
- **Learned routing still helps under a filter, down to 10% selectivity.** DLI-best's F-A advantage over E1 holds at
  s = 1, 0.3 and 0.1 on both workloads; at 3% and below the two arms converge on the exact filtered plan.
- **HNSW dominates filtered search** wherever a decision is possible, including the unfiltered control. Part of that
  lead is Qdrant's unindexed tail (§3); without it, HNSW's lead at s = 1 is larger (R 14.8 and 7.5).
- **DLI-best beats S-LMI/4 when the filter is broad** (s ≥ 0.3), and loses on work at 3%.
- **At s ≤ 0.01 most comparisons cannot be decided,** because the exact plan reaches 0.90 at the cheapest grid point;
  the preregistered grids do not reach below that cost.

## Appendix A. Every confirmatory comparison (R [95% CI], decision)
| Workload | s | Family | Y | Metric | R [95% CI] | Decision |
|---|---|---|---|---|---|---|
| W1 | 1 | F-A | E1 | work | 0.775 [0.767, 0.784] | supported |
| W1 | 1 | F-B | HNSW | work | 4.070 [3.994, 4.141] | worse |
| W1 | 1 | F-B | HNSW | latency | 7.631 [7.614, 7.648] | worse |
| W1 | 1 | F-B | S-LMI/4 | work | 0.240 [0.236, 0.245] | better |
| W1 | 1 | F-B | S-LMI/4 | latency | 1.436 [1.434, 1.439] | worse |
| W1 | 0.3 | F-A | E1 | work | 0.596 [0.590, 0.604] | supported |
| W1 | 0.3 | F-B | HNSW | work | 5.440 [5.347, 5.528] | worse |
| W1 | 0.3 | F-B | HNSW | latency | 3.982 [3.971, 3.992] | worse |
| W1 | 0.3 | F-B | S-LMI/4 | work | 0.308 [0.302, 0.314] | better |
| W1 | 0.3 | F-B | S-LMI/4 | latency | 0.412 [0.411, 0.414] | better |
| W1 | 0.1 | F-A | E1 | work | 0.785 [0.761, 0.810] | supported |
| W1 | 0.1 | F-B | HNSW | work | 5.511 [5.298, 5.748] | worse |
| W1 | 0.1 | F-B | HNSW | latency | 6.972 [6.949, 6.996] | worse |
| W1 | 0.1 | F-B | S-LMI/4 | work | 0.649 [0.625, 0.678] | better |
| W1 | 0.1 | F-B | S-LMI/4 | latency | 1.127 [1.122, 1.135] | worse |
| W1 | 0.03 | F-A | E1 | work | 0.990 [0.979, 1.000] | not supported |
| W1 | 0.03 | F-B | HNSW | work | 8.522 [8.409, 8.619] | worse |
| W1 | 0.03 | F-B | HNSW | latency | 6.394 [6.376, 6.408] | worse |
| W1 | 0.03 | F-B | S-LMI/4 | work | 1.742 [1.691, 1.792] | worse |
| W1 | 0.03 | F-B | S-LMI/4 | latency | 0.803 [0.801, 0.806] | better |
| W1 | 0.01 | F-A | E1 | work | 1.002 [1.000, 1.004] | not decidable (upper bound) |
| W1 | 0.01 | F-B | HNSW | work | 1.865 [1.863, 1.868] | not decidable (upper bound) |
| W1 | 0.01 | F-B | HNSW | latency | 0.888 [0.887, 0.889] | not decidable (upper bound) |
| W1 | 0.01 | F-B | S-LMI/4 | work | 1.034 [1.033, 1.035] | not decidable (upper bound) |
| W1 | 0.01 | F-B | S-LMI/4 | latency | 0.714 [0.713, 0.715] | better |
| W1 | 0.003 | F-A | E1 | work | 1.011 [1.009, 1.012] | not decidable (upper bound) |
| W1 | 0.003 | F-B | HNSW | work | 0.914 [0.913, 0.915] | not decidable (upper bound) |
| W1 | 0.003 | F-B | HNSW | latency | 0.671 [0.670, 0.672] | not decidable (upper bound) |
| W1 | 0.003 | F-B | S-LMI/4 | work | 1.108 [1.107, 1.110] | not decidable (upper bound) |
| W1 | 0.003 | F-B | S-LMI/4 | latency | 0.653 [0.651, 0.654] | better |
| W2 | 1 | F-A | E1 | work | 0.638 [0.631, 0.647] | supported |
| W2 | 1 | F-B | HNSW | work | 1.388 [1.364, 1.415] | worse |
| W2 | 1 | F-B | HNSW | latency | 1.192 [1.189, 1.196] | worse |
| W2 | 1 | F-B | S-LMI/4 | work | 0.192 [0.188, 0.195] | better |
| W2 | 1 | F-B | S-LMI/4 | latency | 0.246 [0.245, 0.247] | better |
| W2 | 0.3 | F-A | E1 | work | 0.475 [0.470, 0.481] | supported |
| W2 | 0.3 | F-B | HNSW | work | 1.473 [1.451, 1.498] | worse |
| W2 | 0.3 | F-B | HNSW | latency | 1.686 [1.681, 1.691] | worse |
| W2 | 0.3 | F-B | S-LMI/4 | work | 0.259 [0.255, 0.263] | better |
| W2 | 0.3 | F-B | S-LMI/4 | latency | 0.323 [0.322, 0.323] | better |
| W2 | 0.1 | F-A | E1 | work | 0.822 [0.813, 0.831] | supported |
| W2 | 0.1 | F-B | HNSW | work | 4.944 [4.878, 5.004] | worse |
| W2 | 0.1 | F-B | HNSW | latency | 3.563 [3.544, 3.728] | worse |
| W2 | 0.1 | F-B | S-LMI/4 | work | 1.161 [1.143, 1.176] | worse |
| W2 | 0.1 | F-B | S-LMI/4 | latency | 0.562 [0.559, 0.588] | better |
| W2 | 0.03 | F-A | E1 | work | 0.989 [0.987, 0.990] | not supported |
| W2 | 0.03 | F-B | HNSW | work | 0.829 [0.828, 0.830] | not decidable (upper bound) |
| W2 | 0.03 | F-B | HNSW | latency | 1.123 [1.116, 1.130] | worse |
| W2 | 0.03 | F-B | S-LMI/4 | work | 1.094 [1.092, 1.096] | worse |
| W2 | 0.03 | F-B | S-LMI/4 | latency | 0.273 [0.272, 0.274] | not decidable (upper bound) |
| W2 | 0.01 | F-A | E1 | work | 1.058 [1.056, 1.059] | not decidable (upper bound) |
| W2 | 0.01 | F-B | HNSW | work | 0.967 [0.965, 0.968] | not decidable (upper bound) |
| W2 | 0.01 | F-B | HNSW | latency | 1.627 [1.624, 1.631] | not decidable (upper bound) |
| W2 | 0.01 | F-B | S-LMI/4 | work | 1.220 [1.218, 1.223] | not decidable (upper bound) |
| W2 | 0.01 | F-B | S-LMI/4 | latency | 0.128 [0.128, 0.129] | not decidable (upper bound) |
