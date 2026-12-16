# A9 cross-dataset study, results (Qdrant)

**Status: COMPLETE (2026-12-02).** Analysis agreed by two independent analyzers (A9.6d, A9.6e).
- **C1 update (2026-12-05).** Values re-run with the exact 0.90 rule (PREREGISTRATION.md C1, job 26281195) and agreed
  by both analyzers (PostgreSQL side 26296594: 24 rows, 0 mismatches). Only bootstrap quantities of seven imagenet
  rows moved (§ tables: CI bounds by at most 0.2%, dropped resamples 194 → 190, 201 → 198, 870 → 858); no R and no
  decision changed. See `C1_CENSUS_CHECK.md`.
- **Protocol.** [PREREGISTRATION.md](../PREREGISTRATION.md) §A9, with A9.4b, the CLI-best note, A9.6a–e and A7.5.
  Test panels only, G1 gold, W@0.90 (first crossing), R(X, Y) = mean_t W_X / mean_t W_Y over the batches where both
  arms reach 0.90, batch-stratified paired bootstrap (10,000 resamples, seed 20261204), one seed.
- **Datasets** (A9.2): imagenet-align-640 (anchor, 1M subset), arxiv-nomic-768 (drawn, 1M subset),
  landmark-nomic-768 (drawn), coco-nomic-768 (drawn, OOD), DreaMS (domain), agnews-mxbai-1024 (Euclidean) and
  llama-128 (inner product).
- **Arms** (A9.4): E1, DLI-best, HNSW (m = 16), S-LMI/4 (static LMI rebuilt every 4 batches), and on the 5 cosine
  datasets C-CLI (CLI-best, exploratory) and the standard CLI (A9.4b).

## 0. Jobs, gates and analysis
- **Runs.** All 76 primary run jobs and the 8 llama f16q sensitivity jobs (A9.6c) pass every gate, with one
  exception:
  - **landmark W1 S-LMI/4** (job 26183789) was killed by its 24 h walltime in batch 20. Under A7.5 it fails the
    completeness gate. Its batches 0–19 pass the oracle and the other gates (job 26209089), so its comparisons over
    batches 1–19 are **descriptive only**, with the paired arm cut to the same batches. No rerun (A9.4).
  - **agnews W1 E1** failed in its harness (exit 101, not a gate) and was resubmitted once, unchanged (A9.6a,
    job 26190059); the resubmission passed.
- **Analysis.** `../a9/a9_analyze.py` at `82d5cff00` (estimator `../analyze_final.py`), MetaCentrum job 26210329, NumPy
  1.26.4, on the frozen input list (sha256 `78acc083…`). Output: [`../derived/primary_A9.json`](../derived/primary_A9.json)
  (sha256 `4bea05cd…`), 150 comparisons.
- **Agreement (A9.6d).** The independent PostgreSQL-side analyzer first disagreed on 76 rows, all from departures
  on its side (A9.6e). After alignment it was rerun once (job 26211610, postgresql-learned-indexes `6af6c08`):
  every R and interval endpoint (750) agrees to 1e-9 relative, and all 150 decisions and label lists are identical.
  The Qdrant side checked this with its own script. **The rerun was not blind** (A9.6e).
- **Families and decisions** (A9.5, A9.6d):
  - **A9-A** (14 cells): *supported* if R(DLI-best, E1) ≤ 0.90 **and** the 95% CI upper bound is < 1.
  - **A9-B** (56) and **A9-C** (70): *better* if the 95% CI upper bound is < 0.95, *worse* if the lower bound is
    > 1.05, *equivalent* if the CI lies within [0.95, 1.05], otherwise *inconclusive*.
  - **The ordinary 95% CI decides.** The Bonferroni interval (level 1 − 0.05 / family size) is reported beside it
    and never decides.
  - **Descriptive, no decision:** attainment share below 80% (§5); static arm unindexed (A9.6b); killed arm (A7.5).
  - **Upper-bound rule (A2):** when an arm's cheapest grid point already reaches 0.90, its W is an upper bound. A
    decision survives only if moving R in the possible direction cannot change it; otherwise it is *not decidable
    (upper bound)*, and the decision before the rule is shown.
- **What is not claimed** (A9.5): no pooled estimate across datasets and no claim that a finding generalises. The
  three drawn datasets are a random sample of the defined VIBE pool and nothing wider; one dataset per metric speaks
  for that dataset, not the metric; one seed. All three drawn datasets share one embedding model (nomic-768).

## 1. Family A9-A: is DLI-best at least 10% cheaper than E1?
**Supported in 6 of 14 cells** (none of the 2 f16q sensitivity rows).

| Dataset | W1: R [95% CI] | W1 | W2: R [95% CI] | W2 |
|---|---|---|---|---|
| imagenet (anchor) | 1.021 [1.002, 1.041] | not supported | 1.020 [1.018, 1.023] | not supported |
| arxiv | 0.865 [0.858, 0.872] | **supported** | 0.750 [0.743, 0.755] | **supported** |
| landmark | 0.996 [0.988, 1.005] | not supported | 0.806 [0.801, 0.811] | **supported** |
| coco (OOD) | 0.942 [0.933, 0.950] | not supported | 1.008 [0.999, 1.010] | not supported |
| DreaMS | 0.924 [0.915, 0.931] | not supported | 0.615 [0.610, 0.621] | **supported** |
| agnews (Euclidean) | 0.841 [0.833, 0.850] | **supported** | 0.756 [0.750, 0.761] | **supported** |
| llama (inner product) | 1.056 [1.055, 1.056] | not decidable (upper bound) | 1.112 [1.112, 1.112] | not decidable (upper bound) |

- **W2 (constant size, 100% deletes)** supports A in 4 of 7 cells, W1 (insert-only) in 2 of 7.
- **coco W1 and DreaMS W1** are below 1 with CI upper bounds below 1 (DLI-best is cheaper), but their R is above
  the 0.90 bar, so A is *not supported* there. **imagenet** (both workloads) and **coco W2** have R ≥ 1 or a CI
  reaching 1.
- **llama.** DLI-best's cheapest budget already reaches 0.90 in all 20 batches (E1 in 3 of 20 on W1, none on W2), so
  DLI-best's W is an upper bound and R could be lower than shown. Before the A2 rule both cells were *not
  supported*; after it they are *not decidable*.
- **f16q sensitivity (A9.6c).** Both llama decisions are unchanged under the Float16-query gold; R moves by less
  than 1e-4 (W1 1.05566 → 1.05569, W2 1.11211 → 1.11218).

## 2. Family A9-B: DLI-best against HNSW and S-LMI/4 (work and latency)
| Primary decisions (56) | better | worse | not decidable (UB) | descriptive | static arm unindexed | A7.5 |
|---|---:|---:|---:|---:|---:|---:|
| count | 9 | 27 | 8 | 6 | 4 | 2 |

- **Against HNSW: worse wherever decided** (arxiv, landmark, coco, DreaMS and agnews, W1 and W2, work and
  latency; 20 cells). R ranges from 1.14 (arxiv W2 work) to 44.3 (DreaMS W1 work). HNSW's cheapest ef already
  reaches 0.90 in every batch on arxiv, landmark, DreaMS and agnews (and in 9 of 20 on coco W2), so there HNSW's W
  is an upper bound and the true R is larger: *worse* survives A2.
  - **imagenet:** descriptive. HNSW does not reach 0.90 at any budget in batches 1–7 (W1) and 1–5 (W2), so
    attainment is 65% and 75% (< 80%). On the batches where both attain, R is 52 (W1 work) and 39 (W2 work).
  - **llama W1:** descriptive (attainment 4 of 20; HNSW reaches 0.90 only in batches 1–4, where its live set is
    still an unindexed plain segment).
  - **llama W2:** descriptive, static arm unindexed (A9.6b): HNSW and S-LMI/4 are an exact full scan in every
    batch; work R = 1.000.
- **Against S-LMI/4: better on work, mixed on latency.**
  - **Work:** better on arxiv W1/W2, landmark W2, DreaMS W1 and agnews W1/W2 (R 0.15–0.53); **worse on imagenet**
    W1 and W2 (1.41, 1.55).
  - **Latency:** better on arxiv W2, landmark W2 and agnews W2 (R 0.26–0.29); worse on imagenet W1/W2, arxiv W1,
    DreaMS W1 and agnews W1 (1.09–2.51). In the three W1 cells where DLI-best is better on work (arxiv, DreaMS,
    agnews) it is worse on latency; this is reported, not explained, here.
  - **Not decidable (upper bound):** coco W1/W2 and DreaMS W2 (before A2: better on work and latency), llama W1
    (before A2: worse on work, better on latency). S-LMI/4's cheapest budget reaches 0.90 in 3–7 batches there.
  - **landmark W1 (A7.5, batches 1–19, descriptive):** work R 0.270, latency R 0.254.
- **Partially unindexed (A9.6b).** coco W1/W2 and llama W1 carry this label; the per-batch plain-tail fractions are
  in §5. On coco W2 S-LMI/4, a mean 58% of the live set (max 82%) sits in the plain segment.
- **HNSW work and latency agree in direction in every decided cell,** so no work-only verdict against HNSW stands
  alone (§5.2).
- **f16q sensitivity.** Every llama A9-B decision is unchanged. Work R is identical or moves by < 1e-4; latency R
  moves more (W1 vs S-LMI/4: 0.804 → 0.649; W2 vs S-LMI/4: 1.417 → 1.620), which is run-to-run timing variation
  between two sets of runs (A9.6c), in cells that are not decided in either.

## 3. Family A9-C: CLI-best (C-CLI, exploratory) and the standard CLI (work only; cosine datasets)
| Estimand (10 cells each) | better | worse | not decidable (UB) | descriptive | inconclusive | A7.5 |
|---|---:|---:|---:|---:|---:|---:|
| C-CLI vs CLI | 10 | | | | | |
| C-CLI vs DLI-best | 10 | | | | | |
| C-CLI vs S-LMI/4 | 6 | | 3 | | | 1 |
| C-CLI vs HNSW ¹ | 1 | 4 | 3 | 2 | | |
| CLI vs DLI-best | 9 | | | | 1 | |
| CLI vs S-LMI/4 | 5 | 1 | 3 | | | 1 |
| CLI vs HNSW ¹ | | 6 | 2 | 2 | | |

¹ Work only against HNSW: never reported on its own (§5.2; A9-C has no latency).

- **C-CLI is cheaper than both DLI-best and the standard CLI on every cosine dataset:** R(C-CLI, DLI-best)
  0.12–0.52 and R(C-CLI, CLI) 0.22–0.67, all *better* (20 of 20 cells). Against S-LMI/4 it is *better* in 6 of
  10 cells, *not decidable* in 3 and incomplete (A7.5) in 1. It keeps its exploratory label.
- **The standard CLI is cheaper than DLI-best** in 9 of 10 cells (R 0.33–0.80); imagenet W1 is inconclusive
  (1.036 [1.013, 1.056]).
- **Against S-LMI/4:** both CLIs are better wherever decided, except standard CLI on imagenet W1 (worse, 1.37).
- **Against HNSW (work only):** worse on landmark and DreaMS for both CLIs and on arxiv W1 / coco W1 for CLI;
  C-CLI is better on coco W1 (0.587, partially unindexed). Not decidable (upper bound): C-CLI on arxiv W1/W2 and
  coco W2, CLI on arxiv W2 and coco W2 (before A2: better, except C-CLI arxiv W1, inconclusive). imagenet is descriptive (HNSW attainment < 80%).
- **landmark W1 against S-LMI/4 (A7.5, descriptive):** C-CLI 0.045, CLI 0.094.

## 4. Descriptive items (A9.5; definitions A9.6f)
Computed by [`../a9/a9_descriptive.py`](../a9/a9_descriptive.py) at `7f7c5dedd` on MetaCentrum (job 26214503, exit 0; the first
attempt 26214346 crashed while loading inputs and computed nothing). Output: [`../derived/primary_A9_descriptive.json`](../derived/primary_A9_descriptive.json)
(sha256 `5004b57f…`). Inputs: the 76 primary runs of the frozen input list (`78acc083…`), each file checked against its
run's checksum manifest. These items decide nothing.

### 4.1 Difficulty and duplicate queries
- **Relative contrast at k = 100 (RC@100)** is VIBE's difficulty measure: a query's average distance to the dataset
  divided by its distance to its 100th neighbour, read from VIBE's own HDF5 fields. Lower is harder. imagenet's and
  arxiv's values are for VIBE's full dataset, not the 1M subset used here.
- **Duplicates:** test queries whose Float16 rounding is byte-identical to a corpus row, and how many of those rows
  are live per batch (batches 1–20). Scaled copies are not counted.

| Dataset | RC@100 median [p05, p95] | Queries with a byte-identical row (any batch) | Live per batch, W1 / W2 |
|---|---|---|---|
| imagenet | 1.24 [1.16, 1.30] | 0 of 1,000 | 0 / 0 |
| arxiv | 2.21 [1.86, 2.93] | 0 of 1,000 | 0 / 0 |
| landmark | 3.27 [2.11, 7.46] | 0 of 1,000 | 0 / 0 |
| coco | 1.06 [1.05, 1.08] | 0 of 1,000 | 0 / 0 |
| DreaMS | not available (not a VIBE dataset) | 0 of 1,000 | 0 / 0 |
| agnews (L2) | 1.40 [1.29, 1.58] | 7 of 1,000 | 0–7 / 0–2 |
| llama (IP) | not defined (999 of 1000 queries ≤ 0, inner product) | 0 of 1,000 | 0 / 0 |

- **The hardest datasets by RC@100 are coco (1.07), imagenet (1.24) and agnews (1.40);** landmark (3.27) and arxiv
  (2.21) are the easiest. This is an observation: the A9 decisions are not modelled on it.
- **Only agnews has duplicate queries:** 7 of its 1,000 test queries have an identical corpus row, of which at most 7
  (W1) and 2 (W2) are live in a batch. Every other dataset has none.

### 4.2 Maintenance, seconds per batch (batches 1–20)
Native arms: `ingest_seconds` (writes plus settle), as `RESULTS_PRIMARY.md` §4. S-LMI/4 also split into its rebuild
batches (4, 8, 12, 16, 20) and the others. Jobs ran on different nodes, so arm-to-arm differences include node speed.

| Dataset | W | E1 | DLI-best | HNSW | S-LMI/4 (rebuild / other batches) |
|---|---|---|---|---|---|
| imagenet | W1 | 11.7 | 12.8 | 6.7 | 486.9 (1946 / 0.6) |
| imagenet | W2 | 5.4 | 6.8 | 14.8 | 166.5 (663 / 0.8) |
| arxiv | W1 | 14.7 | 16.6 | 10.1 | 405.9 (1622 / 0.6) |
| arxiv | W2 | 4.9 | 6.1 | 8.6 | 125.6 (501 / 0.6) |
| landmark | W1 | 12.9 | 16.0 | 16.3 | 1999.2 (9492 / 1.1) ¹ |
| landmark | W2 | 9.3 | 7.4 | 7.9 | 182.8 (729 / 0.8) |
| coco | W1 | 2.2 | 1.7 | 2.8 | 568.8 (2275 / 0.2) |
| coco | W2 | 1.3 | 2.6 | 2.5 | 23.6 (94 / 0.2) |
| DreaMS | W1 | 5.7 | 4.6 | 4.8 | 564.3 (2256 / 0.5) |
| DreaMS | W2 | 5.1 | 5.3 | 8.9 | 108.7 (433 / 0.5) |
| agnews (L2) | W1 | 16.0 | 16.5 | 10.3 | 534.1 (2135 / 0.5) |
| agnews (L2) | W2 | 3.7 | 4.7 | 8.6 | 202.2 (807 / 0.6) |
| llama (IP) | W1 | 0.7 | 0.7 | 1.3 | 30.6 (122 / 0.1) |
| llama (IP) | W2 | 0.8 | 0.9 | 2.1 | 0.6 (2 / 0.1) |

¹ Killed arm (A7.5): batches 1–19; its rebuild average covers batches 4, 8, 12 and 16.

CLI arms run in their own harness. Their maintenance (`maintenance_seconds`, the CLI's split/recluster/build step)
and their non-evaluation batch time are shown separately and are not comparable column for column with the table
above.

| Dataset | W | C-CLI: maintenance / non-eval s | CLI: maintenance / non-eval s |
|---|---|---|---|
| imagenet | W1 | 87.9 / 122.6 | 306.4 / 310.9 |
| imagenet | W2 | 21.0 / 41.0 | 11.2 / 12.9 |
| arxiv | W1 | 105.8 / 153.6 | 24.1 / 27.4 |
| arxiv | W2 | 1.6 / 13.3 | 1.3 / 3.2 |
| landmark | W1 | 61.0 / 87.2 | 16.1 / 18.2 |
| landmark | W2 | 0.8 / 7.7 | 0.8 / 2.1 |
| coco | W1 | 13.1 / 16.9 | 3.3 / 3.8 |
| coco | W2 | 0.3 / 1.5 | 0.4 / 0.8 |
| DreaMS | W1 | 23.2 / 31.8 | 6.7 / 7.6 |
| DreaMS | W2 | 1.9 / 6.0 | 0.7 / 1.6 |

### 4.3 Index overhead at the last analysis batch, MiB (bytes per live point)
An **estimate** from the recorded topology, as `RESULTS_PRIMARY.md` §4: MLP router, postings and offsets per learned
segment; HNSW links (m = 16) per segment indexed as HNSW; 0 for plain and appendable segments. Vector storage
(2d bytes per live point) is excluded. Not estimated for the CLI arms.

| Dataset | W | E1 | DLI-best | HNSW | S-LMI/4 |
|---|---|---|---|---|---|
| imagenet | W1 | 5.3 (5.6) | 5.3 (5.6) | 133.8 (140.3) | 9.1 (9.6) |
| imagenet | W2 | 1.4 (14.7) | 1.1 (11.6) | 13.4 (140.3) | 5.7 (59.7) |
| arxiv | W1 | 5.5 (5.8) | 5.5 (5.8) | 132.4 (138.9) | 9.2 (9.6) |
| arxiv | W2 | 1.5 (16.1) | 1.2 (12.9) | 12.9 (135.4) | 5.8 (60.3) |
| landmark | W1 | 4.6 (6.3) | 4.6 (6.3) | 101.8 (140.3) | 7.8 (11.2) ¹ |
| landmark | W2 | 1.3 (18.3) | 0.7 (9.9) | 10.2 (140.3) | 5.7 (78.1) |
| coco | W1 | 1.9 (7.0) | 1.9 (7.0) | 37.8 (140.3) | 6.4 (24.0) |
| coco | W2 | 0.5 (19.5) | 0.5 (18.1) | 3.8 (140.3) | 5.4 (202.3) |
| DreaMS | W1 | 3.0 (6.2) | 3.0 (6.2) | 66.8 (140.3) | 7.4 (15.6) |
| DreaMS | W2 | 0.8 (17.2) | 1.2 (26.1) | 6.7 (140.3) | 5.7 (119.5) |
| agnews (L2) | W1 | 5.0 (6.8) | 5.0 (6.8) | 101.6 (138.5) | 8.4 (11.5) |
| agnews (L2) | W2 | 1.6 (21.6) | 0.8 (11.5) | 9.4 (128.0) | 5.8 (78.9) |
| llama (IP) | W1 | 1.2 (4.7) | 1.2 (4.7) | 32.8 (133.9) | 5.9 (23.9) |
| llama (IP) | W2 | 0.2 (8.3) | 0.2 (6.8) | 0.0 (0.0) | 0.0 (0.0) |

¹ Killed arm (A7.5), batch 19; hidden width from the frozen model rule (its `summary.json` was never written).

- **HNSW's graph costs about 128–140 bytes per live point** on every dataset where it is indexed. E1 and DLI-best
  cost 4.7–7.0 bytes per point under W1 and 6.8–26 under W2 (fewer live points carry the same router).
- **llama W2:** HNSW and S-LMI/4 show 0 because neither is ever indexed there (A9.6b).
- **S-LMI/4 maintenance is dominated by its rebuilds:** 94–2,275 s per rebuild batch on the completed runs where it
  indexes (llama W2, never indexed: 2 s), against at most 1.1 s for its other batches; E1, DLI-best and HNSW stay at
  0.7–16.6 s per batch.

## 5. Plain-tail fractions (A9.6b)
Share of the live set in Qdrant's unindexed plain segment after each batch, for the static-arm runs labelled
*partially unindexed* (from `../derived/a9_plain_tail.json`). A9.6b Finding 1: the other 5 datasets leave no plain
tail after any scheduled rebuild. llama W2 (not shown) is unindexed in every batch.

| Run | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| f16q llama W1 HNSW | 1.00 | 1.00 | 1.00 | 1.00 | 0.02 | 0.14 | 0.23 | 0.31 | 0.37 | 0.42 | 0.46 | 0.00 | 0.07 | 0.12 | 0.17 | 0.22 | 0.26 | 0.30 | 0.00 | 0.05 | 0.357 |
| f16q llama W1 S-LMI4 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.10 | 0.18 | 0.25 | 0.30 | 0.35 | 0.39 | 0.43 | 0.46 | 0.00 | 0.05 | 0.10 | 0.14 | 0.18 | 0.497 |
| primary coco W1 HNSW | 0.19 | 0.00 | 0.19 | 0.00 | 0.14 | 0.00 | 0.11 | 0.00 | 0.09 | 0.00 | 0.08 | 0.00 | 0.07 | 0.00 | 0.06 | 0.00 | 0.05 | 0.00 | 0.05 | 0.00 | 0.051 |
| primary coco W1 S-LMI4 | 0.63 | 0.72 | 0.77 | 0.16 | 0.28 | 0.36 | 0.43 | 0.00 | 0.09 | 0.16 | 0.23 | 0.00 | 0.07 | 0.12 | 0.17 | 0.00 | 0.05 | 0.10 | 0.14 | 0.00 | 0.225 |
| primary coco W2 HNSW | 0.19 | 0.00 | 0.31 | 0.00 | 0.31 | 0.00 | 0.31 | 0.00 | 0.31 | 0.00 | 0.31 | 0.00 | 0.31 | 0.00 | 0.31 | 0.00 | 0.31 | 0.00 | 0.31 | 0.00 | 0.149 |
| primary coco W2 S-LMI4 | 0.63 | 0.74 | 0.82 | 0.31 | 0.52 | 0.67 | 0.77 | 0.31 | 0.52 | 0.67 | 0.77 | 0.31 | 0.52 | 0.67 | 0.77 | 0.31 | 0.52 | 0.67 | 0.77 | 0.31 | 0.581 |
| primary llama W1 HNSW | 1.00 | 1.00 | 1.00 | 1.00 | 0.02 | 0.14 | 0.23 | 0.31 | 0.37 | 0.42 | 0.46 | 0.00 | 0.07 | 0.12 | 0.17 | 0.22 | 0.26 | 0.30 | 0.00 | 0.05 | 0.357 |
| primary llama W1 S-LMI4 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.10 | 0.18 | 0.25 | 0.30 | 0.35 | 0.39 | 0.43 | 0.46 | 0.00 | 0.05 | 0.10 | 0.14 | 0.18 | 0.497 |

## 5a. HNSW's unindexed tail on arxiv and agnews (descriptive, post hoc, found 2026-12-16)
*Source: `../derived/a9_hnsw_tail.json`, by [`../a9/a9_hnsw_tail.py`](../a9/a9_hnsw_tail.py), from frozen outputs only.*

- **What prompted it.** The comparison with A9-PG: Qdrant's HNSW scored 7–9 times more vectors than pgvector's on arxiv.
- **Cause.** The same as in RESULTS_PRIMARY.md §3a: the newest rows stay in a plain segment while it is below
  `indexing_threshold` (20,000 KB, about 13,300 rows at 768 × Float16), and every query scans all of them.
- **Correction to the labels.** A9.6b's statement that the other 5 datasets leave no plain tail is about S-LMI/4's
  rebuilds. For **HNSW** it does not hold on arxiv and agnews. Those cells should be read as *partially unindexed* too,
  although Appendix A does not print the label. No decision changes.

| Cell | Batches with a tail (max rows) | Qdrant HNSW, mean W | W − tail | pgvector HNSW, mean W |
|---|---|---:|---:|---:|
| arxiv W1 | 10 of 20 (10,000) | 5,670 | 670 | 733 |
| arxiv W2 | 19 of 20 (6,948) | 5,273 | 622 | 701 |
| coco W1 | 10 of 20 (12,706) | 7,010 | 907 | 1,024 |
| coco W2 | 10 of 20 (8,850) | 4,646 | 438 | 524 |
| agnews W1 | 11 of 20 (9,626) | 4,659 | 617 | 665 |
| agnews W2 | 19 of 20 (6,747) | 6,756 | 608 | 672 |
| landmark W1 / W2 | 0 | 477 / 421 | 477 / 421 | 585 / 535 |
| DreaMS W1 / W2 | 0 | 403 / 449 | 403 / 449 | 435 / 471 |

(imagenet has no tail in the batches compared either.)

- **Work ratios against HNSW, with the tail removed:**

| Cell | DLI-best: Qdrant → without tail (PostgreSQL) | CLI | C-CLI (exploratory) |
|---|---|---|---|
| arxiv W1 | 3.04 → 25.7 (24.0) | 2.32 → 19.6 (18.0) | 1.05 → 8.9 (8.3) |
| arxiv W2 | 1.14 → 9.6 (8.6) | 0.88 → 7.5 (6.4) | 0.59 → 5.0 (4.5) |
| coco W1 | 2.65 → 20.5 (20.3) | 2.14 → 16.5 (13.3) | 0.59 → 4.5 (3.9) |
| coco W2 | 1.91 → 20.3 (18.2) | 0.85 → 9.1 (7.7) | 0.37 → 4.0 (3.1) |
| agnews W1 | 4.25 → 32.1 (—) | — | — |
| agnews W2 | 1.32 → 14.7 (—) | — | — |

- **Latency** shows the tail too. arxiv W1 HNSW p50 is 0.85 ms in batches with a tail and 0.28 ms in those without.
- **Checked in the raw runs.** arxiv W1 batch 2 holds one HNSW segment (180,000 rows) and one plain segment (10,000). The
  same 1,000 queries score on average 10,007 more vectors than in batch 1. On coco W1, batch 3 adds a 12,706-row plain
  segment, and every query scores exactly 12,706 more.
- **Direct counter, all 14 primary HNSW runs.** The harness counts plain-segment scoring separately (`plain_scored`). At ef 30,
  for all 280,000 test queries of batches 1–20, it equals the number of plain rows in that batch's `topology.json`, and
  graph plus plain equals the total. The subtraction above is therefore exact at ef 30, not an estimate.
- **Limits.** This is not a measurement of a fully indexed Qdrant: the tail's rows also contribute to recall, and on coco
  they are up to 31% of the live set. HNSW's W on arxiv and agnews is an upper bound in every batch (A2), in both engines.
- **For the thesis.** The preregistered decisions describe Qdrant as configured. Quote the ratio without the tail beside
  them, and do not present C-CLI or CLI as doing less work than HNSW's graph on any dataset.

## Appendix A. Every comparison
Generated from `../derived/primary_A9.json`. Decisions in bold are *supported*, *better* or *worse*. Notes:
**PU** partially unindexed (plain-tail mean, max over batches 1–20); **UX** static arm unindexed (exact scan);
**A7.5** killed arm, descriptive; **EXP** exploratory (C-CLI); **HW** work only against HNSW, never reported on its
own; **f16q** sensitivity (A9.6c); **UB** number of batches where each arm's W is an upper bound (A2);
**before A2** the decision before the upper-bound rule; **attained** batches where both arms reach 0.90 (< 16 of
20 makes the cell descriptive); **dropped resamples** bootstrap resamples that lost attainment (of 10,000).

### A.1 Family A9-A
| Dataset | W | Variant | X vs Y | Metric | R | 95% CI | Bonferroni CI | Decision | Notes |
|---|---|---|---|---|---:|---|---|---|---|
| imagenet | W1 | primary | DLI-best vs E1 | work | 1.021 | [1.002, 1.041] | [0.993, 1.050] | not supported |  |
| imagenet | W2 | primary | DLI-best vs E1 | work | 1.020 | [1.018, 1.023] | [1.016, 1.024] | not supported |  |
| arxiv | W1 | primary | DLI-best vs E1 | work | 0.865 | [0.858, 0.872] | [0.855, 0.875] | **supported** |  |
| arxiv | W2 | primary | DLI-best vs E1 | work | 0.750 | [0.743, 0.755] | [0.741, 0.758] | **supported** |  |
| landmark | W1 | primary | DLI-best vs E1 | work | 0.996 | [0.988, 1.005] | [0.984, 1.010] | not supported |  |
| landmark | W2 | primary | DLI-best vs E1 | work | 0.806 | [0.801, 0.811] | [0.799, 0.813] | **supported** |  |
| coco | W1 | primary | DLI-best vs E1 | work | 0.942 | [0.933, 0.950] | [0.929, 0.953] | not supported |  |
| coco | W2 | primary | DLI-best vs E1 | work | 1.008 | [0.999, 1.010] | [0.996, 1.013] | not supported |  |
| dreams | W1 | primary | DLI-best vs E1 | work | 0.924 | [0.915, 0.931] | [0.912, 0.935] | not supported |  |
| dreams | W2 | primary | DLI-best vs E1 | work | 0.615 | [0.610, 0.621] | [0.607, 0.624] | **supported** |  |
| agnews (L2) | W1 | primary | DLI-best vs E1 | work | 0.841 | [0.833, 0.850] | [0.829, 0.854] | **supported** |  |
| agnews (L2) | W2 | primary | DLI-best vs E1 | work | 0.756 | [0.750, 0.761] | [0.746, 0.764] | **supported** |  |
| llama (IP) | W1 | primary | DLI-best vs E1 | work | 1.056 | [1.055, 1.056] | [1.055, 1.057] | not decidable (upper bound) | UB DLI-best:20, E1:3; before A2: not supported |
| llama (IP) | W1 | f16q | DLI-best vs E1 | work | 1.056 | [1.055, 1.056] | [1.055, 1.057] | not decidable (upper bound) | f16q; UB DLI-best:20, E1:3; before A2: not supported |
| llama (IP) | W2 | primary | DLI-best vs E1 | work | 1.112 | [1.112, 1.112] | [1.112, 1.112] | not decidable (upper bound) | UB DLI-best:20, E1:0; before A2: not supported |
| llama (IP) | W2 | f16q | DLI-best vs E1 | work | 1.112 | [1.112, 1.112] | [1.112, 1.112] | not decidable (upper bound) | f16q; UB DLI-best:20, E1:0; before A2: not supported |

### A.2 Family A9-B
| Dataset | W | Variant | X vs Y | Metric | R | 95% CI | Bonferroni CI | Decision | Notes |
|---|---|---|---|---|---:|---|---|---|---|
| imagenet | W1 | primary | DLI-best vs HNSW | work | 52.254 | [49.732, 54.513] | [48.244, 56.260] | descriptive | attained 13/20 |
| imagenet | W1 | primary | DLI-best vs HNSW | latency | 45.158 | [44.809, 45.585] | [44.553, 45.861] | descriptive | attained 13/20 |
| imagenet | W1 | primary | DLI-best vs S-LMI4 | work | 1.412 | [1.386, 1.439] | [1.368, 1.458] | **worse** |  |
| imagenet | W1 | primary | DLI-best vs S-LMI4 | latency | 2.088 | [2.086, 2.091] | [2.084, 2.093] | **worse** |  |
| imagenet | W2 | primary | DLI-best vs HNSW | work | 39.411 | [38.011, 41.439] | [37.056, 42.686] | descriptive | attained 15/20; dropped resamples 858 |
| imagenet | W2 | primary | DLI-best vs HNSW | latency | 8.934 | [8.788, 9.038] | [8.717, 9.141] | descriptive | attained 15/20 |
| imagenet | W2 | primary | DLI-best vs S-LMI4 | work | 1.550 | [1.540, 1.559] | [1.531, 1.564] | **worse** |  |
| imagenet | W2 | primary | DLI-best vs S-LMI4 | latency | 1.088 | [1.087, 1.089] | [1.086, 1.089] | **worse** |  |
| arxiv | W1 | primary | DLI-best vs HNSW | work | 3.036 | [2.998, 3.078] | [2.972, 3.109] | **worse** | UB DLI-best:0, HNSW:20 |
| arxiv | W1 | primary | DLI-best vs HNSW | latency | 10.571 | [10.534, 10.613] | [10.507, 10.644] | **worse** | UB DLI-best:0, HNSW:20 |
| arxiv | W1 | primary | DLI-best vs S-LMI4 | work | 0.242 | [0.239, 0.245] | [0.237, 0.247] | **better** |  |
| arxiv | W1 | primary | DLI-best vs S-LMI4 | latency | 1.330 | [1.326, 1.335] | [1.323, 1.338] | **worse** |  |
| arxiv | W2 | primary | DLI-best vs HNSW | work | 1.136 | [1.121, 1.148] | [1.110, 1.158] | **worse** | UB DLI-best:0, HNSW:20 |
| arxiv | W2 | primary | DLI-best vs HNSW | latency | 3.882 | [3.873, 3.891] | [3.866, 3.897] | **worse** | UB DLI-best:0, HNSW:20 |
| arxiv | W2 | primary | DLI-best vs S-LMI4 | work | 0.155 | [0.153, 0.157] | [0.151, 0.158] | **better** |  |
| arxiv | W2 | primary | DLI-best vs S-LMI4 | latency | 0.255 | [0.254, 0.256] | [0.254, 0.256] | **better** |  |
| landmark | W1 | primary | DLI-best vs HNSW | work | 31.390 | [31.120, 31.688] | [30.924, 31.883] | **worse** | UB DLI-best:0, HNSW:20 |
| landmark | W1 | primary | DLI-best vs HNSW | latency | 11.941 | [11.894, 11.985] | [11.866, 12.014] | **worse** | UB DLI-best:0, HNSW:20 |
| landmark | W1 | primary | DLI-best vs S-LMI4 | work | 0.270 | [0.267, 0.273] | [0.266, 0.274] | — (A7.5) | A7.5 (batches 1–19) |
| landmark | W1 | primary | DLI-best vs S-LMI4 | latency | 0.254 | [0.253, 0.254] | [0.252, 0.255] | — (A7.5) | A7.5 (batches 1–19) |
| landmark | W2 | primary | DLI-best vs HNSW | work | 15.808 | [15.714, 15.901] | [15.650, 15.966] | **worse** | UB DLI-best:0, HNSW:20 |
| landmark | W2 | primary | DLI-best vs HNSW | latency | 9.306 | [9.269, 9.337] | [9.248, 9.359] | **worse** | UB DLI-best:0, HNSW:20 |
| landmark | W2 | primary | DLI-best vs S-LMI4 | work | 0.228 | [0.226, 0.229] | [0.225, 0.230] | **better** |  |
| landmark | W2 | primary | DLI-best vs S-LMI4 | latency | 0.266 | [0.266, 0.267] | [0.265, 0.267] | **better** |  |
| coco | W1 | primary | DLI-best vs HNSW | work | 2.654 | [2.595, 2.709] | [2.564, 2.749] | **worse** | PU (plain tail mean 0.051, max 0.191) |
| coco | W1 | primary | DLI-best vs HNSW | latency | 5.375 | [5.365, 5.389] | [5.357, 5.400] | **worse** | PU (plain tail mean 0.051, max 0.191) |
| coco | W1 | primary | DLI-best vs S-LMI4 | work | 0.508 | [0.497, 0.518] | [0.491, 0.525] | not decidable (upper bound) | PU (plain tail mean 0.225, max 0.774); UB DLI-best:0, S-LMI4:3; before A2: better |
| coco | W1 | primary | DLI-best vs S-LMI4 | latency | 0.578 | [0.577, 0.579] | [0.576, 0.580] | not decidable (upper bound) | PU (plain tail mean 0.225, max 0.774); UB DLI-best:0, S-LMI4:3; before A2: better |
| coco | W2 | primary | DLI-best vs HNSW | work | 1.915 | [1.881, 1.942] | [1.861, 1.959] | **worse** | PU (plain tail mean 0.149, max 0.313); UB DLI-best:0, HNSW:9 |
| coco | W2 | primary | DLI-best vs HNSW | latency | 4.775 | [4.755, 4.791] | [4.742, 4.804] | **worse** | PU (plain tail mean 0.149, max 0.313); UB DLI-best:0, HNSW:9 |
| coco | W2 | primary | DLI-best vs S-LMI4 | work | 0.381 | [0.375, 0.387] | [0.371, 0.390] | not decidable (upper bound) | PU (plain tail mean 0.581, max 0.824); UB DLI-best:0, S-LMI4:5; before A2: better |
| coco | W2 | primary | DLI-best vs S-LMI4 | latency | 0.446 | [0.444, 0.447] | [0.443, 0.449] | not decidable (upper bound) | PU (plain tail mean 0.581, max 0.824); UB DLI-best:0, S-LMI4:5; before A2: better |
| dreams | W1 | primary | DLI-best vs HNSW | work | 44.293 | [43.548, 44.992] | [43.072, 45.507] | **worse** | UB DLI-best:0, HNSW:20 |
| dreams | W1 | primary | DLI-best vs HNSW | latency | 33.987 | [33.789, 34.177] | [33.677, 34.296] | **worse** | UB DLI-best:0, HNSW:20 |
| dreams | W1 | primary | DLI-best vs S-LMI4 | work | 0.525 | [0.515, 0.534] | [0.509, 0.540] | **better** |  |
| dreams | W1 | primary | DLI-best vs S-LMI4 | latency | 2.511 | [2.504, 2.517] | [2.501, 2.521] | **worse** |  |
| dreams | W2 | primary | DLI-best vs HNSW | work | 12.989 | [12.863, 13.138] | [12.779, 13.239] | **worse** | UB DLI-best:0, HNSW:20 |
| dreams | W2 | primary | DLI-best vs HNSW | latency | 8.661 | [8.626, 8.701] | [8.602, 8.729] | **worse** | UB DLI-best:0, HNSW:20 |
| dreams | W2 | primary | DLI-best vs S-LMI4 | work | 0.306 | [0.302, 0.309] | [0.300, 0.312] | not decidable (upper bound) | UB DLI-best:0, S-LMI4:5; before A2: better |
| dreams | W2 | primary | DLI-best vs S-LMI4 | latency | 0.408 | [0.407, 0.409] | [0.406, 0.410] | not decidable (upper bound) | UB DLI-best:0, S-LMI4:5; before A2: better |
| agnews (L2) | W1 | primary | DLI-best vs HNSW | work | 4.250 | [4.193, 4.326] | [4.153, 4.374] | **worse** | UB DLI-best:0, HNSW:20 |
| agnews (L2) | W1 | primary | DLI-best vs HNSW | latency | 7.325 | [7.303, 7.345] | [7.288, 7.361] | **worse** | UB DLI-best:0, HNSW:20 |
| agnews (L2) | W1 | primary | DLI-best vs S-LMI4 | work | 0.362 | [0.357, 0.368] | [0.354, 0.373] | **better** |  |
| agnews (L2) | W1 | primary | DLI-best vs S-LMI4 | latency | 1.349 | [1.346, 1.351] | [1.344, 1.354] | **worse** |  |
| agnews (L2) | W2 | primary | DLI-best vs HNSW | work | 1.323 | [1.308, 1.336] | [1.299, 1.347] | **worse** | UB DLI-best:0, HNSW:20 |
| agnews (L2) | W2 | primary | DLI-best vs HNSW | latency | 2.775 | [2.769, 2.780] | [2.765, 2.784] | **worse** | UB DLI-best:0, HNSW:20 |
| agnews (L2) | W2 | primary | DLI-best vs S-LMI4 | work | 0.301 | [0.298, 0.304] | [0.296, 0.307] | **better** |  |
| agnews (L2) | W2 | primary | DLI-best vs S-LMI4 | latency | 0.285 | [0.285, 0.286] | [0.285, 0.286] | **better** |  |
| llama (IP) | W1 | primary | DLI-best vs HNSW | work | 0.998 | [0.998, 0.998] | [0.998, 0.998] | descriptive | PU (plain tail mean 0.357, max 1.000); UB DLI-best:4, HNSW:4; attained 4/20 |
| llama (IP) | W1 | primary | DLI-best vs HNSW | latency | 1.666 | [1.665, 1.667] | [1.665, 1.667] | descriptive | PU (plain tail mean 0.357, max 1.000); UB DLI-best:4, HNSW:4; attained 4/20 |
| llama (IP) | W1 | primary | DLI-best vs S-LMI4 | work | 1.479 | [1.473, 1.486] | [1.469, 1.491] | not decidable (upper bound) | PU (plain tail mean 0.497, max 1.000); UB DLI-best:20, S-LMI4:7; before A2: worse |
| llama (IP) | W1 | primary | DLI-best vs S-LMI4 | latency | 0.804 | [0.802, 0.806] | [0.801, 0.807] | not decidable (upper bound) | PU (plain tail mean 0.497, max 1.000); UB DLI-best:20, S-LMI4:7; before A2: better |
| llama (IP) | W1 | f16q | DLI-best vs HNSW | work | 0.998 | [0.998, 0.998] | [0.998, 0.998] | descriptive | f16q; PU (plain tail mean 0.357, max 1.000); UB DLI-best:4, HNSW:4; attained 4/20 |
| llama (IP) | W1 | f16q | DLI-best vs HNSW | latency | 1.743 | [1.742, 1.745] | [1.741, 1.745] | descriptive | f16q; PU (plain tail mean 0.357, max 1.000); UB DLI-best:4, HNSW:4; attained 4/20 |
| llama (IP) | W1 | f16q | DLI-best vs S-LMI4 | work | 1.479 | [1.473, 1.486] | [1.469, 1.491] | not decidable (upper bound) | f16q; PU (plain tail mean 0.497, max 1.000); UB DLI-best:20, S-LMI4:7; before A2: worse |
| llama (IP) | W1 | f16q | DLI-best vs S-LMI4 | latency | 0.649 | [0.647, 0.652] | [0.645, 0.654] | not decidable (upper bound) | f16q; PU (plain tail mean 0.497, max 1.000); UB DLI-best:20, S-LMI4:7; before A2: better |
| llama (IP) | W2 | primary | DLI-best vs HNSW | work | 1.000 | [1.000, 1.000] | [1.000, 1.000] | descriptive (static arm unindexed) | UX; UB DLI-best:20, HNSW:20 |
| llama (IP) | W2 | primary | DLI-best vs HNSW | latency | 1.694 | [1.694, 1.695] | [1.694, 1.695] | descriptive (static arm unindexed) | UX; UB DLI-best:20, HNSW:20 |
| llama (IP) | W2 | primary | DLI-best vs S-LMI4 | work | 1.000 | [1.000, 1.000] | [1.000, 1.000] | descriptive (static arm unindexed) | UX; UB DLI-best:20, S-LMI4:20 |
| llama (IP) | W2 | primary | DLI-best vs S-LMI4 | latency | 1.417 | [1.416, 1.417] | [1.416, 1.417] | descriptive (static arm unindexed) | UX; UB DLI-best:20, S-LMI4:20 |
| llama (IP) | W2 | f16q | DLI-best vs HNSW | work | 1.000 | [1.000, 1.000] | [1.000, 1.000] | descriptive (static arm unindexed) | f16q; UX; UB DLI-best:20, HNSW:20 |
| llama (IP) | W2 | f16q | DLI-best vs HNSW | latency | 1.786 | [1.786, 1.787] | [1.785, 1.788] | descriptive (static arm unindexed) | f16q; UX; UB DLI-best:20, HNSW:20 |
| llama (IP) | W2 | f16q | DLI-best vs S-LMI4 | work | 1.000 | [1.000, 1.000] | [1.000, 1.000] | descriptive (static arm unindexed) | f16q; UX; UB DLI-best:20, S-LMI4:20 |
| llama (IP) | W2 | f16q | DLI-best vs S-LMI4 | latency | 1.620 | [1.619, 1.620] | [1.619, 1.621] | descriptive (static arm unindexed) | f16q; UX; UB DLI-best:20, S-LMI4:20 |

### A.3 Family A9-C
| Dataset | W | Variant | X vs Y | Metric | R | 95% CI | Bonferroni CI | Decision | Notes |
|---|---|---|---|---|---:|---|---|---|---|
| imagenet | W1 | primary | C-CLI vs CLI | work | 0.222 | [0.217, 0.229] | [0.212, 0.234] | **better** | EXP; dropped resamples 190 |
| imagenet | W1 | primary | C-CLI vs DLI-best | work | 0.185 | [0.179, 0.191] | [0.175, 0.195] | **better** | EXP |
| imagenet | W1 | primary | C-CLI vs HNSW | work | 4.730 | [4.540, 4.892] | [4.425, 5.024] | descriptive | EXP; HW; attained 13/20 |
| imagenet | W1 | primary | C-CLI vs S-LMI4 | work | 0.261 | [0.255, 0.268] | [0.251, 0.274] | **better** | EXP |
| imagenet | W1 | primary | CLI vs DLI-best | work | 1.036 | [1.013, 1.056] | [1.000, 1.070] | inconclusive | dropped resamples 190 |
| imagenet | W1 | primary | CLI vs HNSW | work | 53.218 | [50.368, 55.530] | [48.627, 57.604] | descriptive | HW; attained 9/20; dropped resamples 198 |
| imagenet | W1 | primary | CLI vs S-LMI4 | work | 1.373 | [1.349, 1.395] | [1.335, 1.410] | **worse** | dropped resamples 190 |
| imagenet | W2 | primary | C-CLI vs CLI | work | 0.335 | [0.329, 0.342] | [0.326, 0.347] | **better** | EXP |
| imagenet | W2 | primary | C-CLI vs DLI-best | work | 0.183 | [0.179, 0.188] | [0.176, 0.191] | **better** | EXP |
| imagenet | W2 | primary | C-CLI vs HNSW | work | 4.530 | [4.381, 4.727] | [4.268, 4.867] | descriptive | EXP; HW; attained 15/20; dropped resamples 858 |
| imagenet | W2 | primary | C-CLI vs S-LMI4 | work | 0.284 | [0.278, 0.291] | [0.274, 0.295] | **better** | EXP |
| imagenet | W2 | primary | CLI vs DLI-best | work | 0.547 | [0.539, 0.554] | [0.533, 0.560] | **better** |  |
| imagenet | W2 | primary | CLI vs HNSW | work | 18.530 | [17.891, 19.407] | [17.490, 20.037] | descriptive | HW; attained 15/20; dropped resamples 858 |
| imagenet | W2 | primary | CLI vs S-LMI4 | work | 0.848 | [0.837, 0.857] | [0.830, 0.864] | **better** |  |
| arxiv | W1 | primary | C-CLI vs CLI | work | 0.454 | [0.449, 0.462] | [0.444, 0.467] | **better** | EXP |
| arxiv | W1 | primary | C-CLI vs DLI-best | work | 0.347 | [0.342, 0.352] | [0.339, 0.357] | **better** | EXP |
| arxiv | W1 | primary | C-CLI vs HNSW | work | 1.054 | [1.036, 1.075] | [1.022, 1.090] | not decidable (upper bound) | EXP; HW; UB C-CLI:0, HNSW:20; before A2: inconclusive |
| arxiv | W1 | primary | C-CLI vs S-LMI4 | work | 0.084 | [0.082, 0.086] | [0.081, 0.087] | **better** | EXP |
| arxiv | W1 | primary | CLI vs DLI-best | work | 0.764 | [0.754, 0.772] | [0.746, 0.781] | **better** |  |
| arxiv | W1 | primary | CLI vs HNSW | work | 2.319 | [2.280, 2.355] | [2.254, 2.381] | **worse** | HW; UB CLI:0, HNSW:20 |
| arxiv | W1 | primary | CLI vs S-LMI4 | work | 0.184 | [0.181, 0.187] | [0.180, 0.189] | **better** |  |
| arxiv | W2 | primary | C-CLI vs CLI | work | 0.668 | [0.662, 0.673] | [0.658, 0.676] | **better** | EXP |
| arxiv | W2 | primary | C-CLI vs DLI-best | work | 0.519 | [0.514, 0.524] | [0.511, 0.528] | **better** | EXP |
| arxiv | W2 | primary | C-CLI vs HNSW | work | 0.589 | [0.582, 0.596] | [0.576, 0.600] | not decidable (upper bound) | EXP; HW; UB C-CLI:0, HNSW:20; before A2: better |
| arxiv | W2 | primary | C-CLI vs S-LMI4 | work | 0.080 | [0.079, 0.081] | [0.079, 0.082] | **better** | EXP |
| arxiv | W2 | primary | CLI vs DLI-best | work | 0.776 | [0.770, 0.784] | [0.765, 0.789] | **better** |  |
| arxiv | W2 | primary | CLI vs HNSW | work | 0.882 | [0.872, 0.891] | [0.866, 0.898] | not decidable (upper bound) | HW; UB CLI:0, HNSW:20; before A2: better |
| arxiv | W2 | primary | CLI vs S-LMI4 | work | 0.120 | [0.119, 0.122] | [0.118, 0.122] | **better** |  |
| landmark | W1 | primary | C-CLI vs CLI | work | 0.475 | [0.468, 0.482] | [0.463, 0.487] | **better** | EXP |
| landmark | W1 | primary | C-CLI vs DLI-best | work | 0.168 | [0.165, 0.171] | [0.163, 0.173] | **better** | EXP |
| landmark | W1 | primary | C-CLI vs HNSW | work | 5.277 | [5.181, 5.372] | [5.116, 5.449] | **worse** | EXP; HW; UB C-CLI:0, HNSW:20 |
| landmark | W1 | primary | C-CLI vs S-LMI4 | work | 0.045 | [0.044, 0.046] | [0.044, 0.047] | — (A7.5) | A7.5 (batches 1–19); EXP |
| landmark | W1 | primary | CLI vs DLI-best | work | 0.354 | [0.349, 0.359] | [0.345, 0.363] | **better** |  |
| landmark | W1 | primary | CLI vs HNSW | work | 11.112 | [10.914, 11.318] | [10.786, 11.458] | **worse** | HW; UB CLI:0, HNSW:20 |
| landmark | W1 | primary | CLI vs S-LMI4 | work | 0.094 | [0.092, 0.096] | [0.091, 0.097] | — (A7.5) | A7.5 (batches 1–19) |
| landmark | W2 | primary | C-CLI vs CLI | work | 0.595 | [0.588, 0.602] | [0.584, 0.607] | **better** | EXP |
| landmark | W2 | primary | C-CLI vs DLI-best | work | 0.257 | [0.254, 0.260] | [0.252, 0.262] | **better** | EXP |
| landmark | W2 | primary | C-CLI vs HNSW | work | 4.069 | [4.009, 4.122] | [3.970, 4.161] | **worse** | EXP; HW; UB C-CLI:0, HNSW:20 |
| landmark | W2 | primary | C-CLI vs S-LMI4 | work | 0.059 | [0.058, 0.059] | [0.057, 0.060] | **better** | EXP |
| landmark | W2 | primary | CLI vs DLI-best | work | 0.433 | [0.427, 0.438] | [0.422, 0.442] | **better** |  |
| landmark | W2 | primary | CLI vs HNSW | work | 6.838 | [6.729, 6.942] | [6.646, 7.025] | **worse** | HW; UB CLI:0, HNSW:20 |
| landmark | W2 | primary | CLI vs S-LMI4 | work | 0.098 | [0.097, 0.100] | [0.096, 0.101] | **better** |  |
| coco | W1 | primary | C-CLI vs CLI | work | 0.275 | [0.269, 0.281] | [0.265, 0.285] | **better** | EXP |
| coco | W1 | primary | C-CLI vs DLI-best | work | 0.221 | [0.217, 0.226] | [0.215, 0.228] | **better** | EXP |
| coco | W1 | primary | C-CLI vs HNSW | work | 0.587 | [0.575, 0.601] | [0.566, 0.611] | **better** | PU (plain tail mean 0.051, max 0.191); EXP; HW |
| coco | W1 | primary | C-CLI vs S-LMI4 | work | 0.112 | [0.110, 0.115] | [0.108, 0.117] | not decidable (upper bound) | PU (plain tail mean 0.225, max 0.774); EXP; UB C-CLI:0, S-LMI4:3; before A2: better |
| coco | W1 | primary | CLI vs DLI-best | work | 0.804 | [0.790, 0.821] | [0.779, 0.833] | **better** |  |
| coco | W1 | primary | CLI vs HNSW | work | 2.135 | [2.087, 2.185] | [2.050, 2.230] | **worse** | PU (plain tail mean 0.051, max 0.191); HW |
| coco | W1 | primary | CLI vs S-LMI4 | work | 0.408 | [0.400, 0.417] | [0.394, 0.424] | not decidable (upper bound) | PU (plain tail mean 0.225, max 0.774); UB CLI:0, S-LMI4:3; before A2: better |
| coco | W2 | primary | C-CLI vs CLI | work | 0.437 | [0.429, 0.443] | [0.424, 0.448] | **better** | EXP |
| coco | W2 | primary | C-CLI vs DLI-best | work | 0.194 | [0.190, 0.199] | [0.187, 0.201] | **better** | EXP |
| coco | W2 | primary | C-CLI vs HNSW | work | 0.372 | [0.364, 0.379] | [0.359, 0.384] | not decidable (upper bound) | PU (plain tail mean 0.149, max 0.313); EXP; HW; UB C-CLI:0, HNSW:9; before A2: better |
| coco | W2 | primary | C-CLI vs S-LMI4 | work | 0.074 | [0.073, 0.076] | [0.071, 0.077] | not decidable (upper bound) | PU (plain tail mean 0.581, max 0.824); EXP; UB C-CLI:0, S-LMI4:5; before A2: better |
| coco | W2 | primary | CLI vs DLI-best | work | 0.445 | [0.438, 0.454] | [0.433, 0.460] | **better** |  |
| coco | W2 | primary | CLI vs HNSW | work | 0.852 | [0.837, 0.868] | [0.827, 0.882] | not decidable (upper bound) | PU (plain tail mean 0.149, max 0.313); HW; UB CLI:0, HNSW:9; before A2: better |
| coco | W2 | primary | CLI vs S-LMI4 | work | 0.170 | [0.167, 0.173] | [0.165, 0.176] | not decidable (upper bound) | PU (plain tail mean 0.581, max 0.824); UB CLI:0, S-LMI4:5; before A2: better |
| dreams | W1 | primary | C-CLI vs CLI | work | 0.361 | [0.353, 0.369] | [0.348, 0.375] | **better** | EXP |
| dreams | W1 | primary | C-CLI vs DLI-best | work | 0.120 | [0.117, 0.123] | [0.115, 0.125] | **better** | EXP |
| dreams | W1 | primary | C-CLI vs HNSW | work | 5.309 | [5.189, 5.442] | [5.101, 5.538] | **worse** | EXP; HW; UB C-CLI:0, HNSW:20 |
| dreams | W1 | primary | C-CLI vs S-LMI4 | work | 0.063 | [0.061, 0.065] | [0.060, 0.066] | **better** | EXP |
| dreams | W1 | primary | CLI vs DLI-best | work | 0.332 | [0.325, 0.340] | [0.319, 0.345] | **better** |  |
| dreams | W1 | primary | CLI vs HNSW | work | 14.725 | [14.354, 15.102] | [14.058, 15.358] | **worse** | HW; UB CLI:0, HNSW:20 |
| dreams | W1 | primary | CLI vs S-LMI4 | work | 0.174 | [0.170, 0.179] | [0.166, 0.182] | **better** |  |
| dreams | W2 | primary | C-CLI vs CLI | work | 0.623 | [0.611, 0.633] | [0.604, 0.640] | **better** | EXP |
| dreams | W2 | primary | C-CLI vs DLI-best | work | 0.437 | [0.427, 0.444] | [0.420, 0.451] | **better** | EXP |
| dreams | W2 | primary | C-CLI vs HNSW | work | 5.675 | [5.529, 5.793] | [5.439, 5.896] | **worse** | EXP; HW; UB C-CLI:0, HNSW:20 |
| dreams | W2 | primary | C-CLI vs S-LMI4 | work | 0.134 | [0.130, 0.137] | [0.128, 0.139] | not decidable (upper bound) | EXP; UB C-CLI:0, S-LMI4:5; before A2: better |
| dreams | W2 | primary | CLI vs DLI-best | work | 0.701 | [0.691, 0.710] | [0.684, 0.717] | **better** |  |
| dreams | W2 | primary | CLI vs HNSW | work | 9.103 | [8.963, 9.232] | [8.878, 9.330] | **worse** | HW; UB CLI:0, HNSW:20 |
| dreams | W2 | primary | CLI vs S-LMI4 | work | 0.214 | [0.211, 0.218] | [0.208, 0.220] | not decidable (upper bound) | UB CLI:0, S-LMI4:5; before A2: better |
