# A8 results: the CLI arms on the primary workloads (PREREGISTRATION.md A8)

Status: **COMPLETE** (2026-12-01).

## Inputs
- **The jobs.** All 36 A8 jobs (CLI, CLI-I and C-CLI × W1 and W2 at 2 seeds, W3 mq / ids / ood at 2 seeds, W4,
  W5).
  - Every job completed with every gate passing (`research/dli/cli/PBS_MANIFEST.json`, `primary_A8`, on the CLI
    branch).
  - **The CLI specification:** Stage B, spec v3, b_max = 500.
- **The baselines.** E1, DLI-best, S-LMI, IVF and HNSW, read from the primary rows.
- **The analysis.** `../a8_analyze.py` (commit `64a7950fd`), run as 8 parts on MetaCentrum (job 26183741).
  - **The estimand:** W@0.90 under G1, the 10,000-resample paired batch-stratified bootstrap (seed 20261204), and
    the Family B rule at 0.95 / 1.05, with the A2 upper-bound rule.
  - **The family:** 204 decisions, with a Bonferroni family size of 204.
  - **Work only.** Latency is not compared (A8.4).
- **The derived data.** `../derived/primary_A8_cli.json`, with every comparison. Its manifest,
  `../derived/primary_A8_cli_manifest.json`, has the storage root replaced by `$ROOT`.
- **Check.** Every comparison is `ok`, and both arms reached 0.90 in every batch (`attained_share` = 1).

## Decisions (counts out of 12 cells)
| X \ Y | E1 | DLI-best | S-LMI | IVF | HNSW | CLI |
|---|---|---|---|---|---|---|
| CLI | 12 better | 12 better | 12 worse | 12 worse | 11 worse, 1 n.d. | — |
| CLI-I | 12 better | 12 better | 12 worse | 12 worse | 11 worse, 1 n.d. | 4 better, 4 equiv., 2 worse, 2 inconcl. |
| C-CLI | 12 better | 12 better | 11 worse, 1 inconcl. | 12 worse | 8 worse, 4 n.d. | 12 better |

"n.d." is not decidable under the A2 upper-bound rule.

## Ratios R(X, Y) (W@0.90 of X over Y; below 1 means X needs less work)
Ranges over the 12 cells:

| X \ Y | E1 | DLI-best | S-LMI | IVF | HNSW |
|---|---|---|---|---|---|
| CLI | 0.17–0.56 | 0.24–0.83 | 2.57–4.21 | 6.2–13.2 | 0.97–26.0 |
| CLI-I | 0.13–0.58 | 0.17–0.90 | 2.61–3.99 | 5.6–12.3 | 1.01–30.5 |
| C-CLI | 0.08–0.30 | 0.11–0.47 | 1.04–2.08 | 2.59–4.54 | 0.59–11.6 |

## Findings
1. **Every CLI arm beats both dynamic baselines, E1 and DLI-best, in every cell.**
   - **The gain is largest under drift (W3):** CLI / DLI-best is 0.24–0.38 on mq and ids, against 0.69–0.83 on W1
     and W2.
   - **C-CLI** needs 0.11–0.47 of DLI-best's work.
2. **Every CLI arm needs more work than the static rebuilt-every-batch S-LMI and IVF.**
   - **CLI** needs 2.6–4.2× S-LMI's work and 6–13× IVF's.
   - **C-CLI narrows the gap to S-LMI** to 1.04–2.1× (one cell, W3 ood seed 20261201, is inconclusive at 1.035),
     and to IVF to 2.6–4.5×.
   - **Why the comparison is lopsided:** S-LMI and IVF retrain from scratch every batch, at the rebuild cost
     recorded in the primary.
3. **C-CLI is better than CLI in all 12 cells** (R 0.34–0.60).
   - **What C-CLI changes:** it replaces the MLP router with nearest-centroid routing over the same buckets.
   - **What it shows:** in Qdrant, at b_max = 500, the router is CLI's main cost.
   - **The label stays.** C-CLI keeps its exploratory label.
4. **Imbalance versus entropy triggering (CLI-I vs CLI) is mixed.**
   - **Better** on W3 ids at both seeds (0.73–0.75), W3 mq seed 20261201 (0.93) and W3 ood seed 20261205 (0.93).
   - **Worse** on W2 seed 20261205 (1.08) and W3 mq seed 20261205 (1.17).
   - **Equivalent or inconclusive elsewhere.**
5. **HNSW (work only).**
   - **Worse in most cells,** by 19–20× on W1 and up to 30× on W3 (CLI-I, mq seed 20261205).
   - **The not-decidable cells** are W2 and W4, the delete-heavy workloads, plus one W3 ids cell. In those cells
     HNSW's work is inflated by Qdrant's unindexed plain-segment tail (RESULTS_PRIMARY.md §3a), not by the graph.
   - **What is not claimed:** that C-CLI is cheaper than HNSW. A9 never reports a work-only verdict against HNSW
     on its own.
6. **Run-to-run reproducibility.** The two W1 "seeds" use the same plan (the W1 same-plan correction), so they
   show how much a rerun of the same input varies:
   - **R(X, E1):**
     - CLI 0.560 and 0.535;
     - CLI-I 0.5347 and 0.5350;
     - C-CLI 0.2245 and 0.2246.
   - **What this shows:**
     - one MLP run in four differed by about 5%;
     - centroid routing is reproducible to about 0.05%.
   - **This is consistent with the PostgreSQL boundary audit** (8 of 13 W3 boundaries differ, including one C-CLI
     boundary). The source is being investigated on the PostgreSQL side.

## Consequence: the CLI-best choice for A9 (A9.4)
- **The scores** (the geometric mean of R(candidate, CLI) over the 12 cells):
  - CLI 1;
  - CLI-I 0.9586;
  - C-CLI 0.4394.
- **The choice:** C-CLI is CLI-best.
- **A9.4b therefore applies.** The standard CLI also runs on the 5 A9 cosine datasets, W1 and W2.
- **Recorded** as the dated A9 note in PREREGISTRATION.md (2026-12-01).
