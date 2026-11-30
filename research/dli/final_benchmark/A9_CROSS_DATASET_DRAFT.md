# Draft: final-benchmark amendment A9, the cross-dataset study

**Status: DRAFT (2026-11-30), for the author to freeze.** No A9 data exists: no VIBE dataset has been downloaded,
planned or run. Once frozen, it is recorded in `PREREGISTRATION.md` as A9. Points marked **[DECIDE]** are the
author's.

## A9.1 Question
- **The question.** Do the primary's findings hold beyond the SISAP23 LAION CLIP-768 corpus?
- **The findings tested:**
  - Family A: DLI-best needs at least 10% less work than E1 at Recall@30 = 0.90;
  - Family B: DLI-best against HNSW, the only baseline cheap enough to run here.
- **Why.** The primary claims nothing for datasets that were not run (§1). The supervisor suggested the VIBE
  datasets (vector-index-bench.github.io), which Plhák 2026 also used.
- **What it can claim:** per dataset, on one seed, at about 0.7–1M vectors. It makes no pooled claim across datasets
  and no claim about unrun scales.

## A9.2 Datasets (VIBE, Hugging Face `vector-index-bench/vibe`, HDF5)
| Dataset | n (VIBE) | Dim | Modality | Queries | Why |
|---|---|---|---|---|---|
| `arxiv-nomic-768-normalized` | 1,344,643 | 768 | text | in-distribution | text, same dimension as LAION |
| `landmark-dino-768-cosine` | 760,757 | 768 | image, self-supervised | in-distribution | a different image model family |
| `yahoo-minilm-384-normalized` | 677,305 | 384 | text, small model | in-distribution | half the dimension |
| `laion-clip-512-normalized` | 1,000,448 | 512 | text → image | **out-of-distribution** | the OOD fragility of [ES §5.0.1], on natural OOD queries |

- **The n values** are from VIBE's `data-info.parquet`, read on 2026-11-30.
- **Why only cosine and normalised datasets with dimension divisible by 32.**
  - G1 gold (§2.3) models Qdrant's AVX Cosine preprocessing, and that model covers only dimensions divisible by 32
    (`fb_plan.py`, no scalar tail).
  - This excludes `glove-200-cosine` and `yandex-200-cosine`, which were considered.
  - It also excludes the Euclidean and inner-product datasets, and the 5–49M-row ones for cost.
- **[DECIDE] arxiv's size.**
  - **Option (a), recommended:** a uniform random 1,000,000-row subset (seed 20261208), so that every job fits 24 h.
  - **Option (b):** all 1,344,643 rows. DLI-best W1 projects to about 10–11 h on a fast node and about 21 h on a
    zenon node, which is close to the limit.
- **Storage.** Rows are converted from Float32 to Float16 in HDF5 order (or subset order), with no normalisation
  beyond Qdrant's own. The same Float16 file serves the corpus and the planner. Each converted file's SHA-256 is
  recorded before any plan is built.
- **Raw data stays on MetaCentrum.** Nothing is copied to the local machine.

## A9.3 Queries and gold
- **Test panel.** 1,000 queries sampled with seed 20261207, without replacement, from the dataset's own VIBE query
  set (all of them, if it has fewer).
  - **No leakage:** these queries were never inserted, and none was used in any selection.
  - **There is no validation panel,** because nothing is selected: every configuration is fixed (A9.4).
- **Gold.** G1 as in §2.3:
  - stored-representation gold with the tie set;
  - ε = d · 2⁻²⁴, scaled to each dataset's dimension;
  - the oracle check (bytes read back from Qdrant vector storage) after the first and the last batch.
- **An extra known-answer gate.** Where W1 inserts the whole dataset (every option except arxiv (a)), the final
  batch's G1 top-30 is checked against VIBE's published neighbours, if the file gives at least 30. The required
  mean overlap is ≥ 0.99. A miss is a failed gate, and it is investigated, not tuned.

## A9.4 Workloads and arms
- **Workloads.** W1 insert-only and W2 constant-R, built by the primary's planner, 1 + 20 batches, plan seed
  **20261206**. Each dataset's row count replaces 1M.
  - **W3 (Shift) is left out:** its k-means drift construction is specific to the primary, and too costly here.
  - **The OOD dataset** carries the distribution-shift question instead.
- **Arms, all frozen as in the primary:**
  - **E1** (§3.1);
  - **DLI-best** (§3.1);
  - **HNSW** with m = 16 (§3.3, and A2 for the ef floor).
- **Not run:**
  - **S-LMI and IVF:** their per-batch rebuilds take 11–20 h on W1 at 1M, and up to about 2× more on zenon nodes,
    which breaks the 24 h rule.
    - **[DECIDE] Optional:** S-LMI on W1 only, with a 24 h request and A7.5 governing a killed job. That would be 4
      more jobs.
  - **CLI:** its Stage B harness assumes 768 dimensions, and its primary results are pending. A CLI arm may join
    only by a later amendment frozen before any A9 data.
- **Jobs:** 4 plan jobs (conversion, plan and gold), then 4 datasets × 2 workloads × 3 arms = **24 run jobs**.
  - **Walltime:** 24 h each, and 12 h for W2.
  - **No extensions and no resumes.** A7.5 governs a killed job.

## A9.5 Estimands and decisions
- **The metric.** W@0.90 under G1 (§4), first crossing; R(X, Y) = mean_t W_X(t) / mean_t W_Y(t). The CIs come from
  the §5 batch-stratified paired bootstrap (10,000 resamples, seed 20261204).
- **Family A9-A (hypothesis, 8 decisions: 4 datasets × W1, W2).** The §5.1 rule, unchanged: A is **supported** in a
  (dataset, workload) cell if R(DLI-best, E1) ≤ 0.90 and the 95% CI upper bound is < 1.
- **Family A9-B (no direction).** DLI-best against HNSW, with the §5.2 rule unchanged: better, equivalent, worse or
  inconclusive, at a 0.95 / 1.05 margin, on work **and** latency. As in the primary, a work-only verdict against
  HNSW is never reported on its own.
- **Reporting.**
  - **Per cell:** the decision, the count of supported cells out of 8, and Bonferroni-adjusted intervals as in §5.
  - **No pooled estimate,** and no claim that the finding "generalises" beyond the 4 datasets.
  - **Single seed:** stated as a limit.
- **Descriptive, not decided:**
  - maintenance seconds per batch and estimated index overhead (as `RESULTS_PRIMARY.md` §4);
  - each dataset's difficulty, from VIBE's local relative contrast if available;
  - the share of queries with an exact duplicate in the live set.

## A9.6 Gates per job (as §6, plus A9.3)
- **Inputs:** the converted-file SHA-256, the plan's file hashes, and the query-sample hash.
- **During and after the run:**
  - unit tests in the job;
  - the oracle read-back;
  - completeness;
  - the G1 known answer at the exhaustive budget;
  - monotone work;
  - the VIBE neighbour check where it applies.
- **Hardware:** the oracle fails on a node without AVX and FMA (§2.3), as in the primary.
- **A failed gate** is reported, never silently rerun.

## A9.7 Engineering before any A9 data (none of it reads test results)
1. **HDF5 → Float16 converter, run on MetaCentrum.** It records n, d, the SHA-256 and the query count, and does the
   arxiv subsetting if the author chooses option (a).
2. **Remove the 768-dimension constants:**
   - `emma_path/phase3_plan.py` and `fb_plan.py`: DIM from the corpus header or an argument; ε = d · 2⁻²⁴;
   - `lib/collection/src/tests/lmi_lifecycle/dli_sisap_scaling_benchmark.rs`: the `DIMENSIONS` constant, read from
     the plan;
   - `pbs/fb.pbs`: corpus path, prefix bytes and SHA as parameters per dataset.
3. **Known-answer tests at d = 384, 512 and 768** for the G1 preprocessing model, against Qdrant's own
   preprocessing (unit test, synthetic data).
4. **A smoke run** on a 100K-row prefix of `yahoo-minilm-384` (W1, 3 batches, E1 only), using **synthetic or
   corpus-row queries, not the test panel**, to check end to end that gates, oracle and timing work. Its outputs are
   not results.
- **Estimate:** 3–4 days of engineering, then about 1–2 days of jobs (24 jobs, about 1–11 h each, run in parallel).
- **Deadline:** the A9 results must be in before the 20 December freeze, or A9 is reported as not completed.

## A9.8 What the author freezes
- **The decisions:** arxiv option (a) or (b), and whether to add the optional S-LMI W1 arm (A9.4).
- **The four datasets:** keep, or name replacements (any cosine or normalised dataset with d divisible by 32 and
  n ≤ about 1.3M).
- **Freezing:** this text, with the decisions filled in, is copied into `PREREGISTRATION.md` as A9 and committed
  before step 1 of A9.7 touches any VIBE file.
