# Draft: final-benchmark amendment A9, the cross-dataset study

**Status: FROZEN as `../PREREGISTRATION.md` A9 (2026-11-30); results released 2026-12-05 (`../results/RESULTS_A9_CROSS_DATASET.md`).**
A9 there governs; this file is kept as the draft record, as written before any data. Its dates (the 20 December
freeze) predate the move of the results freeze to about 10 January 2027 (A10.5). Original status line: No A9 data
exists: no VIBE dataset has been downloaded,
planned or run. Once frozen, it is recorded in `../PREREGISTRATION.md` as A9. Points marked **[DECIDE]** are the
author's.

## A9.1 Question
- **The question.** Do the primary's findings hold beyond the SISAP23 LAION CLIP-768 corpus, and beyond cosine
  distance?
- **The findings tested:**
  - Family A: DLI-best needs at least 10% less work than E1 at Recall@30 = 0.90;
  - Family B: DLI-best against HNSW, and against a static LMI rebuilt every 4 batches (S-LMI/4, A9.4).
- **Why.** The primary claims nothing for datasets that were not run (§1). The supervisor suggested the VIBE
  datasets (vector-index-bench.github.io), which Plhák 2026 also used.
- **What it can claim:** per dataset, on one seed, at about 0.7–1M vectors. It makes no pooled claim across datasets
  and no claim about unrun scales.

## A9.2 Datasets: one anchor, a random draw, one domain dataset, two other metrics
**The principle.** To avoid choosing datasets that flatter the method, datasets enter in three ways, all fixed
before any A9 data:
1. an **anchor** chosen for comparability with the prior theses;
2. a **seeded random draw** from a pool of cosine datasets defined by eligibility rules alone;
3. one **domain dataset** outside VIBE, chosen for scientific breadth;
4. **one Euclidean and one inner-product dataset**, the only eligible ones of their kind or an anchor, entering
   only if the metric extension (A9.7) passes its gate.

**What the prior theses used** (read from the PDFs on 2026-11-30):
- **Sommerová 2026** (Table 4.2): LAION2B 300K, 10M and 100M (768, cosine); DEEP1B-10M (96, L2); VIBE ImageNet
  (640, cosine); VIBE Llama (128, inner product).
- **Jakubík (CLI):** LAION 300K and 10M (plus clustered "DS" versions), LAION 100M, Deep1B, VIBE Llama and VIBE
  Imagenet.
- **Plhák 2026:** LAION-5B 10M and 100M, Deep1B, VIBE ImageNet-Align-640-Normalized.
- **Earlier LMI work:** CoPhIR, Profiset, MoCap, AlphaFold proteins and SISAP sets.
- **The gap.** None of them uses a text-embedding dataset, or an in-distribution modern image-embedding dataset.

**1. Anchor (fixed): `imagenet-align-640-normalized`** (VIBE OOD; 1,281,167 × 640).
- It is the one dataset used by all three DLI and CLI theses, so A9's numbers can be set beside theirs.
- It is used as a uniform random 1,000,000-row subset (seed 20261208), as are any drawn datasets above 1M.

**2. Random draw (seed 20261209).** The eligible pool is every VIBE dataset (`data-info.parquet`, read 2026-11-30)
that meets all of the following:
- cosine or normalised distance (the Euclidean and inner-product datasets enter by route 4, not by the draw);
- not a quantised (`-uint8`, `-int8`, `-binary`) or `-id` variant;
- dimension divisible by 32 (the G1 model, §2.3);
- 200,000 ≤ n ≤ 1,500,000 (cost; the 24 h rule);
- not the anchor.

| Stratum | Eligible (n × d) | Drawn |
|---|---|---|
| In-distribution (11) | arxiv-nomic-768 (1,344,643), ccnews-nomic-768 (495,328), celeba-resnet-2048-cosine (201,599), codesearchnet-jina-768-cosine (1,374,067), gooaq-distilroberta-768 (1,475,024), imagenet-clip-512 (1,281,167), inaturalist-resnet-2048-cosine (499,000), landmark-dino-768-cosine (760,757), landmark-nomic-768 (760,757), simplewiki-openai-3072 (260,372), yahoo-minilm-384 (677,305) | **2** |
| Out-of-distribution (2) | laion-clip-512 (1,000,448), coco-nomic-768 (282,360) | **1** |

- **Excluded from the draw by the rules:** glove-200 and yandex-200 (dimension); dpr, msmarco and hotpotqa (size);
  the Euclidean and inner-product sets (route 4).
- **The draw.** It runs at freeze, before any download: `numpy.random.default_rng(20261209)` chooses without
  replacement from each stratum's names, sorted. The script and its output are committed with A9.
- **The landmark pair.** If both landmark datasets are drawn (same images, two models), the second is redrawn.

**3. Domain dataset (fixed): DreaMS mass-spectra embeddings** (`GeMS_A1_DreaMS_rand500k.npy`, 500,000 × 1,024,
Float32, from the group's MetaCentrum storage).
- **Why:** a scientific embedding that is neither text nor natural image, in the spirit of the group's earlier
  protein work.
- **Its queries:** 1,000 test rows are held out uniformly (seed 20261207) and never inserted, as in the primary's
  uniform panels (§2.2). The remaining 499,000 rows are the corpus.
- **Use.** The research group is working on this dataset now. The author informs its owner (D. Procházka) by
  email, records the licence of the underlying GeMS / DreaMS release, and cites it as the group prefers. If the
  owner objects, it is dropped, not replaced.

**4. Other metrics (fixed, gated).**
- **Euclidean: `agnews-mxbai-1024-euclidean`** (VIBE in-distribution; 769,382 × 1,024). It is the only VIBE Euclidean
  dataset within the size rule (the others are quantised variants).
- **Inner product: `llama-128-ip`** (VIBE out-of-distribution; 256,921 × 128). Sommerová and Jakubík both used it,
  so it is also a second anchor.
- **Why they were missing until now.** The whole thesis was built on SISAP23 LAION, a cosine corpus. The Qdrant
  learned-index build was validated for cosine only (`build.rs`: "Production LMI training is validated for Cosine
  only"), with a spherical k-means teacher; the Euclidean code path was kept but never validated, and G1 models only
  Qdrant's cosine preprocessing.
- **The gate.** Both enter only if the metric extension (A9.7 step 5) passes all its tests by **8 December 2026**.
  Each is judged separately; a dataset whose metric fails the gate is dropped and the failure reported. No
  replacement is drawn.

**Seen but not used:**
- `arxiv-for-fanns-medium` (100,000 × 4,096, filtered-search attributes) is too small for 1 + 20 batches.
- Two other directories (`massspecgym`, `nq-minilm-500k`) are not readable.

**Storage.**
- Rows are converted from Float32 to Float16 in source order (or subset order), with no normalisation beyond
  Qdrant's own.
- Each converted file's SHA-256 is recorded before any plan is built.
- Raw data stays on MetaCentrum; nothing is copied to the local machine.

## A9.3 Queries and gold
- **Test panel.** 1,000 queries sampled with seed 20261207, without replacement, from the dataset's own VIBE query
  set (all of them, if it has fewer). DreaMS uses its held-out rows (A9.2).
  - **No leakage:** these queries were never inserted, and none was used in any selection.
  - **There is no validation panel,** because nothing is selected: every configuration is fixed (A9.4).
- **Gold.** G1 as in §2.3:
  - stored-representation gold with the tie set;
  - cosine: ε = d · 2⁻²⁴, scaled to each dataset's dimension;
  - Euclidean and inner product: Qdrant stores these vectors without preprocessing, so the stored representation
    is the Float16 row itself; ε is the f32 accumulation bound scaled by the vector norms (d · 2⁻²⁴ · max‖x‖ ·
    ‖q‖ for inner product, and the corresponding bound on the squared distance for Euclidean), derived and
    unit-tested in A9.7 step 5 before any data;
  - the oracle check (bytes read back from Qdrant vector storage) after the first and the last batch.
- **An extra known-answer gate.** Where W1 inserts a whole VIBE dataset (not subsetted), the final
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
  - **HNSW** with m = 16 (§3.3, and A2 for the ef floor);
  - **CLI-best**, chosen from the A8 results by the rule below, on the cosine datasets only (CLI is specified and
    implemented for cosine);
  - **S-LMI/4:** the static LMI (§3.2 model rule, 10,000 buckets) rebuilt from scratch **every 4 batches**, after
    batches 0, 4, 8, 12, 16 and 20.
    - **Between rebuilds,** new points stay in Qdrant's appendable plain segment and are found by full scan,
      which the work counter includes, and deletes apply as in the primary.
    - **Why:** it is Sommerová's static-baseline protocol (rebuilt every 4 batches, [ES §4.1.3]), and it is about
      4× cheaper than rebuilding every batch, which took 1.6–2.6 h per batch in the primary because every rebuild
      retrains 10,000-bucket k-means and a single-threaded MLP from scratch.
- **CLI-best: the selection rule, frozen now, before any A8 result is read.**
  - **Candidates:** CLI, CLI-I and C-CLI, as frozen in A8 (b_max = 500).
  - **Eligibility:** a candidate is eligible only if every one of its A8 jobs passed every gate.
  - **Score:** the geometric mean, over all A8 test cells (W1, W2, W3 mq / ids / ood, W4, W5, each seed where
    run), of R(candidate, CLI). Here R(CLI, CLI) = 1.
  - **Choice:** the lowest score. If the best score is within 2% of CLI's (score > 0.98), CLI is chosen, as the
    frozen specification.
  - **Recording:** the choice, with its scores, is recorded as a dated note in A9 before any A9 CLI job is
    submitted.
  - **If A8 is not complete by 10 December,** CLI-best is not run in A9, and this is reported.
  - **If C-CLI is chosen,** it keeps its exploratory label.
- **Not run:**
  - **S-LMI rebuilt every batch, and IVF:** 11–20 h on W1 at 1M, and up to about 2× more on zenon nodes, which
    breaks the 24 h rule. S-LMI/4 takes their place.
  - **A 100M run:** deferred to a possible later amendment (A10). It needs no code change, but one arm takes about
    2 days and 1–1.5 TB of RAM, which needs an exception to the 24 h rule.
- **Jobs:** 7 plan jobs (conversion, plan and gold), then:
  - 5 cosine datasets × 2 workloads × 5 arms = 50;
  - 2 other-metric datasets × 2 workloads × 4 arms (no CLI-best) = 16;
  - **66 run jobs in total.**
  - **Walltime:** 24 h each, and 12 h for W2.
  - **No extensions and no resumes.** A7.5 governs a killed job.

## A9.5 Estimands and decisions
- **The metric.** W@0.90 under G1 (§4), first crossing; R(X, Y) = mean_t W_X(t) / mean_t W_Y(t). The CIs come from
  the §5 batch-stratified paired bootstrap (10,000 resamples, seed 20261204).
- **Family A9-A (hypothesis, up to 14 decisions: 7 datasets × W1, W2).** The §5.1 rule, unchanged: A is **supported** in a
  (dataset, workload) cell if R(DLI-best, E1) ≤ 0.90 and the 95% CI upper bound is < 1.
- **Family A9-B (no direction).** DLI-best against HNSW and against S-LMI/4, with the §5.2 rule unchanged: better,
  equivalent, worse or inconclusive, at a 0.95 / 1.05 margin, on work **and** latency. As in the primary, a
  work-only verdict against HNSW is never reported on its own.
- **Family A9-C (no direction).** CLI-best against DLI-best, HNSW and S-LMI/4, with the same rule. CLI-best is work
  only (A8.4).
- **Reporting.**
  - **Per cell:** the decision, the count of supported cells out of those run (up to 14), and Bonferroni-adjusted intervals as in §5.
  - **No pooled estimate,** and no claim that the finding "generalises" beyond the datasets run. Because 3 of them
    are a random draw from a defined pool, the text may describe them as a random sample of that pool, and nothing
    wider.
  - **The metric datasets** are reported per metric. One dataset per metric supports a statement about that
    dataset, not about the metric in general.
  - **Single seed:** stated as a limit.
- **Descriptive, not decided:**
  - maintenance seconds per batch and estimated index overhead (as `../results/RESULTS_PRIMARY.md` §4);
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
1. **HDF5 → Float16 converter, run on MetaCentrum.** It records n, d, the SHA-256 and the query count, and does
   the 1M-row subsetting of any dataset above 1M (seed 20261208), and the DreaMS query hold-out.
2. **Remove the 768-dimension constants:**
   - `emma_path/phase3_plan.py` and `../fb_plan.py`: DIM from the corpus header or an argument; ε = d · 2⁻²⁴;
   - `lib/collection/src/tests/lmi_lifecycle/dli_sisap_scaling_benchmark.rs`: the `DIMENSIONS` constant, read from
     the plan;
   - `../pbs/fb.pbs`: corpus path, prefix bytes and SHA as parameters per dataset;
   - `lib/segment/tests/cli_stage_b.rs` (`DIM`) and `cli_primary.pbs`, for the CLI-best arm.
3. **Known-answer tests at d = 384, 512 and 768** for the G1 preprocessing model, against Qdrant's own
   preprocessing (unit test, synthetic data).
4. **A smoke run** on a 100K-row prefix of the DreaMS file (W1, 3 batches, E1 only), using **synthetic or
   corpus-row queries, not the test panel**, to check end to end that gates, oracle and timing work. Its outputs are
   not results.
5. **The metric extension (Euclidean and inner product), gated by 8 December:**
   - lift the cosine-only guard behind a research feature; the teacher is Lloyd k-means on the raw Float16 rows
     for Euclidean, and k-means with inner-product assignment for inner product (as Faiss IVF does for inner
     product); the MLP router is unchanged; there is no transform of the data;
   - the DLI arms (E1, DLI-best) and S-LMI/4 use it; HNSW already supports both metrics natively;
   - G1 gold for both metrics, with the norm-scaled ε, and its known-answer tests against Qdrant's own scoring;
   - **the gate:** unit tests pass; the G1 known answer is 1.0 at the exhaustive budget on synthetic data and on a
     corpus-row smoke run (no test panel); and the oracle read-back matches.
6. **S-LMI/4:** the harness rebuilds the static LMI only after batches 0, 4, 8, 12, 16 and 20, and otherwise leaves
   new points in the appendable segment. A smoke run checks that the rebuild schedule and the plain-scan work
   counting are as stated.
- **Estimate:** about 5 days for steps 1–4 and 6, plus 4–6 days for step 5, partly in parallel. Then about 2 days of
  jobs (66 jobs, about 1–11 h each, run in parallel).
- **Deadline:** the A9 results must be in before the 20 December freeze, or A9 is reported as not completed.

## A9.8 What the author freezes
- **The decisions now in the text:** S-LMI/4 replaces S-LMI and IVF; DreaMS is used, with the owner informed;
  Euclidean and inner product enter under the 8 December gate; 100M is deferred; there is one seed.
- **The pool rules and strata** (A9.2): keep them, or change them now. Once frozen, they are not changed after the
  draw.
- **Freezing:** this text, with the decisions filled in, is copied into `../PREREGISTRATION.md` as A9 and committed.
  The draw script then runs and its output is committed, before step 1 of A9.7 touches any dataset file.
