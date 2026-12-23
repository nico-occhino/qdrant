# Final benchmark: preregistration

**Status: FROZEN, 2026-11-26, by the author's go-ahead.**
- The frozen revision is the commit that introduces this status line. Its hash is recorded in
  [FREEZE.md](protocol/FREEZE.md) by the next commit.
- From here on, any change is a dated amendment that says whether it came before or after data.
- **Nothing has run:** no selection-pilot or primary job exists. The only data so far are local smoke tests on
  20K–30K-row plans, used to test the implementation (§10). They are not results.
- **CLI (§3.6) is still a placeholder.** It enters by amendment before any primary data, or later on the same plans
  under its own amendment (§3.6).

**Author decisions, 2026-11-26.** The recommendations below were accepted before any data:
- panels from corpus rows ≥ 1M, with 64-query validation panels (§2.2);
- gold option G1 (§2.3);
- a replication seed (§5.4);
- only the three workloads of §2.1;
- the HNSW m candidates {16, 32} (§3.3).

## 1. Question and claims

**Question.** In native Qdrant, under dynamic workloads (growth, deletes, distribution shift), how does a learned
dynamic index compare with standard vector indexes? The learned index is DLI-best, Sommerová's DLI (E1) plus measured
maintenance and allocation fixes. The standard indexes are HNSW, IVF and Qdrant's own static-LMI lifecycle.

**Claims this design can support:**
- per workload: work, latency and maintenance cost at a matched recall target, with paired uncertainty;
- whether DLI-best improves on E1 by a preregistered amount;
- for each baseline: better, equivalent, worse or inconclusive, with a fixed margin.

**What it cannot claim:**
- results for datasets, scales or hardware not run;
- any production performance;
- anything about CLI until §3.6 is filled in.

**Known prior evidence.**
- In static-vs-DLI pilot 2 (validation panels, 6 batches), E1 needed 2.3–4.3× **more** work than Qdrant's static-LMI
  lifecycle. Partition granularity explained most of the gap.
- The DLI-best pilot gave DLI-best / E1 = 0.61–0.91.
- So a fair prior is that DLI-best still needs more work than the static lifecycle, and is cheaper to maintain under
  change. The design must be able to show that outcome as clearly as the opposite.

## 2. Data, panels and gold

### 2.1 Corpus and workloads
- **Corpus:** the SISAP23 LAION2B CLIP-768 Float16 corpus, the same file as Phase 3. The 1M studies use its first 1M
  rows (sha256 of `head -c 1536000000`: `6e1c7237…`).
- **Workloads:** from `emma_path/phase3_plan.py`, with **a new plan seed, 20261201**. It is shared by every arm and
  used by no earlier study:

  | ID | Scenario | Batches | Why |
  |---|---|---|---|
  | W1 | insert-only | 1 + 20 | growth |
  | W2 | constant-R (1:1 inserts to random deletes) | 1 + 20 | soft deletes; vacuum |
  | W3 | shift (10 k-means clusters in chain order; the last cluster withheld) | 20 | drift; out-of-distribution queries |

  The other Phase 3 delete scenarios are left out to bound cost. Phase 3 already decided their questions.
- **Selection seed.** The selection pilot (§8) uses **20261202**, a different plan, on validation panels only.

### 2.2 Query panels: fresh rows (decided)
- **Why the official queries cannot be used.** All 10,000 official queries have been evaluated in some earlier
  campaign. DLI-best's components were selected on rows 8000–9999 (Phase 3 test and `partb`). Reusing them would
  leak selection into the test.
- **Uniform workloads (W1, W2).** Queries are corpus rows **from 1,000,000 upward**. No 1M study ever inserted or
  queried them, and the 10M studies inserted them only as data.
  - Sample with seed 20261203, without replacement: **test 1,000; validation 64; calibration 2,000** (the last is
    kept for CLI or any arm that needs one).
  - **The same uniform panels serve every plan seed** (primary, selection, replication). Only the stream changes.
  - **Caveat:** corpus rows include exact duplicates of other rows. If a query has a duplicate in the live set, the
    duplicate is its own nearest neighbour. This is reported as the share of test queries with a score-1.0
    neighbour, and the tie rule (§2.3) handles it.
- **Shift (W3).** As in Phase 3, but under the new seed: `mq`, `ids` and `ood`, each 1,000 test + 64 validation,
  drawn from holdouts that are never inserted.
- **Validation panels grow from 32 to 64 queries.** In the pilot, a 32-query panel pointed the opposite way from a
  1,000-query one (`dli_best/RESULTS_INTEGRATION_PILOT.md` §5).
- **Alternative:** keep official rows 9000–9999 and disclose the selection leakage. *Not recommended.*

### 2.3 Gold and the recall rule (decided: G1)
The DLI-best pilot showed that gold computed on raw Float16 rows in Float64 disagrees with what any Qdrant arm can
return. Qdrant stores each Cosine vector normalised in f32 and cast to f16. That causes 96% of full-search misses.

- **G1 (recommended), stored-representation gold, tolerance-aware.**
  - The planner models Qdrant's Cosine preprocessing bit for bit (x86-64 AVX+FMA path: four 8-lane FMA accumulators,
    a fixed reduction order, multiplication by f32(1/√length), and rows within 10⁻⁶ of unit length left unchanged).
    It casts each row to f16 and scores it in Float64 against the query preprocessed the same way.
  - Per (batch, query) it emits the top-30 ids, the rank-30 score s₃₀, and the **tie set**: every live id with score
    ≥ s₃₀ − ε.
  - ε = 768 · 2⁻²⁴ ≈ 4.6·10⁻⁵. This bounds the f32 accumulation error of a 768-dimensional dot product of unit
    vectors, which is how Qdrant scores.
  - Recall@30 = |returned ∩ tie set| / 30, capped at 1. Ties and accumulation-order swaps then count as correct.
    Nothing farther than ε below rank 30 does.
  - **Oracle check:** in every job, 1,000 live points, evenly spaced over the sorted live IDs, are read back from the
    collection's vector storage after the first and the last batch. Their bytes must equal the planner's model, or
    the job fails.
    - The model follows Qdrant's source code, so the read-back is what makes it independent evidence.
    - On a node without AVX and FMA, Qdrant uses a different path, and the gate fails instead of passing silently.
- **G2: source gold with a tie set.** Gold stays on raw Float16 rows, plus the same ε tie set. It is simpler, but it
  leaves the rounding misses, whose margins reach 3.4·10⁻⁴ and so exceed ε. *Not recommended.*
- **Either way, recall against the Phase 3 source gold is also reported for every row.** That keeps the results
  comparable with Phase 3 and quantifies the precision ceiling.

## 3. Arms

All arms run in one Qdrant build, on the same plan, corpus storage (Float16, Cosine) and hardware class. Each arm's
configuration is fixed before the primary run, by §8 or as stated.

| Arm | What it is | Lifecycle | Knob swept at evaluation |
|---|---|---|---|
| **E1** | Sommerová's DLI as in Phase 3 (b = 5,000, a = 10, aⁱ buckets, router reuse, `mdn_code`) | DLI maintenance | global budget |
| **DLI-best** | E1 + vacuum > 20% dead + consolidation ρ = 0.25 + `PopulationProportional` (frozen, `emma_path/DLI_BEST_RULE.md`) | DLI maintenance | global budget |
| **S-LMI** | Qdrant's static-LMI lifecycle: ordinary optimizers, one `LmiTrained` model (arm S of the static-vs-DLI study) | Qdrant optimizers | nprobe |
| **IVF** | S-LMI with the exact centroid router (`LMI_RESEARCH_ROUTER=centroid`), i.e. IVF-Flat with spherical k-means | Qdrant optimizers | nprobe |
| **HNSW** | Qdrant's native HNSW | Qdrant optimizers | `ef` |
| **CLI** | placeholder, §3.6 | — | — |

### 3.1 E1 and DLI-best
- Exactly as frozen; no knob is tuned.
- Policies replayed on each snapshot:
  - DLI-best: `proportional_native`, the served policy, and `mdn_code`, a secondary descriptive replay the author
    accepted on 2026-11-26;
  - E1: `mdn_code`.
- **Budget grid:** the 17-point policy-replay grid plus full search. Every DLI arm therefore attains every recall
  target, because full search is exact under G1.

### 3.2 S-LMI and IVF
- Model rule as in the static-vs-DLI study: hidden 128, 10 epochs, 25 k-means iterations, and the same sample rule.
  `indexing_threshold` 20,000 KB; one optimization job at a time.
- **Bucket count chosen in the pilot (§8)** from {250, 1,000, 3,162, 10,000 (A1.2)}, separately for S-LMI and IVF, with
  `default_segment_number = 1`.
- **nprobe grid:** doubling from 1 up to all buckets, so both arms also attain every target.

### 3.3 HNSW
- Qdrant defaults: m = 16, ef_construct = 100, full-scan threshold at its default, the same optimizer settings as
  S-LMI.
- **m chosen in the pilot** from {16, 32}.
- **`ef` grid:** 30, 45, 64, 90, 128, 181, 256, 362, 512, 724, 1,024, 1,448, 2,048.
  - HNSW has no exact mode, so it can fail to attain a target.
  - A non-attaining batch is reported as "not attained above `ef` 2,048". It is not extrapolated.
- **Work counter:** every scored vector, counted through the per-task scoring guard (I3), graph traversal and entry
  points included. The rows also include full scans of plain segments, and of HNSW segments below Qdrant's
  `full_scan_threshold`.

### 3.4 Shared harness rules
- Inserts arrive in chunks of b, then deletes are applied. Maintenance or optimizers then settle to a fixed point, the
  ledger is checked, the shard is flushed and copied, and the copy is replayed.
- All arms are replayed with in-process segment search on the copied shard. Server RPC is not used, so timing excludes
  networking. The search route is logged per row: learned segment, plain scan or exact fallback.

### 3.5 What is not an arm
- **E1R** (always retrain) is an upper-bound reference, already measured in Phase 3.
- **Calibrated allocation** lost the tie-break.
- **SG** is a diagnostic arm; it stays in the static-vs-DLI study.

### 3.6 CLI **[PENDING the author's reading of Jakubík's thesis]**
- It enters by a dated amendment **before any primary data**, with its configuration, mutability design and at most one
  variant.
- **If CLI is not ready** when everything else is, the primary run goes ahead without it. CLI is then added later on
  the **same plan seed and panels**, under its own frozen amendment, and compared with the archived arms.

## 4. Metrics

**Primary.** W@0.90 (G1 recall): mean vectors scored to reach mean Recall@30 = 0.90.
- Linear interpolation between the two bracketing grid points, never extrapolated.
- Each interpolated value records its bracketing points and fraction. It is labelled an estimate, never a deployable
  setting.
- **Per workload and panel:** R(X, Y) = mean_t W_X(t) / mean_t W_Y(t), over batches 1–20 (shift: 0–19) where both
  arms attain. The attainment share is reported.
- **Batch 0 (W1, W2)** is descriptive.

**Secondary, all reported:**
- **Recall at fixed work:** mean Recall@30 at 50K vectors scored, the Phase 3 B\*, interpolated per arm.
- **Latency at the target recall:**
  - single-thread, in-process, warm (one untimed pass first);
  - p50 and p95 per (batch, panel) at the measured configuration nearest **above** 0.90 recall, so no setting is
    interpolated.
  - Timed runs are separate from the work-counting runs, on the same snapshot, with tracing off.
- **Maintenance cost per batch:**
  - ingest and settle wall seconds, maintenance CPU seconds, trainings and training seconds;
  - points written and write amplification;
  - for HNSW and the static arms, optimizer jobs and their seconds.
- **Space:** index bytes on disk per arm and snapshot (vectors, postings or graph, model), and peak RSS per job.
  Bytes, RSS and scheduler accounting are kept separate.
- **Counters, where the arm has them:** visited postings, distinct candidates, dead postings scored and exact
  fallbacks. Counters an arm lacks are marked *unknown*.
- **Recall against the Phase 3 source gold** for every row (§2.3).
- **Concurrent service (descriptive):** one run per arm and workload with `dli_service_workload`, at a fixed write
  rate and open-loop query rate. It records achieved QPS, latency quantiles, timeouts and the deletion-visibility
  check, and is separate from the timed runs above.

## 5. Statistics and decision rules

**Uncertainty.**
- Paired by (batch, query): every arm sees the same plan and queries.
- 95% CIs come from a batch-stratified query bootstrap with 10,000 resamples and seed 20261204, as in Phase 3.
- Bonferroni-adjusted intervals are reported for each family below.

### 5.1 Family A: DLI-best against E1 (hypothesis, 5 panel decisions)
- Panels: W1 test, W2 test, W3 `mq`, `ids` and `ood`.
- **A is supported** in a panel if R(DLI-best, E1) ≤ 0.90 and the 95% CI upper bound is < 1.
- The 0.90 bar matches H10's 10%. The pilot (validation, 32 queries) gave 0.61–0.91, so `ood` is a real test.

### 5.2 Family B: DLI-best against each baseline (no directional hypothesis)
- Baselines: S-LMI, IVF and HNSW (plus CLI if added). Each is classified per panel, on work and on latency
  separately:
  - **better:** the CI is entirely below 0.95;
  - **equivalent:** the CI is inside [0.95, 1.05];
  - **worse:** the CI is entirely above 1.05;
  - **inconclusive:** otherwise.
- **HNSW** is judged on latency as well as on work, because a scored vector costs it differently (graph traversal).
  **A work-only verdict against HNSW is never reported on its own.**
- Maintenance cost and space are reported per workload, with no verdict.

### 5.3 Attainment rule
- A ratio with an attainment share below 80% is *descriptive*.
- For HNSW, every panel and batch where it does not attain is listed.

### 5.4 Replication (decided: yes)
- Pilot vs tie-break showed router training differs slightly across hosts. So the whole primary run is repeated once
  on a second plan seed, 20261205. The uniform workloads keep the same query panels (§2.2); shift draws its holdout
  panels under that seed, as its plan requires.
- A family A or B verdict is **replicated** if seed 2 gives the same category. Otherwise it is reported as *not
  replicated*.
- This measures stream-, training- and build-level variability, which the query bootstrap cannot.

## 6. Gates (all required per job; a failed gate is reported, never silently rerun)

1. **Ledger:** the live count and SHA-256 match the plan after every batch.
2. **Completeness:** every (batch, panel, arm, knob) row exists.
3. **Oracle:** every sampled stored vector is bit-identical to the planner's model (§2.3, `oracle_check.py`).
4. **Known answer:**
   - every DLI arm at full search, and every static arm with all buckets probed, has G1 Recall@30 ≥ 0.999 in every
     (batch, panel);
   - HNSW is checked through Qdrant's exact search on its own snapshot.
5. **Native equals control:** DLI-best `proportional_native` equals the offline `proportional` control in work in
   every row, as in the pilot.
6. **Monotone work** in the knob, per arm and batch, with non-monotone points listed.

## 7. Reporting
- Per job: an immutable manifest (commit, binary sha256, source key, plan, panel and corpus hashes, hardware, threads,
  run order), raw rows, `SHA256SUMS` and the analysis command.
- All results go to C:, verified against storage.
- **Every result is reported, whatever its direction:** failed gates, non-replicated verdicts, non-attainment and
  negative findings (for example, DLI-best worse than S-LMI).

## 8. Selection pilot (before the primary; validation panels only)
- Plan seed 20261202 and the 64-query validation panels. No test panel is read, and no DLI component is re-selected.
- **Stage 1 (W1):** E1, DLI-best, S-LMI and IVF with each of {250, 1,000, 3,162} buckets, and HNSW with m ∈ {16, 32}.
  That is 10 arm jobs.
  - **Choice** (`analyze_final.selection`): per arm family, the configuration with the lowest mean validation
    W@0.90 over W1 batches 1–20. The mean is taken over the batches where every candidate of that family attains.
    Exact ties are broken by the lower mean p50 latency.
  - The choice is recorded as a dated amendment, derived from validation data only. That use is preregistered here.
- **Stage 2 (W2, W3):** E1, DLI-best and the chosen S-LMI, IVF and HNSW configurations. That is 5 arm jobs per
  workload.
- **Both stages check:**
  - every gate of §6;
  - that every arm's grid brackets 0.90 in every batch (no `upper_bound`, and non-attainment only where §3.3 allows
    it);
  - the runtime per job, which sets the primary walltimes.
- **If a stage-1 grid fails to bracket,** the grid is extended by a dated amendment before stage 2. No candidate is
  dropped for failing to bracket.

## 9. PostgreSQL replication subset (separate preregistration, in the PostgreSQL repository)
- It reuses this document's plans, panels and gold contract, with gold recomputed for PostgreSQL's own stored
  representation.
- Arms: pgvector HNSW, pgvector IVFFlat, and the native DLI access method.
- Workloads: W1 and W2.
- Its question is transfer: does the ordering of arms seen in Qdrant hold under an optimizer-driven DBMS?

## 10. Implementation work before the pilot (none needs data)

| # | Item | Test before use |
|---|---|---|
| I1 | Planner: new seeds, corpus-row query panels, G1 gold, tie sets (s₃₀, ε) | known-answer on a synthetic corpus with planted ties; regenerating the Phase 3 source gold reproduces its hashes |
| I2 | Driver: Recall@30 counted against the tie set; source-gold recall alongside | unit test with a planted tie |
| I3 | Driver: HNSW arm (static system, no LMI model) and its `ef`-sweep replay with the work counter | `ef` = large on a small plan reaches exact-search recall |
| I4 | Driver: IVF through the static system with the centroid router | IVF rows equal a direct centroid ranking on a small plan |
| I5 | Stored-vector read-back gate | fails on a deliberately perturbed vector |
| I6 | Timed replay mode (warm, single thread, no counters) | p50 is stable across two passes within 5% on a small plan |
| I7 | Analysis script: families A and B, attainment, replication | known-answer synthetic test, as in earlier studies |

**Status of I1 (2026-11-26): done.** [`fb_plan.py`](fb_plan.py) and [`test_fb_plan.py`](test_fb_plan.py).
- **Known-answer tests pass:**
  - the stored-gold tie sets equal a brute-force sort, with planted exact duplicates, one-ulp near-duplicates and
    three chunk sizes;
  - an end-to-end corpus-panel plan passes its checks: query rows above the floor and never inserted, tie sets
    containing the stored gold, CSR offsets, and live digests.
- **Regression.** With official panels and source gold only, it reproduces the Phase 3 preflight plans (job 25842074,
  100K) byte for byte: 18/18 constant-R files and 35/35 shift files, gold and queries included. The only extra files
  are the new query-ID provenance files.
- **Measured on 1,064 corpus-row queries over 200K rows:**
  - stored-gold and source-gold top-30 agree on 99.77% of ids;
  - the mean tie set is 30.76 ids, and 6% of queries have more than 30 (at most 334, from duplicates);
  - stored gold costs about 1.2× source gold, so a 1M insert-only plan takes about 25 minutes.

**Status of I2 (2026-11-26): done.**
- **Code.** `QuerySet::with_ties` loads the planner's CSR tie sets. The DLI frontier, the static nprobe frontier and
  the service driver's settled pass now write `recall30_g1` next to the unchanged source-gold `recall30` (null for
  plans without tie sets, so Phase 3 analyses are unaffected). The Phase 3 driver attaches tie sets whenever the plan
  has them.
- **Tests.** The unit test `g1_recall_counts_tied_copies_and_caps_at_top` passes, as do all 54 collection DLI/LMI
  tests. Clippy reports nothing on the changed lines.
- **Smoke test** (a 20K-row G1 plan, constant-R, 3 batches, 24 queries, debug build):
  - **DLI-best:** 1,152 rows. At full search, G1 recall is 30/30 for all 96 queries under all three policies. Source
    gold misses 2 per policy, which is the rounding effect G1 removes. Native and control agree in work and G1 recall
    on every row.
  - **Static S-LMI (16 buckets):** 480 rows. With all buckets probed, G1 is 30/30 for 96/96 queries; source gold is
    94/96.

**Status of I3 (2026-11-26): done.**
- **Driver.** `DLI_P3_SYSTEM=hnsw` runs the static arm's optimizer lifecycle with no LMI model, so optimized segments
  become Qdrant HNSW indexes. Settings: `DLI_P3_HNSW_M`, `DLI_P3_HNSW_EF_CONSTRUCT` (default 100), and the static
  arm's segment and indexing-threshold variables. `run_hnsw_frontier` replays every `ef` in `DLI_P3_HNSW_EFS` through
  Qdrant's own segment search and merges the per-segment top-30.
- **Work.** A thread-local `TaskScoringProfileGuard` counts every scored vector. HNSW graph-search scorer calls
  (`FilteredScorer::score_points_unfiltered`, `score_point`) now feed that per-task counter. It counts only inside an
  active guard, so builds and service queries are not counted.
- **Qdrant behaviour, kept as is:** an HNSW segment smaller than `full_scan_threshold` (default 10,000 KB, about
  6,600 vectors here) is scanned exhaustively by Qdrant itself, and that work is counted.
- **Tests.** All 412 segment HNSW tests and all 54 collection DLI/LMI tests pass. Clippy reports nothing on the
  changed lines.
- **Smoke test** (30K-row G1 insert-only plan, m = 16, 24 queries, debug build):
  - batch 0 (3,000 points, below the threshold): the scored count is exactly 3,000 at every `ef`, an independent check
    of the counter;
  - batches 1–3 (12K–30K points): mean work grows with `ef` (at 30K: 489 → 16,369 for `ef` 30 → 4,096), and G1
    recall rises from 0.885 to 1.000. Source gold reaches only 0.997–0.999 at the top `ef`.

**Status of I4 (2026-11-26): done.**
- **Arm.** IVF is `DLI_P3_SYSTEM=static` with `LMI_RESEARCH_ROUTER=centroid`, labelled `IVF/b{B}/seg{n}`. The
  variable is process-wide, so the driver refuses it for the DLI and HNSW systems; that refusal was checked.
- **Replay checks.** The static replay classifies every learned segment's router as centroid (one Linear layer, zero
  bias, unit-norm rows) or MLP, and asserts that the class matches the arm. For IVF, at every query and starting
  nprobe, it asserts that the router's chosen buckets are the best centroids by dot product with the routed query.
- **Tests.** Unit tests cover the classifier, a correct ranking, and rejection of a wrong pick. All 56 collection
  DLI/LMI tests pass. Clippy reports nothing on the changed lines.
- **Smoke test** (30K-row G1 insert-only plan, 32 buckets, nprobe 1–32, 24 queries):
  - IVF: all 8 optimizer builds logged `"router":"centroid"`, and the centroid-ranking assertion held on every query
    of every batch;
  - S-LMI: all 8 builds trained the MLP;
  - final batch (30K points, nprobe 1 → 32): IVF G1 recall 0.576 → 1.000 for 1,063 → 30,000 vectors scored; S-LMI
    0.563 → 1.000 for 1,047 → 30,000. Full probing is exact for both.

**Status of I5 (2026-11-26): done.**
- **Code.**
  - The driver calls `dump_stored_sample` on the flushed snapshot after the first and the last batch of every system.
    It writes 1,000 live points, evenly spaced over the sorted live IDs, as `(id, 768 × f16)` records, and asserts
    each is visible in exactly one segment.
  - `oracle_check.py` compares them bit for bit with `fb_plan.stored_rows`, the function that also produces the G1
    gold.
- **First result: the planner's model was wrong.**
  - The f32-normalise-then-cast model differed from storage by one f16 ulp in 2.1–3.0% of sampled vectors, the same
    on all three systems.
  - Cause: Qdrant's AVX path sums the squares in four FMA accumulators, reduces them in a fixed order, multiplies by
    the reciprocal square root, and leaves rows within 10⁻⁶ of unit length unchanged (52 of 50K corpus rows).
  - `fb_plan.qdrant_cosine_preprocess` now models that path exactly. Since then, **6,000 of 6,000** sampled vectors
    are bit-identical: DLI-best, S-LMI and HNSW, batches 0 and 3 of the 30K smoke plan.
- **Re-checks after the model change.** The planner tests pass, and the 200K real-data figures of I1 are unchanged
  (99.77% agreement, mean tie set 30.76, at most 334). The I2–I4 smoke tests used plans made with the old model;
  their checks do not depend on it.
- **Tests.** The oracle known-answer test passes: model vectors pass, a one-ulp change fails (with score effect below
  ε), and empty or truncated samples are rejected. All 56 collection DLI/LMI tests pass. Clippy reports nothing on
  the changed lines.

**Status of I6 (2026-11-26): done.**
- **Mode.** `DLI_P3_TIMED=1` runs `run_timed` on the same flushed copy after the work replay, through each arm's
  production search path with no tracing or profiling:
  - DLI: `route_pinned_traced` with no trace, then candidate resolution, per policy in `DLI_P3_TIMED_POLICIES`
    (native policies only);
  - S-LMI/IVF: route at nprobe, score with `score_candidates_generic` (the scorer native LMI search uses), and widen
    until 30 results are found;
  - HNSW: segment search at each `ef`.
- **Protocol.** One untimed pass over every (query, knob), then one timed pass per query end to end (all segments
  plus merge) on one thread. Recall is computed after the clock stops.
- **Check.** Timed rows reproduce the work replay's recall on **1,440 of 1,440** rows: DLI-best (`mdn_code`,
  `proportional_native`), S-LMI and HNSW on the 30K smoke plan. Smoke latencies come from a debug build and are not
  results; the jobs use the optimised build.
- **HNSW known-answer rows.** The HNSW replay also records Qdrant's exact search (`hnsw_exact`, budget 0) per query.
  On the smoke plan these rows give G1 30/30 on 96 of 96, and their scored count equals the live points.

**Status of I7 (2026-11-26): done.** [`analyze_final.py`](analyze_final.py) and
[`test_analyze_final.py`](test_analyze_final.py).
- **Implements:**
  - W@0.90 under G1;
  - the paired, batch-stratified bootstrap (10,000 resamples, seed 20261204);
  - Family A, Family B on work and latency, and the 80% attainment rule;
  - Bonferroni intervals (family A: 5 decisions; family B: 30);
  - the secondary `mdn_code` replay on the DLI-best topology;
  - replication across seeds;
  - the per-run gates of §6 except the oracle, which is `oracle_check.py`.
- **Two rules fixed here, before any data:**
  - **If a batch's first grid point already reaches 0.90,** W is that point's work, flagged `upper_bound`. The grids
    are designed so this should not happen, and every occurrence is reported.
  - **Latency per batch** is the median timed query latency at the first grid point whose full-panel mean G1 recall
    is ≥ 0.90. That point is held fixed within bootstrap resamples, and latency R = mean_t L_X / mean_t L_Y.
- **Tests.** The known-answer test with planted W values passes: interpolation, upper bound, non-attainment, A
  supported, B better, worse and equivalent, latency ratios, replication, gates, and a broken ledger plus a
  native/control mismatch being caught. Run on the real 30K smoke outputs, every gate passes. Those verdicts are not
  results.

## 11. Budget and timeline (estimate)
- **Selection pilot:** 3 plan jobs and 10 + 10 arm jobs.
- **Primary:** 6 plan jobs (3 workloads × 2 seeds) and 30 arm jobs (5 arms × 3 workloads × 2 seeds), plus CLI by
  amendment.
- **Time:** about 2–6 h per arm job on validation panels, judging by the DLI-best pilot. Test panels add replay
  time. Primary walltimes are set from the stage-1 runtimes, at 1.5× the longest of each arm, and recorded in the
  manifest before submission.
- **Target:** pilot in early December, primary complete by mid-January 2027 (submission 2027-03-10).

## 12. Execution
- **One script, [`pbs/fb.pbs`](pbs/fb.pbs):**
  - `MODE=plan` writes the immutable plan of a (workload, seed) to
    `final-benchmark-20261126/plans/<W>-<seed>/`. It hash-checks the plan after publishing and makes it read-only.
  - `MODE=pilot|primary` runs one (workload, seed, arm, configuration). It copies that plan, re-verifies every file
    hash and the plan's seed and scenario, and runs the driver with `DLI_P3_TIMED=1`.
  - Then come the oracle gate (`oracle_check.py`) and the per-run gates (`analyze_final.gates`). A failed gate fails
    the job, and the data are kept.
- **Script guards:**
  - the pilot only on seed 20261202, and the primary never on it;
  - only preregistered seeds and configurations;
  - refusal of a node without AVX/FMA;
  - result directories are never reused.
- **Staging** works as in the earlier campaigns: source bundle of the frozen commit, vendor tarball and
  `inputs.sha256`, in `native-<commit12>`. The binary comes from the source-keyed cache.
- **Each submission needs the author's explicit authorisation.** Job IDs, hosts and walltimes go into
  `PBS_MANIFEST.json`.
- **Analysis:** `analyze_final.py --manifest RUNS.json`, with `"mode": "pilot"` for the selection pilot. Results go
  to C: with verified checksums.

## 13. Amendments

### A1 (2026-11-26, after the stage-1 validation data; validation panels only, no test panel read)
Authorised by the author ("accept all recommendations, push and resubmit"). Stage-1 outcomes are in
`PBS_MANIFEST.json`. Nine arm jobs completed, and every §6 gate passed. The provisional choice by §8's rule was
S-LMI 3,162, IVF 3,162 and HNSW m = 16.

- **A1.1 DLI-best rerun.**
  - **What happened.** Job 26011819 failed in its run phase (exit 101) after batch 16 of 21. The driver panicked when
    `writeln!` to `batches.jsonl` on network storage returned EBADF (os error 9). This was not a gate failure, and the
    cause is not established.
  - **What we do.** It is resubmitted **once, unchanged**, on the same staged revision (`native-52347112c7c2`). No
    data from the failed job are used.
  - **If it fails again in the same way,** it is treated as a defect. The defect is diagnosed and fixed by a further
    amendment before stage 2.
- **A1.2 Wider bucket grid for S-LMI and IVF.**
  - **Why.** Both families chose the largest candidate, 3,162. The §8 rule only requires extension when a recall
    grid fails to bracket, so this step goes beyond the rule. It is taken so the baselines are not under-tuned.
  - **The added candidate.** 10,000 buckets, one more half-decade step: about 100 vectors per bucket at 1M rows. It
    is added to §3.2's set, with the nprobe grid doubling from 1 up to 10,000.
  - **The choice.** It is re-taken by §8's unchanged rule over {250, 1,000, 3,162, 10,000}, using the stage-1 jobs
    for the first three candidates.
  - **Decided before these data:** the grid is not extended further. If 10,000 is chosen, it is used, and the choice
    at the edge of the grid is reported as a limitation.
- **A1.3 HNSW is not amended here.**
  - **What failed.** §8's bracketing check fails: the first `ef`, 30, already yields `upper_bound` in batch 0 for m = 16 and in 10 of
    batches 1–20 for m = 32.
  - **Why the grid cannot simply go lower.** Qdrant sets the effective `ef` to max(`ef`, limit)
    (`lib/segment/src/index/hnsw_index/graph_layers.rs:552`), and the limit is 30. So any `ef` below 30 is identical
    to 30.
  - **What comes next.** The HNSW remedy is a separate amendment, and it comes before stage 2.
- **Script.** `pbs/fb.pbs` accepts CFG 10000 for S-LMI and IVF. Nothing else changes. The binary's source key is
  unchanged, because no file under `lib/`, `src/` or `Cargo.*` changes.

### A2 (2026-11-26, after the stage-1 validation data; validation panels only, no test panel read)
Authorised by the author ("accept, write A2 and push"). This resolves A1.3.

- **A2.1 HNSW keeps m = 16.**
  - **The rule's choice.** §8's rule picks m = 16: mean validation W 4,698 against 5,738 for m = 32, over W1 batches
    1–20.
  - **The m = 32 figure is an upper bound.** m = 32 is `upper_bound` in 10 of those batches, so its 5,738
    overstates it.
  - **Why the choice still holds.** In the 11 batches where both settings are interpolated (2, 4–9, 14, 16, 17
    and 19), m = 16 averages 2,954 against 5,738.
  - **Is the grid extended?** No. The ef grid cannot go lower (A1.3), and the m grid is not extended.
  - **Bracketing on W1.** m = 16 is `upper_bound` only in batch 0, which W1's analysis window (batches 1–20)
    excludes.
- **A2.2 The upper-bound rule, for every arm and for both work and latency.** §8's requirement of no `upper_bound`
  is relaxed for HNSW only, where it cannot be met. Stage 2 still checks it for every other arm.
  - **What an upper bound means.** A W flagged `upper_bound` means that arm's true W is at most the reported value.
    So with R = W(DLI-best) / W(Y):
    - an upper bound on the baseline Y means the true R ≥ the reported R;
    - an upper bound on DLI-best means the true R ≤ the reported R.
  - **Which decisions survive.** Only decisions that moving R in the possible direction cannot change:
    - baseline bound only: Family B "worse" and Family A "not supported";
    - DLI-best bound only: "better" and "supported";
    - both: none.
  - **Every other decision** becomes "not decidable (upper bound)". The original decision and the bound batches are
    reported alongside it.
  - **Latency uses the same rule.** The latency grid point is the first one reaching 0.90, so it is grid point 0
    exactly when W is `upper_bound`.
  - **Implementation.** `analyze_final.bound_adjust`, with known-answer tests in `test_analyze_final.py`. Point
    estimates and intervals are unchanged; only the decision label changes.

### A3 (2026-11-27, after the A1 jobs' validation data; validation panels only, no test panel read)
Authorised by the author ("analyze, document and try again"). Details are in `results/RESULTS_SELECTION_W1.md`.

- **A3.1 What happened to the A1 jobs.**
  - **DLI-best rerun (26027409).** It completed and passed every gate in 46 min on another host. The EBADF in
    26011819 did not recur, so it is recorded as a one-off on that host (A1.1). No further amendment is needed.
  - **The 10,000-bucket jobs (26027410 S-LMI, 26027411 IVF)** failed only the monotone-work gate (§6.6). Every other
    gate and the oracle check passed. Their data were kept (§12).
- **A3.2 The cause is a production code path, not a counter defect.**
  - **The mechanism.** When the probed buckets hold fewer than `top` = 30 points, Qdrant's static LMI widens:
    `widen_until_filled` in `lib/segment/src/index/lmi_index/mod.rs` doubles nprobe and rescores the widened set
    from scratch. So a query that widens at nprobe n costs work(n) = s(n) + work(min(2n, B)), where the first pass
    s(n) < 30.
  - **What this predicts.** Every per-query drop in work from n to min(2n, B) is between 1 and 29 vectors.
  - **What the data show:**
    - 486 drops in the two jobs, all between 1 and 29 (maximum 29);
    - all at nprobe 1, 2 and 4, mostly in the early batches, where 10,000 buckets hold about 5–10 points each;
    - W@0.90 always falls between nprobe 8 and 128, where there is no drop;
    - the passing 3,162-bucket runs show 67 such per-query drops, too few to move a batch mean.
- **A3.3 Gate amendment (applies to every job, before and after this one).** A drop in batch-mean work between
  adjacent knobs is accepted as a widening restart only when all three hold:
  - the arm is S-LMI or IVF;
  - the step is n → min(2n, B);
  - every query whose work falls on that step falls by fewer than K = 30 vectors.

  Accepted drops are listed in `widening_restart_points`. Any other drop fails the gate and is listed in
  `non_monotone_points`, which §6.6 always required to be listed. This is implemented in
  `analyze_final.widening_restart`, with known-answer tests.
  - **The direction of this change.** It admits a stronger baseline configuration, so it cannot favour DLI-best.
  - **The rerun.** Re-evaluated on the kept data, all 12 W1 runs pass.
  - **Stage 2 and the primary** run this gate inside the job, from a new staging of this revision.
- **A3.4 The choice (§8, recorded here as §8 requires):**

  | Arm | Choice | Candidates, mean validation W@0.90 over W1 batches 1–20 |
  |---|---|---|
  | S-LMI | **10,000** buckets | 250: 15,357; 1,000: 9,051; 3,162: 6,333; 10,000: 3,307 |
  | IVF | **10,000** buckets | 250: 14,501; 1,000: 6,634; 3,162: 3,857; 10,000: 1,686 |
  | HNSW | **m = 16** (A2.1) | 16: 4,698; 32: 5,714 (upper bound) |

  - **Both static choices sit at the edge of the grid.** Per A1.2, decided before these data, the grid is not
    extended further, and this is reported as a limitation.
  - **Bracketing.** Every static candidate brackets 0.90 in every batch. HNSW is handled by A2.
- **A3.5 Walltimes.**
  - **What the pilot showed.** Static 10,000-bucket runs are dominated by Qdrant's per-batch index build: S-LMI took
    10.2 h of its 12 h walltime and IVF 6.6 h. Primary panels have 1,000 queries instead of 64.
  - **What we set.** Stage 2 and the primary request 24 h for the static arms, and 12 h for the others. For the W3
    primary, A4.2 replaces this with 48 h.

### A4 (2026-11-28, after the stage-2 validation data; validation panels only, no test panel read)
- **A4.1 What stage 2 showed** ([RESULTS_SELECTION_STAGE2.md](results/RESULTS_SELECTION_STAGE2.md)).
  - Every gate passes.
  - The pilot evaluated 64 queries per validation panel; the primary evaluates the 1,000-query test panels.
  - Per batch, the records separate ingest (`ingest_seconds`) from query evaluation (`frontier_seconds` +
    `timed_seconds`). Scaling only query evaluation by 1,000/64 projects W3 to 12.6 h (E1), 21.0 h (DLI-best), 25.2 h
    (S-LMI 10,000), 24.0 h (IVF 10,000) and 3.0 h (HNSW 16).
  - At A3.5's walltimes (12 h, and 24 h for the static arms), W3 E1, DLI-best and S-LMI would exceed them, and IVF
    would reach its limit. W1 and W2 project to ≤ 4 h per arm.
- **A4.2 Walltimes (replaces A3.5 for W3 only).**
  - **W3:** E1, DLI-best, S-LMI and IVF request **48 h**; HNSW keeps 12 h.
  - **W1 and W2:** unchanged (24 h static, 12 h otherwise).
  - **The basis.** §11's rule (1.5× the longest runtime) applied to the projection gives about 19 h, 32 h, 38 h and
    36 h. 48 h covers each, with margin for host variation: the W3 static arms ran on different node types.
- **A4.3 Nothing else changes.** Jobs, plans, panels, grids, gates and analysis are as before; only the requested
  walltime differs. A job that still exceeds 48 h is an infrastructure failure under §6, reported and not silently
  rerun. Windowed evaluation was considered and rejected: every window replays the stream from batch 0, so the
  static arms' ingest (12 h for S-LMI) would be paid per window.
- **A4.4 Submission.** Arm jobs depend on their plan job (`-W depend=afterok:`). Stage 2 met a PBS dependency system
  hold, so a held arm may be cancelled and resubmitted once its plan job has completed. Each such resubmission is
  recorded in `PBS_MANIFEST.json`, and every primary submission still needs the author's explicit authorisation
  (§12).

### A5 (2026-11-28, before any primary data): primary without CLI; CLI design decisions
- **A5.1 The primary starts without CLI**, as §3.6 allows. The author authorised it on 2026-11-28. Plan jobs
  26079249–26079254 cover W1–W3 × seeds 20261201 and 20261205. Each plan's five arms are submitted when that plan
  job has completed (A4.4); the arm job IDs go in `PBS_MANIFEST.json`.
- **A5.2 CLI enters later**, on the same plan seeds and panels, under its own frozen amendment, and is compared with
  the archived arms (§3.6). The author's decisions, recorded now:
  - **Mutability: in-segment.** An appendable learned segment whose posting lists and router change in place
    (Jakubík's design), not copy-on-write publication. It needs its own visibility, recovery and concurrency gates
    in Qdrant's segment layer, designed before code.
  - **The one variant: an imbalance trigger.** CLI's entropy trigger is replaced by the frozen bucket-imbalance
    rule (max/mean ≥ 8.0 over allocated buckets, as Q5's `ImbalanceRetrain::POSTGRES_FROZEN`). The growth trigger
    and DEDRIFT are unchanged. This links CLI to Q5.
  - **Still open** (fixed in the CLI amendment, before CLI data): b_max and soft budget, chosen by a selection pilot
    on seed 20261202's validation panels, as in §8; the replay-buffer size; the fine-tune cadence; and the
    hyperparameters, from thesis Table 3.2, following the thesis where `cli_ablation` disagrees (A4–A7 of the
    audit).

### A6 (2026-11-28, before any W4/W5 data): the delete-rate sweep
- **A6.1 Why.** The supervisor's benchmark list (Task 4.3) includes "varying update/delete rate". The primary has 0%
  (W1) and 100% (W2) deletes per batch, relative to inserts. A6 adds two intermediate rates with the existing planner
  (`fb_plan.uniform_batches`; no planner code changes):
  - **W4** = `heavy_r`: 4,500 random deletes per 45,000-insert batch (10%), ending at 910,000 live;
  - **W5** = `medium_r`: 22,500 per batch (50%), ending at 550,000 live.
  - **The rest is as W1 and W2:** the same corpus, panels (test 1,000; val 64), G1 gold, 21 snapshots and batches
    1–20 eligible.
- **A6.2 Runs.**
  - **One plan seed only:** 20261201, the primary seed. There is no replication seed and no selection pilot.
  - **The arms and configurations** are those already selected: E1, DLI-best, S-LMI 10,000, IVF 10,000 and HNSW 16.
  - **Walltimes,** as W1: 24 h for the static arms, 12 h for the others.
  - **The jobs.** Two plan jobs, then ten arm jobs, each submitted when its plan has completed (A4.4). The staging is
    the commit that carries this amendment; its source key and binary are unchanged.
  - **CLI.** The CLI arms (and the centroid-routed CLI variant, by its own amendment) join later on the same plans.
- **A6.3 Estimands.**
  - **Per workload:** the §5 contrasts, computed exactly as for W1 and W2. Single seed, so the verdicts are
    descriptive, not replicated.
  - **The sweep itself:** each arm's mean W@0.90 and R@30 at 50K, against the delete rate ∈ {0, 10, 50, 100}%. That
    is W1, W4, W5 and W2, all on seed 20261201, with the paired-bootstrap intervals of §5. Reported as a descriptive
    trend; no new hypothesis.
- **A6.4 Gates:** §6, unchanged.

### A7 (2026-11-29, while the jobs ran; before they completed): walltime extensions
- **A7.1 What happened.** At about 18–22 h of run time, batch progress projected four arms beyond their requested
  walltime. The slowdown is host speed and W4's large live set (910,000); no code or input differs.
  - **W4 static arms:** S-LMI 26088938 had done 9 of 21 batches at 17.7 h, about 41 h projected; IVF 26088940 had
    done 10 of 21, about 37 h projected. Both had 24 h. A6 had set W4's walltime from W1.
  - **W3 seed-20261205 arms:** DLI-best 26079663 and IVF 26079665 had each done 10 of 20 at 22.3 h, about 45 h
    projected against 48 h.
- **A7.2 What was done.** With the author's authorisation, MetaCentrum `qextend` was applied to the running jobs:
  +24 h on 26088938 and 26088940 (now 48 h), and +12 h on 26079663 and 26079665 (now 60 h).
  - **What it does not change:** code, inputs or what is measured. Vectors scored and recall do not depend on
    walltime; timed latency is per query and unaffected.
  - **A4.3.** The rule that a job exceeding 48 h is an infrastructure failure is superseded for these two W3 jobs
    only, at 60 h.
- **A7.3 For future jobs.** W4 and W5 static arms request 48 h, as W3 does.

### A7.4 (2026-11-30, while the jobs ran; before they completed): a further extension, and two refusals
- **What happened.** At about 41–46 h of run time, the last five batches projected three arms past their walltime:
  - W3 seed-20261205 S-LMI 26079664: 17 of 20 batches at 46.0 h, 3.5 h per batch, about 54 h against 48 h;
  - W3 seed-20261205 IVF 26079665: 16 of 20 at 46.0 h, 4.0 h per batch, about 62 h against 60 h;
  - W4 S-LMI 26088938: 16 of 21 at 41.4 h, 3.2 h per batch, about 55 h against 48 h.
  - The other two running arms were projected to finish in time: W3 DLI-best 26079663 at about 52 h of 60 h, and
    W4 IVF 26088940 at about 44 h of 48 h.
  - The cause is the same as in A7.1, on slow zenon hosts: per-batch rebuilds of 1.6–2.6 h, plus evaluation.
- **What was done.** With the author's authorisation, `qextend` was requested for all three (2026-11-30, about
  12:00 CET):
  - **26079664: extended 48 → 60 h** (granted). The A4.3 exception at 60 h now covers this job as well.
  - **26079665: refused.** Its host zenon54 has an administrator reservation (`planned_reboot`, M26135946) at
    2026-12-01 02:04 CET; its 60 h walltime ends at 02:01.
  - **26088938: refused.** Its host zenon19 has an administrator reservation (`planned_reboot`, M26113769) at
    2026-11-30 18:37 CET; its 48 h walltime ends at 18:34.
  - **The author is asking MetaCentrum support** to extend past or postpone those reservations. If support grants
    an extension and the job completes, it is analysed as any other arm, and A7.5 does not apply to it.

### A7.5 (2026-11-30, before either job ended): how a killed primary arm is reported
This fixes, in advance, the handling of an arm killed by walltime or by infrastructure. No threshold, estimand or
gate changes.
- **The gate.** An arm with fewer than its plan's batches fails the §6 completeness gate. It is reported as a
  **failed gate**, with its job id, the batches completed and the cause.
- **No confirmatory verdict.** Such an arm enters no Family B verdict and no replication claim.
  - For W3 IVF and S-LMI, the replication then rests on whichever seed-20261205 arms completed; a missing arm is
    stated as missing.
  - For W4, the S-LMI cell stays empty in the Family B table and in the delete-rate sweep.
- **Descriptive only.** Its completed, gate-passing batches may be reported, labelled **incomplete, descriptive**:
  - the same W@0.90 and bootstrap (§5), with the paired arm restricted to the same batches;
  - no better, equivalent or worse label.
- **No silent rerun.** A rerun would be a new, separately authorised job under its own amendment. It is not
  planned, because a full W4 S-LMI replay projects to about 67 h on these hosts.

### A8 (2026-11-30, before any CLI primary data): the CLI arms enter the primary
Frozen by the author on 2026-11-30 ("freeze and submit"). Source: the A8 draft and the CLI pilot record on branch
`research/cli-20261128` (`research/dli/cli/CLI_PRIMARY_AMENDMENT_DRAFT.md`, `CLI_PILOT_PREREGISTRATION.md` §8–§14).
- **A8.1 Arms.** All at b_max = 500.
  - **CLI:** spec v3, frozen at `2261ddded` (MLP routing; entropy and growth triggers; DEDRIFT; replay
    ⌊0.02 · live⌋; seed 42). b_max from the Stage B pilot (CLI pilot §14).
  - **CLI-I:** CLI with the frozen 8× imbalance trigger in place of entropy (spec §5).
  - **C-CLI:** centroid-routed CLI (shared-spec addendum C1), b_max from CLI pilot §9. **Exploratory**, labelled
    as such.
- **A8.2 Implementation and its declared limits.**
  - **Stage B:** CLI hosted in the LMI shell of a Qdrant appendable Float16 Cosine segment
    (`lib/segment/src/index/lmi_index/cli_host.rs`), driven by `lib/segment/tests/cli_stage_b.rs`.
  - **What is not exercised:** the harness drives one segment directly, so Qdrant's collection, WAL and optimizer
    layers are not. WAL safety rests on the idempotent `upsert` and the segment gates G2–G4.
  - **Stage A and B are not claimed equivalent:** the §10 equivalence gate of the CLI pilot failed (§11), and the
    difference is attributed to training randomness (§12), not shown to be zero.
- **A8.3 Runs.**
  - **Plans and panels:** the primary plans and test panels used by the other arms. W1, W2 and W3 on seeds
    20261201 and 20261205; W4 and W5 on seed 20261201 (A6).
  - **Jobs.** One per (workload, seed, arm), except W3, which runs **one job per panel** (mq, ids, ood). Each W3
    job replays the full plan and evaluates one panel. That gives 6 × 3 = 18 non-W3 jobs plus 2 × 3 × 3 = 18 W3
    jobs: **36 jobs**.
    - **Why W3 is split:** the Stage B pilot's evaluation (0.95 h for 3 × 64 queries) projects to about 15 h for
      3 × 1,000 queries on a fast node, and about 30 h on the slower zenon nodes. That breaks the author's 24 h
      rule (A7.3).
    - **What it changes:** W3 panels are analysed separately in Family B anyway. A W3 panel's CLI state comes from
      its own replay of the same plan, seed and code; it is not asserted byte-identical across panels.
  - **Walltime:** 24 h per job, and 12 h for W2. A job that would exceed it is handled by A7.5. There is no
    extension and no resume.
  - **Grid:** the same budget grid as the other arms, plus 2,000,000 (gate only). Recall is G1.
- **A8.4 Estimands.**
  - **Primary.** R(CLI, Y) = mean_t W_CLI(t) / mean_t W_Y(t) for Y ∈ {E1, DLI-best, S-LMI, IVF, HNSW}, from the §5
    batch-stratified paired query bootstrap (10,000 resamples, seed 20261204).
    - Verdicts follow Family B (better, equivalent, worse).
    - Replication across the two seeds applies to W1–W3.
  - **Variants:** R(CLI-I, CLI) and R(C-CLI, CLI), on the same footing. C-CLI is exploratory.
  - **Work only.** CLI search runs in the Stage B harness, not the other arms' timed in-process path. CLI latency is
    therefore not compared; this is declared.
  - **Recorded per batch:** the maintenance path, triggers, buckets, fine-tune seconds and the reload checks.
- **A8.5 Gates per job.**
  - **Inputs:** the plan's file hashes, seed and scenario, and the corpus prefix SHA-256.
  - **Unit tests in the job:** `cli_core_synthetic_loop`, `cli_core_snapshot_restore_twin` and the segment gates.
  - **During the run:** G2 inside every maintenance, and the reload identity at batches 1, 10 and 20 (where the
    plan has them).
  - **After the run:** completeness; the G1 known answer ≥ 0.999 at the exhaustive budget on every batch and panel;
    monotone mean work.
  - **A failed gate** is reported under A7.5, never silently rerun.
- **A8.6 Job script:** `research/dli/cli/pbs/cli_primary.pbs` on `research/cli-20261128`. It refuses to run unless
  the staged commit contains this A8.
- **A7.4 update (2026-11-30, about 14:50 CET; both jobs still running).** MetaCentrum support (ticket #1568861)
  extended both refused jobs: **26088938 to 62 h** (+14 h) and **26079665 to 64 h** (+4 h). The projected finishes
  are about 56 h and 62 h. The `planned_reboot` reservations M26113769 (zenon19, 2026-11-30 18:37 CET) and
  M26135946 (zenon54, 2026-12-01 02:04 CET) were still listed after the extension. Whether they wait for the jobs
  is being confirmed with support. A7.5 applies if either job is killed.

### A9 (2026-11-30, before any A9 data): the cross-dataset study
Frozen by the author on 2026-11-30 ("freeze A9"). Source: `protocol/A9_CROSS_DATASET_DRAFT.md` (`895324b62`), copied here
without its §A9.8 checklist. Its decisions: S-LMI/4 replaces per-batch S-LMI and IVF; DreaMS is used, with the
owner informed; Euclidean and inner product enter under the 8 December gate; 100M is deferred (possible A10); one
seed. The dataset draw (A9.2) runs after this commit, and its script and output are committed before any dataset
file is touched.

#### A9.1 Question
- **The question.** Do the primary's findings hold beyond the SISAP23 LAION CLIP-768 corpus, and beyond cosine
  distance?
- **The findings tested:**
  - Family A: DLI-best needs at least 10% less work than E1 at Recall@30 = 0.90;
  - Family B: DLI-best against HNSW, and against a static LMI rebuilt every 4 batches (S-LMI/4, A9.4).
- **Why.** The primary claims nothing for datasets that were not run (§1). The supervisor suggested the VIBE
  datasets (vector-index-bench.github.io), which Plhák 2026 also used.
- **What it can claim:** per dataset, on one seed, at about 0.7–1M vectors. It makes no pooled claim across datasets
  and no claim about unrun scales.

#### A9.2 Datasets: one anchor, a random draw, one domain dataset, two other metrics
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

#### A9.3 Queries and gold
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

#### A9.4 Workloads and arms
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

#### A9.5 Estimands and decisions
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
  - maintenance seconds per batch and estimated index overhead (as `results/RESULTS_PRIMARY.md` §4);
  - each dataset's difficulty, from VIBE's local relative contrast if available;
  - the share of queries with an exact duplicate in the live set.

#### A9.6 Gates per job (as §6, plus A9.3)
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

#### A9.7 Engineering before any A9 data (none of it reads test results)
1. **HDF5 → Float16 converter, run on MetaCentrum.** It records n, d, the SHA-256 and the query count, and does
   the 1M-row subsetting of any dataset above 1M (seed 20261208), and the DreaMS query hold-out.
2. **Remove the 768-dimension constants:**
   - `emma_path/phase3_plan.py` and `fb_plan.py`: DIM from the corpus header or an argument; ε = d · 2⁻²⁴;
   - `lib/collection/src/tests/lmi_lifecycle/dli_sisap_scaling_benchmark.rs`: the `DIMENSIONS` constant, read from
     the plan;
   - `pbs/fb.pbs`: corpus path, prefix bytes and SHA as parameters per dataset;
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
- **A9 draw result (2026-11-30, after the A9 freeze commit `fba31b729`; no dataset file touched).**
  `a9/a9_draw.py` (seed 20261209) drew:
  - **in-distribution:** `arxiv-nomic-768-normalized` and `landmark-nomic-768-normalized`;
  - **out-of-distribution:** `coco-nomic-768-normalized`.
  - **No redraw was needed.** The output is in `a9/a9_draw_result.json`.
  - **An observation, not a change.** All three drawn datasets use the same embedding model (nomic, 768-d). The draw
    stands as frozen; the model diversity of A9 therefore comes from the anchor (ALIGN), DreaMS and the two metric
    datasets (mxbai, Llama), and this is stated as a limit.
- **The A9 dataset set:**
  - **cosine:** imagenet-align-640 (anchor, 1M subset), arxiv-nomic-768 (1M subset), landmark-nomic-768 (760,757),
    coco-nomic-768 (OOD, 282,360) and DreaMS (499,000 corpus + 1,000 held-out queries);
  - **gated:** agnews-mxbai-1024-euclidean and llama-128-ip.
- **A9 addendum A9.4b (2026-11-30, before any A9 run data; only preparation and smoke jobs submitted):
  standard CLI alongside a centroid CLI-best.** Decided by the author.
  - **The rule.** If the frozen CLI-best rule (A9.4) selects C-CLI, the standard CLI (spec v3, A8.1, b_max = 500)
    also runs on the A9 cosine datasets, W1 and W2.
  - **Why.** Centroid routing is a radical change to Jakubík's CLI. A9 should report the specified method as well
    as the best variant.
  - **If the rule selects CLI or CLI-I,** nothing changes.
  - **Jobs:** 5 cosine datasets × 2 workloads = 10 more, at the same walltimes. The total becomes 76 run jobs.
  - **Estimands.** Family A9-C adds R(CLI, DLI-best), R(CLI, HNSW), R(CLI, S-LMI/4) and R(C-CLI, CLI), with the
    same rule and work only. C-CLI keeps its exploratory label.
  - **DreaMS** stays in. The author informs its owners, whose group is working on it, and offers them the
    results.
- **A9 note (2026-12-01): the CLI-best choice (A9.4), recorded before any A9 CLI job is submitted.**
  - **Input.** The complete A8 analysis (`derived/primary_A8_cli.json`, 204 comparisons, MetaCentrum job
    26183741), with no other data read.
  - **Eligibility.** All 36 A8 jobs passed every gate (`research/dli/cli/PBS_MANIFEST.json`, `primary_A8`), so all
    three candidates are eligible.
  - **Scores.** The geometric mean of R(candidate, CLI) over the 12 A8 test cells (W1 ×2 seeds, W2 ×2, W3 mq / ids /
    ood ×2, W4, W5):
    - CLI 1;
    - CLI-I 0.9586;
    - C-CLI 0.4394.
  - **Choice: C-CLI.** Its score is below 0.98, so the rule does not fall back to CLI. C-CLI keeps its exploratory
    label.
  - **A9.4b therefore applies.** The standard CLI also runs.
  - **Jobs:** C-CLI and CLI × 5 cosine datasets × W1 and W2 = 20, with walltimes of 24 h for W1 and 12 h for W2.
    - **Why these walltimes are enough:** the longest A8 runs took 10.4 h on W1 and 2.0 h on W2, at 1M rows and
      768 dimensions.
- **A9.6a (2026-12-01): agnews W1 E1 rerun, authorised by the author ("yes write the note and resubmit").** No
  A9 result has been read.
  - **What happened.** Job 26183810 (agnews-mxbai-1024-euclidean, W1, E1) failed in its run phase (exit 101) during
    batch 11 of 21, after 3 h 16 min.
    - **The panic:** `No such file or directory` in the harness's `copy_dir`
      (`dli_sisap_scaling_benchmark.rs:2723`, commit `4d2f5d408`). This copies the collection's storage before each
      evaluated batch.
    - **The most likely cause:** E1's background optimizer removed a segment file between the directory listing
      and the copy.
    - **What it is not:** a gate failure. Batches 0–10 had completed. The same copy runs in every E1 job, cosine
      and other metrics alike.
  - **What we do, as in A1.1.** The job is resubmitted **once, unchanged**, on the same staged revision
    (`a9-20261130/native-4d2f5d4081f8`), with the same arguments and a 24 h walltime. No data from the failed job
    are used.
  - **If it fails again,** the cell is reported under A7.5, and batches 0–10 of the better of the two attempts are
    descriptive only. Its Family A9-A and A9-B decisions are then missing, and this is stated.
- **A9.6b (2026-12-01): reporting rules for unindexed static arms and for Float16 query rounding.** Decided by the
  author ("yes write the note and push"). **No A9 result has been read.** What the rules rest on:
  - per-batch rebuild flags and segment layouts (`batches.jsonl`: `static_rebuild`, segment live counts and
    learned bucket counts), with no work, recall or latency field;
  - plan-only audits by the PostgreSQL agent (`QDRANT_A9_INDEPENDENT_REVIEW_2026-12-01.md` and
    `QDRANT_A9_PLAN_ONLY_ADDENDUM_2026-12-01.json`, postgresql-learned-indexes commit `ff2c9dc`).
  - **Finding 1: the static arms are not fully indexed on the two small datasets.**
    - **Why.** Qdrant indexes a segment only above `indexing_threshold` (20,000 KB). This is the same mechanism
      as RESULTS_PRIMARY.md §3a.
    - **llama-128-ip W2:** about 25.7K live rows × 256 B is 6.6 MB, below the threshold. S-LMI/4 and HNSW are
      therefore **never indexed**; both are an exact full scan in every batch.
    - **llama-128-ip W1, coco-nomic-768 W1 and W2:** some rebuild batches leave a plain tail of 8.7K–72K rows,
      and on llama W1 the previous learned segment is kept. HNSW has similar tails.
    - **The other 5 datasets:** every scheduled rebuild replaced the learned segments and left no plain tail.
    - **E1 and DLI-best** index in 25,000-row units through their own optimizer, and are unaffected everywhere.
  - **Rule 1.**
    - **llama W2:** R(DLI-best, S-LMI/4), R(DLI-best, HNSW) and the CLI-best comparisons against those arms are
      reported **descriptive only**, labelled "static arm unindexed (exact scan)". No better, equivalent or worse
      label.
    - **llama W1, coco W1 and coco W2:** the A9-B and A9-C decisions against S-LMI/4 and HNSW stand. Each is
      labelled "partially unindexed", with the per-batch plain-tail fraction of the live set reported beside it.
    - **Family A9-A** (DLI-best against E1) is unchanged.
    - **The family sizes** for the Bonferroni intervals are unchanged; descriptive cells keep their interval.
  - **Finding 2: Qdrant rounds the query to Float16 before scoring Float16 storage.**
    - **Where:** both the full-scan and the bucket-scoring paths (`MetricQueryScorer`).
    - **The mismatch:** the G1 planner, here and in the primary (`fb_plan.stored_queries`), scores with the Float32
      query.
    - **The plan-only count:** gold built with the query rounded to Float16 puts native top-30 ids outside the
      frozen G1 tie set:
      - 74 times in total, all on llama-128-ip (W1 32, W2 42);
      - 0 times on every cosine A9 dataset, agnews (Euclidean) and the primary W1 and W2 plans.
  - **Rule 2.**
    - **The frozen G1 gold stays primary** for every decision.
    - **For llama-128-ip only,** every A9 decision is also recomputed with the Float16-query gold. It is reported
      beside the primary as a sensitivity analysis. Where the two disagree, this is stated.
    - **The limitation is stated:** the cosine datasets and the primary had no affected id.
  - **Also recorded (no rule change).**
    - **The Euclidean teacher** can in principle pick a farther centroid through Float32 cancellation. On
      100,000 agnews rows × 10,000 centres it agreed with exact Float64 assignment on every row.
    - **It cannot affect correctness,** because candidates are scored exactly.
- **A9.6c (2026-12-01): how the llama Float16-query sensitivity (A9.6b, Rule 2) is computed.** Authorised by the
  author ("yes write A9.6c and submit the 8 llama jobs"). No A9 result has been read.
  - **Why new runs are needed.**
    - **What the runs record:** each query's hit count (`recall30_g1`) per budget, scored against the plan's tie set
      at run time. The returned ids are not kept.
    - **So** a different gold cannot be applied to the existing runs.
  - **The gold.** Built from plan files only by the PostgreSQL agent (postgresql-learned-indexes `ccea1da`;
    MetaCentrum `a9-20261130/plans-f16q/`, read-only).
    - **It is the same plan stream,** with test-panel G1 files recomputed for a query rounded to Float16, as
      `MetricQueryScorer` does.
    - **`plan.json` sha256:** W1 `f9f655ae…`, W2 `94d7d21f…` (originals `99d7c498…` and `b1893151…`). Each
      carries `"gold_variant": "f16_query"`.
  - **The runs.** E1, DLI-best, HNSW and S-LMI/4 on llama-128-ip, W1 and W2: 8 jobs.
    - **What changes:** only the plan directory, through `a9.pbs` `PLAN_VARIANT=f16q`, which also adds `-f16q` to
      the label and checks the `gold_variant` field.
    - **What does not:** the Rust code is unchanged, so the binary source key is the same as the primary's. The
      walltimes are the same.
    - **The gates** are the primary's, applied against the variant gold.
  - **The analysis.** Every llama A9 decision (Families A9-A and A9-B; A9.6b Rule 1 still applies to W2) is
    computed from these 8 runs with the frozen estimator.
    - **Reporting:** beside the primary decision, as a sensitivity analysis. Any disagreement is stated.
    - **What it is not:** it never replaces the primary.
    - **What can differ besides the gold:** run-to-run variation (training, scheduling) also differs between the
      two sets of runs. This is stated as part of what the comparison measures.
  - **If a sensitivity job fails,** its cell is reported as missing, with no rerun.
- **A9.6d (2026-12-01): analysis conventions for A9, fixed before any A9 analysis.** Authorised by the author
  ("yes write the note and push"). No A9 result has been read; both analyzers (Qdrant side and the independent
  PostgreSQL-side implementation, postgresql-learned-indexes `1e45ba4e3`) are bound by it.
  - **Why.** The independent implementation found three passages that admit more than one reading. Each is settled
    by following the primary's rule text and `analyze_final.py`; none changes a threshold.
  - **1. Bonferroni family sizes** are the planned sizes. They stay fixed when a cell is missing, killed (A7.5) or
    descriptive (A9.6b: "family sizes unchanged").
    - **A9-A:** 14 (7 datasets × W1, W2).
    - **A9-B:** 56 (7 datasets × W1, W2 × {HNSW, S-LMI/4} × {work, latency}), counted as the primary's 30.
    - **A9-C:** 70. CLI-best (C-CLI) against {DLI-best, HNSW, S-LMI/4} over the 10 cosine cells (30), plus the
      A9.4b estimands R(CLI, DLI-best), R(CLI, HNSW), R(CLI, S-LMI/4) and R(C-CLI, CLI) over the same cells (40),
      in the same family.
    - **The f16q sensitivity rows (A9.6c)** are not new decisions. Each uses the size of the frozen decision it
      mirrors and is labelled "sensitivity (A9.6c)".
  - **2. The deciding interval** is the ordinary 95% percentile interval (§5.1: "the 95% CI upper bound is < 1";
    §5.2). The Bonferroni interval, at level 1 − 0.05 / size, is reported beside it and never decides.
  - **3. Resamples that lose attainment.** The batches are those used for the point estimate (both arms attain).
    A bootstrap resample in which any of those batches no longer reaches 0.90 for either arm is dropped as a
    whole. The number dropped is reported (`resamples_not_reached`), as in `analyze_final.py`.
  - **Agreement check.** Before any A9 result is reported, both analyzers run on the same frozen input list (paths
    and sha256). They pass if every R and CI endpoint agrees to 1e-9 relative and every decision label is
    identical. A mismatch is reported and resolved by finding the defect, never by tuning.
- **A9.6e (2026-12-02): the first agreement run failed; how it is resolved.** Authorised by the author ("yes write
  A9.6e and push"). No threshold, estimand, gate or input changes.
  - **The runs.** Both on the frozen input list (sha256 `78acc083…`), 10,000 resamples, seed 20261204, NumPy 1.26.4:
    - **Qdrant side:** `a9/a9_analyze.py` at `82d5cff00`, job 26210329, exit 0;
    - **independent side:** postgresql-learned-indexes `b09e652`, job 26210433, exit 0.
  - **The comparison** (postgresql-learned-indexes `bc1169e`, `A9_AGREEMENT_2026-12-02.md`) **failed**:
    - every R computed by both agrees (102 of 102);
    - all 16 A9-A rows agree in every field;
    - 74 of 150 rows agree in every field.
  - **The causes,** each a departure of the independent analyzer from the frozen text:
    1. **A per-query monotone-work check** in the independent estimator blocked all 34 comparisons against
       S-LMI/4 (48 rows). Amendment A3 (A3.2–A3.3) explains these per-query drops as Qdrant's static-LMI widening
       restart and allows them. Every A9 S-LMI/4 run passed its gates with 3–73 such points. W@0.90 is
       interpolated on batch-mean curves and needs no per-query monotonicity.
    2. **The resample stream.** A9.6d names `analyze_final.py` as the estimator. When a resample loses 0.90 in a
       batch, `analyze_final.ratio` rejects it and draws nothing more for that resample. The independent
       estimator drew every batch, so the two random streams diverged after the first rejection. On imagenet W2
       against HNSW this gave the same R, different intervals, and 870 against 956 rejected work draws.
       - **For latency,** `analyze_final.latency_at` holds the grid point fixed from the full panel, so a latency
         resample is never rejected. The independent estimator rejected latency resamples whenever work lost
         attainment.
    3. **Wording only:**
       - "descriptive" against "descriptive (attainment below 80%)";
       - the A9-C flag "work only against HNSW: never reported on its own (section 5.2)", carried as a label on
         one side only.
  - **The resolution.**
    - **The independent analyzer is aligned** with A3 and with `analyze_final.ratio`'s draw order and latency
      rule, with a test for each. Its comparison normalises the two wordings.
    - **The Qdrant analyzer is unchanged.**
    - **The independent side reruns once** on the same frozen input list, and the comparison is repeated against
      the unchanged Qdrant output, under the same pass rule (A9.6d).
    - **No A9 result is reported** until that comparison passes. Any remaining mismatch is reported and resolved
      the same way.
  - **Limitation, stated.** The independent rerun follows sight of the Qdrant output, so it is no longer blind.
    The pass rule is still an exact match to 1e-9 relative on every R and interval endpoint and identical decision
    labels, which cannot be approached by tuning.
- **A9.6f (2026-12-02): definitions of the A9.5 descriptive items, fixed before they are computed.** Authorised by
  the author ("prepare the descriptive job and submit it"). The A9 decisions are reported
  (`results/RESULTS_A9_CROSS_DATASET.md`); these items were not yet computed, and they decide nothing. Code:
  `a9/a9_descriptive.py`, tested in `a9/test_a9_descriptive.py`. Inputs: the primary runs of the frozen input list
  (sha256 `78acc083…`), with each file read checked against its run's `SHA256SUMS`.
  - **Maintenance** is as in `results/RESULTS_PRIMARY.md` §4.
    - **Native arms:** `ingest_seconds` over the run's analysis batches (1–20; 1–19 for the A7.5 arm), per batch.
      For S-LMI/4 it is also split into rebuild batches and the other batches.
    - **CLI arms:** the CLI's `maintenance_seconds`, and the non-evaluation batch time.
    - **Comparison across arm types:** CLI arms run in a different harness, so their maintenance is not set beside
      the native arms' as equal.
  - **Index overhead** is the `results/RESULTS_PRIMARY.md` §4 estimate, computed from the last analysis batch's topology.
    - **What counts:** the MLP router, postings and offsets per learned segment, and HNSW links for segments whose
      topology says `hnsw`.
    - **What counts as zero:** plain and appendable segments.
    - **CLI arms:** not estimated.
  - **Difficulty** is VIBE's relative contrast at k = 100: `avg_distances / distances[:, 99]`, per test query, from
    the VIBE source HDF5.
    - **The query panel:** A9's test panel is the whole VIBE test set on every VIBE dataset.
    - **What is reported:** the median and quantiles. It is undefined where either value is ≤ 0.
    - **Not available:** DreaMS.
    - **imagenet and arxiv:** VIBE's values are for the full dataset, not the 1M subset.
  - **Duplicate share:** per batch, the number of test queries whose Float16 rounding is byte-identical to a live
    row of `corpus.f16`.
    - **The live set** is rebuilt from the plan and checked against its `live_sha256`.
    - **Scaled copies** are not counted.

### A10 (2026-12-02, before any A10 data): filter selectivity, memory budget and distributed scale (Task 4.3)
Frozen by the author on 2026-12-02 ("freeze A10"). Source: `protocol/A10_TASK43_DRAFT.md` (`f4a5d2782`), copied here with
its two open items settled as rules (A10.7). No A10 code that reads data exists, and no A10 data exist.

#### A10.0 Why, and what it may claim
- **The source.** The supervisor's Task 4.3 asks for a benchmark that varies:
  - update and delete rate (done: primary W1–W5);
  - drift (done: W3 and A9's OOD dataset);
  - **filter selectivity, memory budget and distributed scale** (not done).
- **Uniform questions.** The same three questions are asked of the PostgreSQL implementation by its own agent,
  under its own preregistration.
- **What it may claim.** One corpus and one seed. The claims are about the conditions run, not about filtering,
  memory or distribution in general.
- **The corpus: the primary's SISAP23 LAION 1M.** It is the corpus the primary's arms, plans and gold were
  validated on, so A10's numbers sit directly beside the primary's. A9 datasets are not rerun.
- **Arms:** E1, DLI-best, HNSW (m = 16) and S-LMI/4, frozen as in A9.4. CLI and C-CLI are not run in A10.

#### A10.1 Filter selectivity (F)
- **The filter.** Each point carries an integer payload r = hash(point id) mod 10,000, independent of its vector.
  This is the `ind` family of the 2026-11-19 filter study (`research/lmi/filtering/`).
  - A query with selectivity s filters on r < 10,000·s;
  - s ∈ {1, 0.3, 0.1, 0.03, 0.01, 0.003};
  - s = 1 is the unfiltered control and should reproduce the primary.
  - **Every arm** gets a Qdrant payload index on r. HNSW uses Qdrant's filterable HNSW, which includes its
    payload-based plan switch.
- **Gold.** Filtered G1: the stored-representation top 30 with the tie set, over the live points that match.
  - Recall uses k_eff = min(30, m), where m is the number of live matches; for s = 0.003 at 100K live points,
    m ≈ 300.
  - It is built by the planner, so new plan directories are needed: one per (workload, s).
- **Workloads:** W1 (insert-only) and W2 (constant size, 100% deletes), each 1 + 20 batches. The plan stream is
  the primary's (seed 20261201).
- **The metric.** W@0.90 under filtered G1 and latency at that point, exactly as §4/§5.
  - **Work** counts every vector scored, including the exact plan's scoring of the matches.
  - **Also recorded:** the share of queries taking each physical plan (exact or routed) and the routed plan's
    widenings.
- **Estimands, per (workload, s):**
  - **Family F-A:** R(DLI-best, E1), with the §5.1 rule;
  - **Family F-B:** R(DLI-best, HNSW) and R(DLI-best, S-LMI/4) on work and latency, with the §5.2 rule.
  - **Family sizes are fixed now:** F-A 12, F-B 48.
- **Engineering, the blocking item first:**
  1. **The budget under a filter.** The learned segment's filtered search ignores the request's budget: the routed
     plan always starts at the configured `nprobe` and doubles it until top-k is filled. To trace a W@0.90
     curve, the routed plan must take its starting probe width from the request, as the unfiltered path does.
     - **The widening safeguard stays.** It is what makes the last step exact.
     - **The exact plan** has a single cost point, so it needs no change.
     - **The research entry points already exist** (`filtered_plan_at`, `filtered_search_research`; static-LMI
       study 2026-11-19); A10 wires the same into the request path behind the research feature.
  2. **Payload:** harness inserts carry r; each collection creates the payload index on r before batch 0.
  3. **Filtered gold** in `fb_plan.py`, with known-answer tests at small n.
  4. **Gates as §6,** plus: at the exhaustive budget, filtered G1 recall = 1.0 for every arm and every s.
- **Jobs:** 4 arms × 2 workloads = 8. Each job sweeps all 6 selectivities in its evaluation phase, so the index is
  built once per arm.
  - **Cost:** about 6× the primary's evaluation time per batch. Job lengths are estimated from the primary's job
    logs before submission. Any job projected above 24 h is split into batch windows (24 h rule).

#### A10.2 Memory budget (M)
- **The question.** When the memory available is smaller than vectors plus index, what Recall@30 and latency does
  each arm deliver, at the budget that reaches 0.90 with unlimited memory?
- **The setup.**
  - **Storage:** vectors on disk (memory-mapped, `on_disk: true`), HNSW graph on disk, learned-index files as Qdrant
    stores them.
  - **The cap:** the PBS job's memory limit. The cgroup counts page cache, so it caps the vector cache.
- **The snapshot:** the end of W1 (1M live points).
  - **Build job,** one per arm, with full memory: it builds the collection and saves its storage.
  - **Evaluation jobs,** one per (arm, budget): they reopen the saved storage read-only (the harness already
    supports `DLI_REOPEN_COLLECTION_ROOT`) and measure.
- **The budgets,** relative to each arm's footprint F (vectors plus index on disk) plus the measured process base
  B (harness, plan, gold; from a full-memory run): B + {1.0, 0.5, 0.25} · F.
- **Measured:**
  - Recall@30 and latency (p50, p95) at each arm's frozen unlimited-memory W@0.90 grid point;
  - latency cold (first pass) and warm (third pass);
  - major page faults (`/proc/self/stat`).
- **Arms:** DLI-best, HNSW and S-LMI/4. E1 adds nothing here: it has DLI-best's layout.
- **Estimands:** descriptive only, with no decision family. The question is a curve, and the budget levels are
  chosen by the design rather than by a hypothesis.
- **Rule exception.** The evaluation jobs must request less than 96 GB, because the budget is the job's memory
  limit. This needs the author's explicit exception to the 96 GB rule. Build jobs keep 96 GB.
- **Jobs:** 3 build jobs, plus 3 arms × 3 budgets = 9 evaluation jobs, all short.
- **The risk.** If the harness's own memory (plans and gold) is a large part of the budget, the cap squeezes the
  harness, not just the index. B is therefore measured first, and the budgets are set from it before any A10
  evaluation data.

#### A10.3 Distributed scale (D): a real multi-node cluster, behind a feasibility gate
- **The question.** How do work, latency and maintenance change when the same data are split over S shards on S
  nodes, each shard with its own index, with queries fanned out over the network and merged?
- **The design (author's choice, 2026-12-02): a real Qdrant cluster.**
  - Qdrant runs in distributed mode (Raft, peer-to-peer gRPC) on S PBS nodes of one multi-node job.
  - The collection has S shards, one per node, with points placed by Qdrant's hash. Each shard runs its own
    E1/DLI-best hierarchy (or HNSW).
  - S ∈ {1, 2, 4}. S = 8 is added only if the gate below passes by 14 December with time to spare.
  - Queries are sent to one node, which fans out to the others.
- **What this needs, none of which exists today.** The DLI is reachable only from the in-process test harness:
  1. **The server build:** the `qdrant` binary built with the research features (`dli-research`, `lmi-training`).
  2. **Enabling DLI in a running server:** the coordinator is activated only by test code today
     (`FINAL_IMPLEMENTATION_STATUS.md`). A10 adds a research-only collection setting that enables it at
     collection creation.
  3. **The budget through the API:** a research field in `SearchParams` carrying the DLI budget and policy,
     passed through REST and through the internal gRPC that forwards a search to remote shards.
  4. **The client driver:** a Python driver that replays the plan's batches over REST, queries at each budget and
     writes the same `rows.jsonl` / `timed_rows.jsonl` as the harness. Work is the sum of the per-shard counters
     returned in a research response field.
  5. **Lifecycle:** no shard transfer or replication. Each shard is created on its node and stays there, so the
     unproven close/reopen recovery is not on the path.
- **The feasibility gate, frozen now.** By **14 December 2026**:
  - a 2-node PBS job runs the research server;
  - it creates a 2-shard DLI collection;
  - it ingests the 100K smoke plan;
  - at the exhaustive budget, its recall equals the in-process harness's on the same plan (G1 known answer 1.0);
  - its summed work counter matches the in-process 2-shard total on the same queries.
- **If the gate fails, or is not met by 14 December:** A10.3 falls back to the frozen local-shard design (below),
  and the failure and its cause are reported. No further multi-node attempt is made before the freeze.
- **Fallback, local shards on one node.** The in-process harness with `shard_number` S ∈ {1, 2, 4, 8} in one
  process. Network cost is excluded, and this is stated as a limit.
- **Workload, either way:** W1, 1 + 20 batches, primary plan stream.
- **The metric.** W@0.90 under G1, with work summed over shards. Also: end-to-end latency at the client (multi-node)
  or the fan-out latency (local), and maintenance seconds per batch, per shard and in total.
- **Estimands,** per S > 1 against S = 1 for the same arm, in Family D with the §5.2 rule on work and latency:
  - R(arm at S, arm at 1) for DLI-best and HNSW;
  - also R(DLI-best, HNSW) at each S.
  - **Family size, fixed now:** 3 values of S > 1 × (2 + 1) × 2 metrics = 18, whichever design runs. S = 8 cells
    that are not run are reported as not run.
  - **S = 1 runs under the same design** (the same server and driver, or the same harness build), never borrowed
    from the primary.
- **Jobs:** multi-node, (DLI-best, HNSW) × S ∈ {1, 2, 4} = 6 jobs of 1–4 nodes; local fallback, 2 × 4 = 8 jobs.
  - **Node requests:** multi-node jobs request whole nodes of the same type (`cpu_vendor` fixed), so node speed does
    not differ within a job.

#### A10.3a Dated deviation, 2026-12-05: nodes are not requested whole (author's decision, before any A10.3 data)
- **What changed.** A10.3 "Node requests" asked for whole nodes (`place=scatter:excl`). The 15 main runs (26278731–45,
  turin, whole nodes) waited about 19 h without starting: a whole-node request needs completely empty nodes, and at the
  time no turin node (0 of 52) and at most 3 nodes of any AMD cluster were empty. The author dropped `excl`
  ("drop excl for A10.3"). The runs keep one node per shard (`place=scatter`), one cluster (turin) and one CPU vendor,
  8 dedicated cores and 96 GB per node (PBS cgroups); other users' jobs may run on the same nodes.
- **Consequences, stated with the results.** Work at W@0.90 (summed `dli_scored` / `vectors_scored`) is a counter and is
  unaffected. Latency (end-to-end at the client) may include interference from co-located jobs (memory bandwidth,
  shared cache, network): the latency ratios of Family D carry this caveat. The S = 1 runs use the same placement.
- **Engineering consequence.** Since two jobs may share a node, each job derives its HTTP, gRPC and P2P ports from its
  job number (base 20000 + 3 × (job number mod 3000)) instead of the fixed 6333–6335; tested locally (server listens
  on the three given ports only). Nothing else in the job, the driver, the gates or the analysis changes. The queued
  jobs were cancelled before starting (no data) and resubmitted; recorded in `a10/PBS_MANIFEST.json`.

#### A10.3b Dated rule, 2026-12-05: the 96 GB limit is per node (author's decision)
- **Rule.** The campaign's memory limit of 96 GB per job reads, for jobs that span several nodes, as **96 GB and 8
  CPUs per node**: a job over S nodes requests S × 96 GB and S × 8 CPUs. Single-node jobs are unchanged (96 GB). The
  existing exceptions stand (A10.2 evaluation caps; A13 up to 384 GB).
- **Why.** Task 4.3's distributed-scale question is what adding nodes does. Fixing the job's total (8 CPUs and 96 GB split
  over S nodes) would instead measure splitting one machine's resources, a different experiment. A10.3 (frozen before
  this note) already requests 8 CPUs and 96 GB per node; this note records the reading the author had authorised with
  it, so no A10.3 job or number changes.
- **Both engines.** The same rule applies to the PostgreSQL multi-node runs (D-PG), so that Family D asks the same
  question in Qdrant and PostgreSQL.

#### A10.4 Gates, analysis and agreement
- **Gates** as §6 per job, plus the A10.1 filtered known answer.
- **Analysis.** `analyze_final.py` unchanged, with the new families added as A9 did.
- **Agreement.** The two-analyzer agreement (A9.6d) applies again before any A10 result is reported.

#### A10.5 Timeline (author's decision, 2026-12-02: the results freeze moves to about 10 January 2027)

| Step | Estimate | Target |
|---|---|---|
| Engineering: filtered budget path, payload, filtered gold, reopen evaluation | 5–7 days | 9 Dec |
| Multi-node engineering and its feasibility gate (A10.3, in parallel) | 7–10 days | gate by 14 Dec |
| Smoke runs (100K): F, M and D | 1–2 days | 11–15 Dec |
| Jobs: F 8 (some split), M 12, D 6–8 | 3–5 days of wall time | by 22 Dec |
| Analysis and agreement | 2–3 days | by 31 Dec |
| Slack: a failed gate, a second smoke run, the holidays | about 10 days | **freeze about 10 Jan** |

- **What still holds the old date:** the A9 descriptive items and Codex's review of the A9 document. They are
  independent of A10 and finish before 20 December.

#### A10.6 Decisions taken by the author (2026-12-02)
1. **Freeze:** moved to about 10 January 2027.
2. **The 96 GB exception:** granted for the memory-budget evaluation jobs only (A10.2); build jobs and all other
   jobs keep 96 GB.
3. **Distribution:** a real multi-node cluster, behind the A10.3 feasibility gate with its local-shard fallback.
4. **Correlated filters:** added as an exploratory family (below), with no decisions.
5. **The corpus:** the primary's LAION 1M (recommended; the author raised no objection).

#### Correlated filter family (exploratory)
- **The definition.** r_c = the point's k-means cluster (k = 100, spherical, seed 20261211, fitted on batch 0) mapped
  to a rank in a fixed random order of the clusters. Selectivity s keeps the clusters of lowest rank whose sizes
  sum to about s of the corpus.
- **Why exploratory.** The filtered set is then aligned with the routing, which is the realistic case for
  category filters. It was not part of any frozen hypothesis, and the 2026-11-19 study also kept its correlated
  family exploratory.
- **Scope:** s ∈ {0.1, 0.01}, W1 only, every A10.1 arm, inside the same jobs (one more evaluation pass).
- **Reporting:** descriptive only, R with 95% CIs, never a decision.

#### A10.7 Rules for the two items left open in the draft
- **s = 0.003 under W2.** It is kept. It is dropped only if the 100K smoke plan, which is not the test panel,
  has fewer than 30 live matches for any test query in any batch. The decision is recorded before any A10 test
  job.
- **The process base B (A10.2).** It is measured as the peak resident memory of a full-memory evaluation job on
  the smoke plan, not on the test panel. The three budgets are then fixed from it, and recorded as a dated note
  before any memory-budget evaluation job.

#### A10.7a Dated note, 2026-12-02: s = 0.003 under W2 is dropped
- **Recorded before any A10 test job.** The smoke job (26219235, commit 4c4db9a5e) built the 100K W2 smoke plan;
  its `val_ind_0.003` set has between 19 and 39 live matches per batch (minimum 19, batch 5). That is fewer than 30,
  so the A10.7 rule applies as frozen: **s = 0.003 is dropped under W2.** W1 keeps all six selectivities.
- **Literal application.** The 1M test plans have at least 267 live matches for W2 s = 0.003 in every batch, so the
  set would have been usable at full scale. The rule names the smoke plan, so it is applied as written and not
  reinterpreted after seeing the 1M counts.
- **Family sizes.** F-A has 11 estimands instead of 12, F-B 44 instead of 48 (W2 loses one s for each comparison).
  Multiplicity corrections use these sizes.

#### A10.8 The monotone-work gate under a filter (FROZEN by the author, 2026-12-02)
- **Status.** Drafted at the author's request and frozen by the author on 2026-12-02 ("freeze A10.8"), before any
  A10 test-panel row was read. Jobs already running (HNSW 26226683-85, S-LMI4 26226699-702) evaluate the §6.6
  gate unchanged inside the job; for the A10 analysis, every A10 run's gates are re-evaluated with this rule
  (`a10_gates.py`) on the kept rows.
- **Why.** Under a filter, every learned arm has two physical plans, and the cost-based choice between them moves
  with the knob:
  - **Plan switch.** A learned member (DLI) or the segment (S-LMI) takes the exact plan once the estimated matches
    fit in the postings the knob would read. The smoke run (26219235, validation panel) shows S-LMI4 scoring
    94-148 vectors at nprobe 32 on the routed plan and 64-75 at nprobe 64 on the exact plan (W1 val_ind_0.003,
    batch 4). This is Qdrant's static-LMI break-even rule, a production code path.
  - **Widening restart.** A routed plan that finds fewer than 30 matches widens and scores again, as in A3.2, but
    under a filter the first pass is not bounded by K: it scores the selected candidates that match.
  - So work is not monotone in the knob by construction, for reasons A3.3 does not cover (its bound of K and its
    n -> 2n step condition do not hold).
- **The rule (filtered sets only, A10.1 and A10.6).** A drop in batch-mean work from knob i to knob i+1 is accepted
  as a filtered plan transition when every query whose work falls on that step meets at least one of:
  1. **Plan switch:** its exact-plan share is higher at knob i+1 than at knob i. The share is
     `filtered_exact_plans` for S-LMI, and `filtered_route.exact_members / (filtered_route.widenings + 1)` for
     E1 and DLI-best;
  2. **Widening restart:** it widened at knob i (`widened > 0` for S-LMI, `filtered_route.widenings > 0` for E1
     and DLI-best).
  - Accepted drops are listed in `filtered_transition_points`, with the count of queries under each condition.
    Any other drop fails the gate and is listed in `non_monotone_points`, as before.
  - HNSW records no plan, so this rule never accepts an HNSW drop.
  - The unfiltered gates, A3.3 and the s = 1 sets keep their rules (s = 1 has no plan switch: every point matches).
- **What does not change.** W@0.90, its interpolation in knob order, the bootstrap and the decision rules (§4-§5).
- **Disclosure, descriptive.** For every F-A and F-B estimand, the number of batches whose W@0.90 bracket (the two
  knobs it interpolates between) contains an accepted transition, per arm.
- **The direction of this change.** It applies to every learned arm: to S-LMI4, a baseline whose production plan
  switch causes the drop, as well as to E1 and DLI-best. It moves no threshold and no estimand. It is drafted
  before any test-panel row of a learned arm has been read: HNSW and S-LMI4 test jobs are running, and nobody has
  opened their outputs.

### A11 The collection-level CLI and production-path latency (FROZEN by the author, 2026-12-03)
- **Status.** Drafted at the author's request after CLI Stage C (`research/dli/cli/CLI_STAGE_C.md`) and frozen by the
  author on 2026-12-03 ("freeze A11"), before any A11 run.
- **Why.** A8 and A9 measured CLI work in Stage B, a harness driving one segment, so CLI latency was never compared
  (A8.4). Stage C hosts CLI in an ordinary Qdrant collection. On a synthetic plan it reproduces Stage B's work and
  recall exactly (864 of 864 rows), so the A8 work results stand. What Stage C adds is latency on Qdrant's production
  search path.
- **The comparison must use one path for every arm.** The primary timed each arm on a flushed segment copy
  (`run_timed`), below the collection layer. A11 times **every arm through `Collection::search`** in the same kind of
  job: CLI and C-CLI (Stage C, `dli_budget`), DLI-best (the server DLI path, `dli_budget`) and HNSW m = 16 (`hnsw_ef`).
  S-LMI is left out: its knob (nprobe) has no request parameter on the collection path.
- **Runs.** W1 and W2, primary plans, seed 20261201, test panels, 1 + 20 batches; one job per (arm, workload) = 8 jobs,
  each ≤ 24 h. CLI writes one point per update in plan order (Stage C); every arm uses the same write path.
- **Measured per batch.** For every query and knob of the arm's grid: G1 recall, work (`dli_scored` for the learned
  arms; for HNSW Qdrant's scorer counter over the request, `scoring_work_snapshot`) and single-query latency of
  `Collection::search` (one untimed warm pass, then a timed pass).
  - **Grids:** the primary's (DLI budgets 1,000 – 2,000,000 for CLI, C-CLI and DLI-best; HNSW ef 30 – 2,048).
  - **Writes:** each arm's primary ingestion (DLI-best and HNSW as in the primary harness; CLI one point per update,
    as Stage C). CLI and C-CLI use b_max = 500 and 8 training threads, as A8.
- **Estimands (descriptive, no decision family).** Per (workload, pair), latency at each arm's W@0.90 grid point
  (first crossing), R = mean_t latency_X / mean_t latency_Y with the §5 bootstrap (10,000 resamples, seed 20261204).
  Pairs: CLI and C-CLI against DLI-best and HNSW, and C-CLI against CLI.
- **Gates per job.** Ledger (live set per batch), completeness, known answer (mean G1 recall ≥ 0.999 at the exhaustive
  budget for the learned arms; at Qdrant's exact search for HNSW, recorded as its own row), and timed answers equal to
  the work rows (asserted in the harness).
  - **Reported, not gated:** for CLI and C-CLI, the share of (batch, query, budget) rows whose work and recall equal
    A8's Stage B rows of the same plan. CLI's fine-tuning is not bit-reproducible across hosts (design note §7), so a
    difference there may be the host's; Stage C's equivalence with Stage B is shown on one host (864 of 864 rows,
    `CLI_STAGE_C.md`).
- **What it cannot claim.** Latency outside this machine class and single-thread request latency only; concurrency
  and write throughput are not measured.

#### A10.7b Dated note, 2026-12-03: the process base B and the A10.2 budgets
- **Recorded before any memory-budget evaluation job.** Base job 26257457 (smoke plan 100K, validation panel; full
  memory) measured the evaluation processes' peak resident memory: DLI-best 300,868 KiB, S-LMI4 307,012 KiB, HNSW
  287,968 KiB (`/usr/bin/time`). **B = 307,012 KiB** (314,380,288 bytes), the largest (`A10_2_ENGINEERING.md`). Each
  arm's full-memory answers on its kept snapshot equal its build's timed replay (192 of 192 rows, all three arms).
- **F** = vectors plus index on disk, the snapshot without its write-ahead log (definition corrected the same day,
  before any capped job): DLI-best 1,706,389,156 bytes (build 26257391), HNSW 1,667,681,552 bytes (build 26257393);
  S-LMI4 when its build (26257394) completes.
- **Budgets B + f·F,** the PBS memory limit of each evaluation job, rounded up to MiB:

  | Arm | f = 1.0 | f = 0.5 | f = 0.25 |
  |---|---|---|---|
  | DLI-best (knob: budget 14,000) | 1,928 MiB | 1,114 MiB | 707 MiB |
  | HNSW (knob: ef 45) | 1,891 MiB | 1,096 MiB | 698 MiB |
  | S-LMI4 (knob: nprobe 64) | 1,862 MiB | 1,081 MiB | 691 MiB |

  The S-LMI4 row was added at 19:15 UTC on 2026-12-03, after its build (26257394: F = 1,637,205,850 bytes without
  the WAL) and before its evaluation jobs.

### A12 (FROZEN by the author, 2026-12-04, before any A12 number was computed): the promised secondaries, amortized cost, and the translation to the prior theses
- **Status and honesty.** Written after the primary, A8, A9 and A10.1 results were read. Item 1 only fulfils §4's
  promise ("Secondary, all reported"), which was made before any data. Items 2 and 3 are **post hoc and descriptive**:
  their definitions and grids are fixed here, before they are computed, every cell is reported, and no decision is
  drawn from them. Nothing in §5 or in any family changes.
- **Why now.** A comparison of this work with the FI MU literature (LMI 2021 to the 2026 DLI/CLI theses) found that:
  - §4's secondaries were never produced;
  - the prior theses report recall at a fixed budget (n_candidates = 50K), QPS, IPS/DPS and memory;
  - the group's DaWaK 2025 paper (Slanináková et al.) defines an amortized cost that puts build and search cost on
    one axis, which is exactly the trade-off this thesis concludes with.

#### A12.1 The §4 secondaries (from data already on MetaCentrum; no new runs except item e)
Scope: the primary runs (W1–W5, both seeds where they exist, every arm in `results/RESULTS_PRIMARY.md`), test panels, batches
1–20 (W3: 0–19), the same admitted runs as the primary analysis. Reported per arm, workload, panel and seed.
a. **Recall@30 (G1) at 50K vectors scored.** Per batch: the arm's mean recall and mean work at each grid point; linear
   interpolation of mean recall in mean work between the two grid points bracketing 50,000. If every grid point does
   more than 50K work: "not reachable". If none reaches 50K: the recall at the largest grid point, marked "≤ 50K
   (max work W)". Reported as the mean over batches, with the per-batch range.
b. **Recall against the Phase 3 source gold** (`recall30`, plain top-30 without ties) at each arm's W@0.90 grid
   point (first G1 crossing), beside its G1 recall there: mean over batches.
c. **Space:** index bytes on disk where the run recorded them; peak RSS per job from `/usr/bin/time -v` (maximum
   resident set size) in each job's logs; PBS `resources_used.mem` as already reported. The three are kept separate.
d. **Counters,** where the arm's rows carry them (visited postings, distinct candidates, dead postings scored, exact
   fallbacks): means at the W@0.90 grid point. Counters an arm lacks: "unknown".
e. **Concurrent service runs (`dli_service_workload`)** were promised and never run. **Author decision
   (2026-12-04): option (ii).** They are recorded as not run, a deviation from §4 stated in the results; no
   concurrent-load claim is made.

#### A12.2 Amortized cost per query (post hoc, descriptive; DaWaK 2025's AC adapted to a batched stream)
- **Definition.** For arm X on workload W, over batches 1–20:
  AC_X(QF) = SC_X + MC_X / (QF · I), where
  - SC_X = mean over batches of the single-thread p50 latency (s) at X's W@0.90 grid point (the primary's timed rows);
  - MC_X = mean maintenance seconds per batch (`derived/primary_space_maintenance.json`: writes plus the arm's index
    maintenance or rebuild);
  - I = points inserted per batch (45,000 in every primary workload);
  - QF = queries served per inserted point.
  Work and seconds are not added: AC is in seconds only. A work-based variant replaces SC by W@0.90 and is reported
  only beside it, without MC.
- **The grid, fixed now:** QF ∈ {0.001, 0.01, 0.1, 1, 10, 100, 1000}.
- **Break-even:** for DLI-best against each Y ∈ {S-LMI, IVF, HNSW, E1}, QF* = (MC_DLI − MC_Y) / (I · (SC_Y − SC_DLI)),
  reported when it is positive and finite; otherwise "DLI-best never cheaper" or "always cheaper".
- **Caveats stated with the table:** maintenance and latency were measured on different nodes; maintenance uses the
  arms' build threads (`QDRANT_DLI_BUILD_CPUS`), latency one thread; W3 seed 20261205 IVF failed its gate and is
  descriptive only (A7.5).

#### A12.3 Translation table to the prior theses' units (descriptive)
Per arm and workload: Recall@30 at 50K (A12.1a); single-thread QPS = 1 / mean latency at the W@0.90 point; IPS =
I / mean (writes + maintenance) seconds per batch; DPS likewise for the deleted points, on W2, W4, W5; index overhead
(B per point) and peak RSS separately. Beside them, the values printed in Sommerová Tables 4.8–4.9 and Plhák §5.2,
with their dataset, scale, budget and hardware. Only directions are compared; the guide's caveats apply (memory means
three different things; fixed-budget recall depends on soft budgets).

#### A12.4 Checks
- The two-analyzer rule (A9.6d) applies to A12.1a, A12.1b and A12.2: the independent analyzer recomputes them from the
  same rows and logs, 1e-9 relative on every value.
- Code: an `a12_secondaries.py` with tests on synthetic rows (interpolation edge cases: below, above and bracketing
  50K; break-even signs), run on MetaCentrum; only its JSON comes back.

### A13 (FROZEN by the author, 2026-12-04, before any 100M data were read): scale, the 1M conclusions at 100M
- **Why.** Every prior FI MU thesis on dynamic learned indexes evaluates at 10M, and Plhák also at 100M; the primary
  rests on 1M. The question is whether the primary's insert-only conclusions keep their direction at 100M:
  DLI-best against E1 (Family A) and against HNSW (Family B). Requested by the author on 2026-12-04 ("the 100M will be
  done at the end").
- **What it may claim.** One corpus, one seed, one workload (insert-only). Directions at 100M beside the 1M results;
  no pooled estimate across scales.

#### A13.1 Data (prerequisite, before anything else)
- **Corpus:** the SISAP 2024 Indexing Challenge LAION 100M (768-d CLIP, Float16), the dataset Sommerová and Plhák
  used at 100M. Downloaded from the challenge's official files to MetaCentrum storage, with the published checksums
  verified; ~154 GB as Float16. **Storage:** the destination's quota must hold it plus the plan and the run
  directories; checked before the download (the author may need to request a quota increase).
- **Queries:** 1,000 test queries and 1,000 validation queries drawn (seed 20261213) from the challenge's public query
  set, which is disjoint from the corpus. The private query set is not available and not used.

#### A13.2 Workload and gold
- **W1-100M, insert-only:** batch 0 inserts the first 10M rows (10%), then 20 batches of 4.5M rows, in corpus order,
  ending at 100M live. The same shape as the theses' batched protocol and as the primary's W1.
- **Evaluated batches:** {0, 5, 10, 15, 20} (batch 0 descriptive, as in the primary), chosen now for cost; every batch
  is ingested.
- **Gold:** G1 (top-30 with the tie set) over the live rows of each evaluated batch, stored representation, from one
  streaming exact pass per batch prefix (insert-only: each prefix's top-30 is computed incrementally while the rows
  stream). Known-answer tests at small n, as `fb_plan.py`.

#### A13.3 Arms
- **DLI-best, E1, HNSW m = 16**, configured as in the primary.
- **IVF rebuilt every 5 batches** (author decision, 2026-12-04): the primary's IVF arm (10,000 buckets, Qdrant-native
  centroid routing), rebuilt after batches 0, 5, 10, 15 and 20, so every evaluated batch is freshly rebuilt and the
  batches between keep new rows in the appendable plain segment, as S-LMI/4 does (A9.4).
- **Not run, stated as a limit:** S-LMI (rebuilt per batch or per 5 batches) and the CLI arms.

#### A13.4 Measurement
- **W@0.90** (G1, first crossing), **single-thread latency** at that point, **maintenance seconds per batch**, peak RSS,
  index overhead; R(X, Y) and the bootstrap as §5.
- **Grids** are fixed by a selection pilot on the validation panel at batches 0 and 5 (DLI budgets extended above
  2,000,000 and HNSW ef above 2,048 only if 0.90 is not bracketed), then frozen in a dated note before any test row.
- **Parallel query evaluation** (engineering, below): the work pass and the warm pass run queries on all of the job's
  threads; the timed pass stays sequential, so latency keeps the primary's definition.

#### A13.5 Families (fixed now)
- **Family A-100M** (size 1): R(DLI-best, E1), work, the §5.1 rule.
- **Family B-100M** (size 4): R(DLI-best, HNSW) and R(DLI-best, IVF/5), work and latency, the §5.2 rule with A2.
- The 1M W1 values are shown beside them; no test across scales.

#### A13.6 Engineering and gates
- **E-1, parallel evaluation:** a thread pool for the work and warm passes in `dli_phase3_workload`; per-query work
  comes from request-scoped counters, so rows must equal the sequential run's. **Gate:** on the 1M W1 plan, a
  parallel run's work rows equal the primary run's rows (W1 seed 20261201) for every arm.
- **E-2, ingest across jobs:** ingesting 100M exceeds one 24 h window for HNSW and probably for the DLI arms. The
  collection is persisted at a batch boundary and reopened by the next job (`DLI_REOPEN_COLLECTION_ROOT`, as A10.2),
  with the live-set digest checked at reopen. Each window ≤ 24 h.
- **E-3, memory (author decision, 2026-12-04: option a).** 100M Float16 vectors alone are ~154 GB, above the 96 GB
  job rule. A13 jobs are exempt: they request up to 384 GB, sized from the measured footprint (vectors + index +
  harness) with headroom, so the vectors stay in page cache and latency is comparable with 1M. The request and the
  peak RSS are recorded per job. The exception covers A13 jobs only.
- **Gates per job** as §6 (ledger, completeness, monotone work with A3.3, known answer at the exhaustive knob, timed =
  work rows), plus the reopen digest.
- **Agreement:** the two-analyzer rule (A9.6d).

#### A13.7 Schedule and stop rule
- Order: storage and download (A13.1) → plan and gold job → E-1 gate → selection pilot → grid note → ingest and
  evaluation windows → analysis and agreement.
- **Stop rule:** if the test-panel runs cannot complete by the results freeze (about 10 January 2027), A13 is reported
  as not completed, with whatever pilot evidence exists marked descriptive; the 1M conclusions stand as the thesis's.

#### A13.6a Dated note, 2026-12-04 (before any 100M data): the E-1 parity gate, made exact
- **Found while building E-1:** two *sequential* runs of the HNSW arm on the same synthetic plan differ in 96 of 192
  rows, because Qdrant's multi-threaded graph build is not deterministic. DLI-best and IVF rebuild identically. So
  "a parallel run's rows equal the primary run's rows" (A13.6) cannot hold for HNSW whatever the evaluation does.
- **The gate is therefore defined on one snapshot:** with `DLI_EVAL_PARITY=1`, every evaluated batch is evaluated
  twice in the same job on the same flushed copy, with `DLI_EVAL_THREADS` threads and with one thread
  (`batch_NN/parity_sequential/`), and every row of `rows.jsonl` (and `reference_costs.jsonl`) must be equal once
  `elapsed_ns` is removed; the job stops otherwise. This tests exactly what parallelism could change.
- **Local check (synthetic plan, 3 batches, 4 threads):** DLI-best 656, HNSW 64 and IVF 80 rows per batch, all equal.
- **On MetaCentrum,** the gate runs on the 1M W1 plan for every A13 arm before any 100M job.

#### A13.8 Dated amendment, 2026-12-06 (FROZEN by the author 2026-12-06, before any A13 data): a 10M fallback
- **Why.** A13.1's sources are gone: the official 100M URL and the 2023 S3 bucket return 404, the organiser's server
  for the 2024 queries and gold does not answer (job 26277053, 2026-12-04). The group's copy is most likely in the
  project storage `fi-lmi-data`, which this account cannot read (checked 2026-12-06); access has been requested from
  the supervisor. No VIBE collection reaches 100M (largest file 64 GB, about 20M vectors; checked 2026-12-06).
- **Decision rule, fixed now.** If the 100M corpus is readable on MetaCentrum with its md5
  (`9d8ee3347b1edf136b3ef38162ac05c3`) verified by **2026-12-13, 23:59 CET**, A13 runs at 100M as frozen (A13.1–A13.7).
  Otherwise A13 runs at **10M** as below. The branch is decided once on that date, recorded in the manifest, and not
  revisited; in particular it is not changed after any A13 row is read.
- **The 10M branch** (A13-10M). Everything in A13.2–A13.7 and A13.6a holds, with these substitutions:
  - **Corpus:** the SISAP 2023 LAION2B 10M file already on MetaCentrum (`laion2B-en-clip768v2-n=10M.h5`, md5
    `c05e4b1d2b2a0c7663ac9767753e25e1`, 10,120,191 rows; flat Float16 corpus sha256 `f5868d6e…16e5`), its first
    10,000,000 rows in corpus order. The primary's 1M corpus is the first 1M rows of the same file.
  - **W1-10M:** batch 0 inserts the first 1M rows (10%), then 20 batches of 450,000 rows, ending at 10M live: the
    primary W1 shape (100K + 20 × 45K) scaled by 10. Evaluated batches {0, 5, 10, 15, 20}, as A13.2.
  - **Queries:** 1,000 test and 1,000 validation queries drawn (seed 20261213) from the 2023 public query set
    (`public-queries-10k-clip768v2.h5`, md5 `257b9eb3f7f25776e0d33b22451b7b32`), disjoint from the corpus. These
    queries also feed the primary's panels; A13-10M draws its own panels and is never pooled with the primary.
  - **Gold:** G1 by the streaming pass of A13.2. The official 2023 10M gold (md5
    `45b05e4d60b8a66088b378ae7e0d278f`) is compared at batch 20 descriptively only, as `check-official` does at 100M.
  - **Families:** A-10M (size 1) and B-10M (size 4), defined as A13.5 with "100M" read as "10M".
  - **Memory:** 10M Float16 vectors are about 15.4 GB, so the standing 96 GB per job applies; the A13.6 E-3 exception
    (up to 384 GB) is not used.
  - **Windows:** at most 24 h each; E-2 (reopen across jobs) only if a window would exceed 24 h.
- **What A13-10M may claim.** Whether the primary's insert-only directions (DLI-best against E1, HNSW and IVF/5) hold at
  ten times the primary's scale, on the same corpus family and at the prior theses' 10M scale. Not a 100M result; the
  thesis states that 100M was not run and why.
- **Stop rule** unchanged (A13.7).

#### A13.9 Dated note, 2026-12-07 (before any A13 row): the 100M branch, recorded
- **Condition met.** On 2026-12-07 the supervisor gave this account access to the CODA group's datasets
  (`/auto/projects-du-praha/coda/datasets`). Job 26376629 read `sisap24/laion2B-en-clip768v2-n=100M.h5` in place on
  MetaCentrum: md5 `9d8ee3347b1edf136b3ef38162ac05c3` (the frozen value), sha256 equal to the group's record,
  156,893,510,429 bytes. **A13 runs at 100M as frozen (A13.1–A13.7).**
- **Recorded early.** The branch is recorded on 2026-12-07 instead of 2026-12-14 (author: "go on with step 1 and 2").
  The condition cannot change between the two dates and no A13 row exists, so only the recording date moves.
- **Facts about the data, recorded before any plan exists.**
  - The file holds **102,144,212 rows**. A13.2 uses the first 100,000,000 rows in corpus order; the plan is built with
    that explicit row count.
  - The queries are `public-queries-2024-laion2B-en-clip768v2-n=10k.h5` (md5 `f8f3e61b…`), as A13.1 states. The
    group also holds the private queries and their gold; they are not used (A13.1 is unchanged).
  - The official 100M gold (`gold-standard-dbsize=100M--public-…`, top-1000, md5 `f88c534e…`) was computed over all
    102.1M rows. Its descriptive overlap with our batch-20 gold (first 100M rows) is therefore expected below 1 even
    with correct indexing; it remains descriptive only.

#### A13.10 Dated amendment, 2026-12-07 (FROZEN by the author 2026-12-07, before any A13 row or pilot window)
- **CLI and C-CLI join A13** (author, 2026-12-07; this replaces A13.3's "not run" for them).
  - **Configuration:** as in A8 and A14 (CLI: MLP routing; C-CLI: centroid routing), with one maintenance step per
    batch, insert-only on W1-100M.
  - **Gates before any 100M CLI job:** the E-1 parity gate (A13.6a) on the 1M W1 plan for both, and the E-2 resume
    check (state persisted at a batch boundary and reopened, with the live-set digest) run locally first.
  - **Family CLI-100M** (size 4, the A8 primary at 100M): R(CLI, Y), work at W@0.90, for Y ∈ {E1, DLI-best, IVF/5,
    HNSW}; verdicts as Family B.
  - **Exploratory:** R(C-CLI, CLI). CLI latency is descriptive.
- **IVF/5 windows of up to 60 h** (author, 2026-12-07). This is an exception to the ≤ 24 h job rule for IVF/5 only:
  each IVF/5 window contains whole rebuilds, so a rebuild is never split across jobs. All other arms keep ≤ 24 h.
- **S-LMI:** not run (author, 2026-12-07: "no lmi"); stated as a limit, as A13.3.

#### A13.11 Dated amendment, 2026-12-09 (author's decision, before any A13 test row): the 100M bucket sizes
- **Decision** (author, 2026-12-08/09: "we should follow bucket size 10k even for dli"; "delete and rerun"):
  - **E1 and DLI-best:** b = **10,000** (buffer and bucket size; level i holds b·10ⁱ points in 10ⁱ buckets), arity 10
    unchanged. A13 had inherited b = 5,000 from the 1M studies.
  - **CLI and C-CLI:** b_max = **10,240**. A13.10 had inherited b_max = 500 from A8/A14.
  - **IVF/5** (10,000 lists = √n) and **HNSW** (m = 16, ef_construct = 100) are unchanged: they already match the prior
    theses' 100M settings.
- **Why: the prior FI MU theses changed exactly these sizes at 100M.**
  - Sommerová (Table A.5, LAION 100M): with a = 10, b = 5K cost 14,035 s per batch against 1,316 s at b = 10K (recall
    84.1 against 80.4); she recommends b = 10K above 10M. Plhák ran his 100M experiment at arity 10, bucket size 10K.
  - Jakubík (Tables 3.1 and 4.1): bucket capacity 1,024 at 300K, 10,240 at 10M and at 100M.
  - Procházka (LMI at 100M, SISAP 2024): 10,000 buckets (about √n), i.e. about 10,000 points per bucket.
  - Measured here (`a13/A13_CLI_FEASIBILITY_NOTE.md`): a CLI insert scores every bucket, so at b_max = 500 its cost
    grows with the bucket count (C-CLI 1.0 → 5.6 ms per insert from 517 to 3,409 buckets, EPYC 9554); the projected
    write time at 100M was about 7,500 h (C-CLI) and 580 h (CLI). At b = 5,000 E1 and DLI-best would also need one
    100,000-bucket level above 50M points.
- **What this changes.** The arms at 100M run at the prior theses' 100M sizes; the 1M values shown beside them (A13.5)
  come from the 1M sizes. As before, no test is made across scales; the comparison is of directions, and the size
  difference is stated with it. Families, estimator, gates, grids procedure and stop rule are unchanged.
- **Jobs.** The E1 and DLI-best pilots at b = 5,000 (26394576, 26394578) were deleted after 3 h 20 min with no batch
  logged; they are rerun at b = 10,000. The CLI pilot at b_max = 500 (26394580, started despite a hold) runs only to
  batch 1, as a measurement of insert cost, and is not pilot evidence. The HNSW pilot (26394579, complete) and the
  IVF/5 pilot (26394582) stand. CLI and C-CLI pilots are rerun at b_max = 10,240.
- **Gates for the new settings and code**, before any pilot of the affected arm:
  - the A13.6a parity gate on the 1M W1 plan, rerun for E1 and DLI-best at b = 10,000 and for CLI and C-CLI at
    b_max = 10,240;
  - **CLI write path** (engineering, 2026-12-08: routing scores computed once per insert, an exact multi-centroid
    kernel, buckets scored in parallel). Every routing score is bit-identical by construction (unit tests on the kernel
    and the MLP; an end-to-end test leaves byte-identical CLI state). On MetaCentrum, the new binary at b_max = 500 on
    the 1M W1 plan must reproduce every row (work and recall) of the earlier CLI and C-CLI parity runs
    (26377826/28), which used the old code.

#### A13.12 Grid note, 2026-12-10 (FROZEN by the author 2026-12-10, before any A13 test row): E1, DLI-best, HNSW
- **Evidence:** the A13.4 selection pilots on the validation panel at batches 0 and 5 (`a13_analyze.py pilot`,
  `$A13/pilot-check/`): E1 (26409404) brackets 0.90 between budgets 80,000 and 113,000 (batch 0) and 113,000 and
  160,000 (batch 5); DLI-best (26409406) between 80,000 and 113,000 and between 56,000 and 80,000; HNSW (26394579)
  reaches 0.90 at its first point, ef 30, at both batches.
- **Frozen grids:** E1 and DLI-best keep the staged budgets 1,000, 2,000, 3,500, 5,000, 7,000, 10,000, 14,000, 20,000,
  28,000, 40,000, 50,000, 56,000, 80,000, 113,000, 160,000, 226,000, 320,000 and 2,000,000 (exhaustive); HNSW keeps
  ef 30, 45, 64, 90, 128, 181, 256, 362, 512, 724, 1,024, 1,448, 2,048. ef 30 is the smallest meaningful point
  (ef ≥ k), so HNSW cells carry A2 upper bounds where the first point already reaches 0.90, as at 1M.
- **Not covered:** C-CLI (its pilot reaches 0.90 at budget 1,000, the first point; the author decides its grid later),
  CLI and IVF/5 (pilots pending). No test row of those arms is produced before their grid note.
- **First windows:** batches 0–4 (`WINDOW=0:5`) per arm, 16 CPUs, 384 GB (E-3), 800 GB SSD, AMD, 24 h, commit
  `c580ae302` (thread fix A13 E-5 and WAL fix E-2); HNSW only after its real-thread parity gate (26433993) passes.
  Later windows are planned from the measured windows (the pilot-based planner's line fit is not usable for spiky DLI
  ingest); memory above 384 GB for the last windows, if needed, is decided before those windows.
- Draft: `a13/GRID_NOTE_DRAFT.md` (kept as written).

#### A13.13 Grid note, 2026-12-10 (FROZEN by the author 2026-12-10, before any CLI or C-CLI test row): CLI, C-CLI
- **Evidence:** the A13.4 pilots (validation panel, batches 0 and 5): CLI (26425237) and C-CLI (26411867) reach 0.90
  at the first grid point, budget 1,000 (val recall 0.955 at batch 0, 0.987 at batch 5 for both).
- **Frozen grid:** the staged budgets 1,000 … 320,000 and 2,000,000, unchanged. Lower budgets were considered and
  rejected: the CLI search scores whole buckets until the candidates reach the budget (spec §1), so any budget below
  the first bucket's size (about 6,000 vectors at these sizes) scores the same single bucket and gives identical rows.
  The first point is the arm's minimum work, a structural floor like HNSW's ef 30.
- **Consequence under A2:** CLI and C-CLI W values at the first point are upper bounds. In Family CLI-100M,
  R(CLI, Y), a bound on CLI keeps a "better" decision (the true R can only be smaller); cells against HNSW, where both
  arms are bounds, are "not decidable (upper bound)". No threshold, family or estimator changes.
- **First windows:** batches 0–4 (`WINDOW=0:5`), 16 CPUs, 384 GB, 800 GB SSD, `cluster=halmir` (A13 E-6), 24 h,
  commit `c580ae302`.

#### A13.15 Dated amendment, 2026-12-14 (author's decision 2026-12-14, "yes go on with 1 and 4", before any A13 test row was read): E1 and DLI-best restarted with 32 MiB chunks, and a batch-10 fallback
- **Why (A13 E-11).** E1 and DLI-best failed five times in DLI maintenance between 46M and 64M live with ENOMEM while
  hundreds of GB were free. The instrumented reruns (26509079, 26509080) showed the process at the kernel's mapping
  limit (645,480 of `max_map_count` 655,350): the benchmark is a test build, whose vector storages use 512 KiB chunk
  files, one mapping each. Production Qdrant uses 32 MiB.
- **Restart.** E1 and DLI-best are rerun from batch 0 with every new chunked vector storage at 32 MiB
  (`QDRANT_TEST_VECTOR_CHUNK_BYTES=33554432`, `a13.pbs` `A13_CHUNK_BYTES`, state tag `c32m`). Plan, gold, grids
  (A13.12), bucket size (A13.11), windows and gates are unchanged. Their earlier 512 KiB windows (batches 0–10) enter
  no family unless the fallback below says so; they are kept as evidence and reported under E-11.
- **Gate before any restart window.** A 1M parity run per arm at 32 MiB (`MODE=parity`) must give rows identical to
  the 512 KiB parity runs 26425233 (E1) and 26425234 (DLI-best) under `a13/compare_runs.py` (every work and recall row,
  every maintenance record without timing and random ids). If either gate fails, neither arm is restarted and the
  fallback applies with the 512 KiB runs.
- **Other arms unchanged.** HNSW, CLI, C-CLI and IVF/5 keep the 512 KiB chunks they ran with. Work and recall do not
  depend on chunk size (the gate tests this); latency may. Family B-100M latency cells therefore compare DLI-best at
  32 MiB with HNSW and IVF/5 at 512 KiB; stated as a limitation beside every such cell.
- **Fallback (cut-off 2026-12-31 24:00 CET, the last end of a window).**
  - If both restarted arms have saved their state after batch 20 by the cut-off: Families A-100M and B-100M as frozen
    (batches 5, 10, 15, 20), on the restarted runs.
  - Otherwise, each comparison involving E1 or DLI-best uses the evaluated batches t ≥ 1 that both of its arms completed
    on the restarted runs by the cut-off, if those include batch 10; if a restarted arm has not completed batch 10,
    that comparison uses the 512 KiB runs over batches {5, 10} (both E1 and DLI-best completed them).
  - Estimator, bootstrap, thresholds and decision rules are unchanged; only the set of batches is smaller. The claim
    becomes "directions up to the largest batch used" (55M live at batch 10), not at 100M; the 100M rows of HNSW,
    CLI and C-CLI are shown descriptively. For E1 and DLI-best this replaces A13.7's "not completed".
- **Dated correction, 2026-12-16 (author: "yes, I approve both corrections and confirm A13.15"; before any A13 test row
  was read).** A13.15 is final with the two points below. The text above is kept as first written; where they differ,
  these points apply. No threshold, estimator, family, grid or cut-off date changes.
  1. **What "completed" means.** An arm has completed a batch when all evaluation rows of that batch are written and the
     window that holds it passes the frozen gates, or, if the job was killed afterwards, the blind review (A13 E-14).
     Saving the collection state is not part of it: "have saved their state after batch 20" in the first fallback point
     reads "have completed batch 20". Reason: CLI and C-CLI finished every batch-20 row and lost only the state save (E-13).
  2. **IVF/5 partial.** DLI-best and CLI are each compared with IVF/5 over the evaluated batches t >= 1 that both arms
     completed by the cut-off, if those include batch 10. Otherwise IVF/5 is reported as "not run at 100M (capacity)".

#### A13.14 Grid note, 2026-12-16 (FROZEN under the author's advance approval of 2026-12-10, A13 E-7; before any IVF/5 test row): IVF/5
- **Evidence:** the A13.4 selection pilot (26483142, which replaced 26437654; validation panel, batches 0 and 5;
  `$A13/pilot-check/pilot-IVF5.json`, sha256 `112c200d...6097`): IVF/5 brackets 0.90 between nprobe 8 and 16 (batch 0)
  and between nprobe 4 and 8 (batch 5). This is the outcome for which E-7 allows the grid to be frozen unchanged.
- **Frozen grid:** nprobe 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1,024, 2,048, 4,096, 8,192 and 10,000 (exhaustive),
  with 10,000 lists and a rebuild every 5 batches, as staged.

#### A13.16 Dated amendment, 2026-12-16 (FROZEN by the author 2026-12-16, "yes, I approve, freeze A13.16 and submit both"; after the known-answer recall of E1 and DLI-best had been read, before any W@0.90, latency or ratio of A13): the known-answer gate at 100M
**Why (A13 E-17).** Section 6, gate 4 asks for mean G1 Recall@30 >= 0.999 "at full search". The gate code uses the last grid budget,
2,000,000, which A13.12 calls "(exhaustive)". That was true at 1M. At 10M-100M it scores about 20% to 2% of the live points. E1 and
DLI-best fail the gate as coded in 7 of 8 windows (0.9902-0.9984; E1 batch 0 passes at 0.9990).

**What had been seen when this was frozen** (disclosed with any A13 result):
- For both arms, at every evaluated batch, on the test panel: mean G1 recall and vectors scored at budgets 320,000 and 2,000,000;
  the cost of reaching the gold neighbours; and, over all budgets, why gold neighbours were missed.
- For CLI and C-CLI: mean G1 recall and vectors scored at budget 2,000,000.
- **Not computed or read:** W@0.90 of any arm, any latency, any ratio or decision between arms.

**Rule.**
1. **Correction of fact.** In A13.12, "2,000,000 (exhaustive)" is wrong for A13. The budget stays in the grid. No grid, family,
   threshold, estimator, eligible batch or cut-off date changes.
2. **Batch 20: gate 4 as first written, by a real full search.** For each arm, the collection state saved after batch 20 is
   replayed at budget 200,000,000 (twice the live count). The arm meets gate 4 at batch 20 if `a13_fullcheck.py full` passes:
   - the topology and live count equal those of the window that was measured;
   - every test query scored all 100,000,000 live points;
   - mean G1 recall is >= 0.999 (the threshold of section 6, unchanged);
   - the replay at budget 2,000,000 reproduces the window's 1,000 rows in every field but the time.
3. **Batches 0, 5, 10 and 15: a deviation.** Gate 4 cannot be run there, because those states were overwritten by later windows.
   They are accepted without it, and reported as such, only if all of these hold:
   - the arm passes point 2;
   - every other frozen gate and check of `a13_accept.py` passes in all its windows;
   - `a13_fullcheck.py attribution` passes at every evaluated batch: no lost neighbour is left unexplained;
   - the 1M parity run of the same binary scored every live point and reached recall 1.0.
4. **If point 2 fails for an arm,** the arm is not accepted. It is reported as a failed gate, its comparisons get no
   decision, and nothing is rerun without a new dated decision of the author.
5. **Section 6, gate 5 (native equals control), DLI-best only.** A13 never ran it. It is evaluated at batch 20 in the same job: native and
   offline control must score the same number of vectors in every row of the window's grid. If it fails, point 4 applies. For
   batches 0-15 it is reported as not run.
6. **Other arms.** HNSW is checked by Qdrant's exact search and IVF/5 with all 10,000 lists, so both are real full
   searches. CLI and C-CLI have the same wrong label, but reach 0.9997-1.0000 at that budget in every window, so they meet
   the threshold with less than a full search. Their gate result stands; the thesis says what it tested.
7. **The second analyzer** (PostgreSQL side) applies the same rule. It is told before it runs its A13 gates.

**Evidence when frozen.**

| Check | Result |
|---|---|
| 1M parity runs, same binary, budget 2,000,000 (full there) | every live point scored, recall 1.0 (both arms, batches 5 and 10) |
| Source-gold neighbours located in the index, all 1,000 test queries | 30 of 30, every evaluated batch, both arms |
| Lost G1 neighbours explained by unsearched buckets or a source/stored gold difference | all 125,623 rows with a loss, of 180,000 (both arms, 5 batches, 18 budgets); none unexplained |
| Queries whose whole source gold was searched at some budget | 9,172 of 9,174 query-batch pairs reach 30 of 30; the other 2 miss one neighbour, within the source/stored difference |
| Stored-vector read-back (gate 3) | 2,000 of 2,000 bit-identical per arm |

**What this does not prove.** The harness locates the *source* gold (original vectors), while the gate uses the *stored* gold (Float16).
They differ in about 80-100 of 30,000 neighbours per batch. Only a full search tests the stored gold completely.

### A14 Dated amendment, 2026-12-06 (FROZEN by the author 2026-12-06, before any A14 data): the CLI arms in A12 and Task 4.3
- **Why.** Requested by the author on 2026-12-06 ("prepare and start jobs ... for cli and c-cli ... consistently, in
  order to be comparable with the other results"). The CLI arms entered the benchmark after the A10 arms were fixed
  (2026-12-02), so A10.1–A10.3 and A12 cover E1, DLI-best, S-LMI, IVF and HNSW only.
- **Arms.** CLI and C-CLI exactly as in A11 (collection-level CLI, Stage C: b_max 500, entropy signal, MLP or centroid
  routing, one maintenance step per plan batch, budget through `SearchParams.dli_budget`, work = `dli_scored`). CLI-I
  is not added.
- **Status.** Everything in A14 is descriptive or exploratory unless a family below says otherwise; nothing changes
  any frozen family, decision or threshold of A8–A13.
- **Order and stop rule.** A14.1, then A14.2, A14.3, A14.4, each behind its own gate. A part that cannot complete by
  the results freeze (about 2027-01-10) is reported as not completed. A14 never delays A13.

#### A14.1 A12 for the CLI arms (no new runs)
- **A12.1a, A12.1b (and A12.1d's scored count)** for CLI and C-CLI from the A8 rows (Stage B), on every A8 workload and
  seed (W1, W2 on both seeds; W3 mq, ids, ood on both seeds; W4; W5), with A12's definitions unchanged.
- **A12.2 on the production path (new cells, descriptive).** For CLI, C-CLI, DLI-best and HNSW on W1 and W2 (seed
  20261201), from the A11 runs:
  - SC = the mean over batches 1–20 of A11's per-batch median latency at the arm's W@0.90 grid point (A11.json);
  - MC = the mean over batches 1–20 of writes plus maintenance seconds per batch, averaged over the arm's query-range
    parts (each part replays the whole stream);
  - AC(QF) and QF* as A12.2, for every pair among the four arms.
  These cells sit beside, not inside, A12's in-process AC table; A11's host caveat (five CPU models) applies.
- **Agreement:** the two-analyzer rule (A12.4).

#### A14.2 Memory budget for the CLI arms (A10.2 design)
- CLI and C-CLI added to A10.2 unchanged: on-disk vectors, the end-of-W1 snapshot (1M live), one build job per arm with
  full memory, budgets B + {1.0, 0.5, 0.25} · F, each arm's frozen unlimited-memory W@0.90 knob (from its build job),
  cold and warm latency, major page faults. The A10.2 exception to the 96 GB rule covers these evaluation jobs.
- **Engineering gate:** the CLI's state reopens from the saved storage (Stage C recovery) and, at full memory, its
  rows at the knob equal the build job's rows for the same snapshot.

#### A14.3 Distributed scale for the CLI arms (A10.3 design)
- CLI and C-CLI on the research server (feature `cli-research`) at S ∈ {1, 2, 4}, one shard per node, the A10.3 driver
  and plan, A10.3a/A10.3b resources, the persist fix. **Cadence:** one CLI maintenance step per plan batch on every
  shard, triggered by the driver after each batch's writes and awaited before evaluation (as the harness does).
- **Feasibility gate:** a 2-node job on the 100K smoke plan whose rows (work and recall) equal the in-process
  collection-level CLI with 2 local shards on the same plan, with the known answer at the exhaustive budget.
- **Family D-CLI (size 16, fixed now):** for S ∈ {2, 4} and arm ∈ {CLI, C-CLI}: R(arm at S, arm at 1) and R(arm, HNSW)
  at S (HNSW from A10.3), on work and latency; §5.2 rule with A2. Latency ratios against HNSW are valid only if the
  CLI runs run on the same CPU model as A10.3 (AMD EPYC 7543); otherwise those latency rows are reported descriptive.

#### A14.4 Filtering for the CLI arms (A10.1 design; needs a new search path)
- **Today a filtered CLI query is exact.** Stage B/C implemented CLI's budgeted search for unfiltered queries only;
  a filtered request falls through to the segment's exact path (`lmi_index/mod.rs`, search). So A10.1's question
  cannot be asked of CLI without a filtered CLI route.
- **The route, fixed now (the DLI filtered-route contract of A10.1):** buckets in the router's order; a bucket's
  members are tested against the payload predicate through the payload index before scoring; widening continues while
  fewer than k_eff matches are found and the request budget is not spent; work = vectors scored; no exact fallback
  except where the DLI route's planner would choose the exact plan, using the same planner rule.
- **Gates:** filtered known answer at the exhaustive budget (1.0), A10.8 monotone work, completeness, and a local
  equality test of the route against exact filtered search at full width.
- **Runs:** CLI and C-CLI on W1 and W2 with A10.1's selectivities and payload, test panels.
- **Family F-CLI (exploratory, size 22, fixed now):** R(arm, DLI-best) for arm ∈ {CLI, C-CLI} at the 11 (workload,
  selectivity) cells of A10.1, on work; §5.2 rule with A2. No latency family (latency on the in-process harness, as
  A10.1).

#### A14.5 Dated note, 2026-12-07 (author decision, after both analyzers computed A14.2): the latency percentile
- **What happened.** In the independent check of A14.2, the two analyzers differed on 36 latency values (p50 and p95,
  3 passes × 6 jobs; at most 7.3%, otherwise ≤ 0.4%). Every other A14.2 value agreed exactly. The only cause was the
  percentile estimator. The Qdrant side uses the order statistic s[⌊p·n⌋] of the n sorted latencies (p50 = s[500],
  p95 = s[950] for 1,000 queries); the PostgreSQL side used linear interpolation between order statistics. Neither
  A10.2 nor A14.2 defines the estimator ("p50, p95"), so the difference could not be settled from a frozen clause.
- **Decision (author, 2026-12-07).** A10.2 and A14.2 latency percentiles are the order statistic s[⌊p·n⌋]. This is the
  convention every released A10.2 value already uses, so no released number changes. The independent analyzer was
  changed accordingly and rerun (its attempt 3), and then agreed on all 120 values.
- **Why it is recorded here.** The convention was fixed after both sides had computed A14.2. It does not move any
  threshold or decision rule: the percentiles in A10.2 and A14.2 are descriptive.

#### A14.6 Dated note, 2026-12-08 (execution only; before the A14.3 analysis): recovered runs and a resumed part
- **What happened.**
  - Six A14.3 S = 2 runs (26364120, 26364122, 26364123, 26364136, 26364137, 26364139) measured all 21 batches and
    passed their in-job gates, then hung for 7-12 h in the persist phase. They were stuck in `pbsdsh` while stopping
    the servers, after both servers had stopped, until killed.
  - All six were running across the MetaCentrum DNS outage of 2026-12-07 20:19 UTC. Every S = 2 run that finished
    before it or started after it completed. The inferred cause is PBS's sister-node channel.
  - A seventh, 26364119, was killed at walltime during batch 17.
- **Admission (author: "retrieve their results and document").**
  - A run whose gates passed and whose data is complete is admitted although it never wrote `SHA256SUMS`: the
    checksums are taken after the job by `a14_3_recover.py`, and `RECOVERY.json` records that.
  - 26364119 is admitted for batches 0-16 (gates re-run on that range pass). Its half-written batch 17 (work rows,
    never logged) is excluded.
  - Batches 17-20 come from the resumed part 26394660. It replays batches 0-16 (writes, maintenance, live-set checks)
    without evaluating them, then evaluates 17-20. It runs on a side commit with the same server binary as every other
    A14.3 part (same source key).
  - The analysis merges the parts per batch, as it already merges query-range parts. The resume was checked locally:
    a run resumed at batch 2 gives the same rows as an uninterrupted run.
- **What does not change:** the arms, panel, grids, gates, families, estimator and decision rules. The same disclosure
  as for query-range parts applies: rows of different parts come from separate runs of the same stream.
- **Engineering change for later runs:** the persist phase bounds each server stop to 180 s and records any host that
  does not answer (`a10_3_run.pbs`, commit `ff1e6e516`).

### A15 Dated addition, 2026-12-06 (author: "yes, do both"; written before any trial): crash injection
- **Why.** The integration was shown to survive clean close/reopen and to reject a torn CLI state, but never an abrupt
  process kill. This is an engineering test of Task 4.2's claim; it has no performance estimand.
- **System under test.** The research server (`qdrant`, features `cli-research`) at the commit of the trials, one node,
  storage on local disk; collections configured exactly as the harness's arm (`DLI_A10_3_CONFIG_ONLY`): DLI-best
  (`dli_experimental`) and CLI and C-CLI (`cli_experimental`). Plan: the synthetic plan of `a10_3_synthetic_plan.py`
  (12,000 rows, 4 batches, 16 queries; seed 1). A pipeline test, not a measurement of any benchmark corpus.
- **Kill points** (SIGKILL to the server process; the driver waits for the server to stop, restarts it on the same
  storage, and waits for it to be ready):
  - **K1, after acknowledged writes:** immediately after an upsert or delete request returned with `wait=true`;
  - **K2, during DLI maintenance:** while telemetry reports a DLI shard `running` or `scheduled > published`;
  - **K3, during a CLI maintenance step:** a fixed delay after `POST .../research/cli_step` was sent, over a fixed
    schedule of delays (0, 50, 100, 200, 400, 800, 1600 ms), before the response.
  Each kill point is exercised in every batch of the plan (K2 when maintenance is observed running), for each arm.
- **Pass criteria, per trial, after the restart (all must hold):**
  1. **Recovery:** the server starts and the collection loads within 10 minutes; telemetry reports no maintenance error.
  2. **Durability:** every write acknowledged before the kill is present: the live set (count and sha256 of the sorted
     ids) equals the set implied by the acknowledged operations (K3: no write is in flight).
  3. **Correctness:** at the exhaustive budget the learned search's answers equal Qdrant's exact search
     (`params.exact`) for every query (G1 recall against the exact answer = 30 for every query).
  4. **Liveness:** the plan continues from the next operation to the end, maintenance completes (DLI settles; every
     CLI step after the restart succeeds), and criterion 3 holds at the end of the plan.
- **Reporting.** Every trial is reported (kill point, batch, delay, pass or the failed criterion and its evidence).
  A failure is a finding, not a reason to change the criteria; any fix is a dated engineering change, and the failing
  trials are rerun only after it, with both runs reported.

### A16 Dated addition, 2026-12-07 (author: "yes go with item 1 and 2"; written before any cluster run): snapshot/restore and shard transfer
- **Why.** `research/INTEGRATION_STATUS.md` listed snapshot/restore (DLI, CLI) and shard transfer as not tested. Like
  A15, an engineering test of Task 4.2's claim, with no performance estimand.
- **Already done before this section (development, not data).** In-process tests
  (`lib/collection/src/tests/lmi_lifecycle/snapshot_restore.rs`) found two defects and drove two fixes, both dated
  engineering changes: (1) the DLI hierarchy descriptor was not in shard snapshots and not moved on a shard restore, so
  a restored DLI shard answered by exact search and retrained from scratch; (2) a snapshot taken while writes arrived
  left the snapshot's temporary segment in a DLI or CLI shard. Fixes: the snapshot archives the descriptor (only when
  no publication happened during the copy; restore validates it as on any load), restore moves it and clears a stale
  one; for DLI and CLI collections the copy holds back segment updates (writes are still logged in the WAL) so the
  temporary segment stays empty. After the fixes the four tests pass (3 of 3 repetitions).
- **System under test.** Two research-server nodes (`qdrant`, features `cli-research`, the commit of the runs) on one
  machine, cluster mode, local disk. Collections as `snapshot_restore.rs` (`write_rest_configs`): DLI (buffer 300,
  arity 2) and CLI (centroid routing), 32-d Float16 cosine, one shard, replication factor 1. Data: 3,000 synthetic
  clustered points (seed 7) in 10 batches with maintenance after each (DLI settles; CLI one step at the end of the load),
  then 300 deletes and maintenance; 12 queries (seed 99); budgets 64, 400, 1,000,000 (exhaustive); limit 10.
- **Runs.** The shard is moved from its node to the other (`move_shard`), for each arm × method {`snapshot`,
  `stream_records`} × {quiet, writes during the transfer (batches of 10 points until the transfer ends)}: 8 runs.
- **Pass criteria, per run (all must hold):**
  1. **Transfer:** completes within 10 minutes; afterwards the shard is Active on the target only, no transfer pending.
  2. **Durability:** the live set (count and sha256 of sorted ids) equals the set implied by all acknowledged writes.
  3. **Correctness:** at the exhaustive budget, G1 recall against Qdrant's exact search = 10 for every query
     (ε = 32 · 2⁻²⁴), right after the transfer and after a further 300 points and maintenance on the target.
  4. **Learned index on the target:** after the first maintenance on the target, a 64-budget search scores fewer
     vectors than the live count (`usage.hardware.dli_scored`), and telemetry reports no maintenance error.
  5. **Fidelity (snapshot method, quiet runs only):** right after the transfer, every answer (ids and scores) and every
     work count at every budget equals the source's before the transfer. `stream_records` rebuilds the index on the
     target, so 5 does not apply to it; its answers are reported.
- **Reporting** as A15: every run reported; a failure is a finding; any fix is dated and the failing runs are rerun after
  it, both reported.

#### A13.17 Dated note, 2026-12-23 (AFTER all A13 values were read; the author's confirmation is pending): Family CLI-100M has no result
- **Fact (A13 E-25).** In every CLI and C-CLI window the CLI index held 1,365,334 points, one Qdrant segment, of 10M to 100M live. The other segments were scanned in full and the scan was not counted as work.
- **Rule applied.** A13.10 registers CLI "as in A8", an index over the whole collection. The runs are not that arm, so the four CLI-100M comparisons, the exploratory C-CLI / CLI rows and the descriptive CLI
  latency rows are reported as "no result: invalid measurement". This replaces the acceptance of CLI and C-CLI of 23 December, which was given without this fact.
- **It removes results that favoured CLI** (three "better" decisions in the analyzer's output). No threshold, estimator, family size or decision of A-100M or B-100M changes: neither uses a CLI row.
- **Notes of 9 and 10 December that rest on the same fault:** the CLI pilots behind A13.13, and the "86% empty buckets at 10M" reading in `a13/A13_CLI_FEASIBILITY_NOTE.md`, now corrected.
- **A rerun** needs a fix, a coverage gate (indexed points equal live points at every batch), a new pilot and a new dated decision of the author.

#### A13.18 Dated amendment, 2026-12-23 (FROZEN by the author 2026-12-23, "yes, I approve, freeze A13.18 and submit the four jobs"; before any job of the rerun was submitted): CLI and C-CLI at 100M run again with a complete index
- **Why.** The first runs indexed 1,365,334 of up to 100M points (A13.17, E-25). They stay withdrawn, whatever the new runs show.
- **What had been seen.** All values of the first CLI and C-CLI runs, and the released 100M values of DLI-best, E1, HNSW and IVF/5. This is a repair after the results were read, and is reported as such.
- **Unchanged:** plan, queries, gold, b_max 10,240, routing, one maintenance step per batch, estimator, bootstrap, Family CLI-100M (size 4), its decision rule and the A2 rule, two-analyzer agreement.
- **Changed:** the segment size limit (E-26), 32 MiB vector chunks as for DLI-best and E1 (the 512 KiB default risks the mapping limit of E-11), a new binary, and one new gate.
- **New gate.** After every batch the index holds every live point. A failure stops the run, and it is not accepted.
- **1M parity first.** For each arm the in-job parity gate (A13.6a) must pass, and every row must equal the 1M parity run of 9 December (26411863, 26411866).
- **Pilot, then grid.** Validation queries only, batches 0 and 5. The frozen grid (budgets 1,000 to 320,000 and 2,000,000) stays if mean recall reaches 0.90 inside it at both batches. If it does not, no window runs before a new dated note.
  Budget 2,000,000 is not a full search here.
- **Known answer.** At batch 20 a real full search of the saved state (budget 200,000,000) must reach 0.999, by the rule of A13.16. If batch 20 is not reached, it runs on the last saved evaluated batch.
- **Timing.** Only the W@0.90 budget is timed (E-9), on EPYC 7543 (`halmir`). CLI latency stays descriptive.
- **Windows** of at most 24 h, with ranges set from the pilot's times. Saved states carry a new tag, so an old state cannot be loaded.
- **Cut-off 31 December, 24:00 CET,** as A13.15. If an arm has not completed batch 20, its comparisons use the evaluated batches completed by then, if they include batch 10; otherwise it has no result at 100M.
- **Failures** are reported before any resubmission.
- **Jobs approved with it:** a 1M parity run and a pilot per arm. The withdrawal of the first CLI and C-CLI runs (A13.17) stands.

### A17 Dated amendment, 2026-12-22 (author approved the 20 reruns on 2026-12-22; adopted before any rerun job had started): DLI-best latency in A11 and A10.3 with top-k results
- **Adopted:** [`protocol/DLI_TOPK_RERUN_2026-12-22.md`](protocol/DLI_TOPK_RERUN_2026-12-22.md), verbatim (sha256 `d4ec1752a78ee54c...`), written by the
  PostgreSQL session, which found the error by an audit, prepared the code and submitted the jobs. It is a correction of a configuration error made
  **after** the A11 and A10.3 results were released and read.
- **Checked by this side (2026-12-22).**
  - *The error is real.* `collection_config` sets `materialize_topk: false` and `p3_setup` never changed it. The collection and server search path
    (`dli_research.rs`) then asks the route for every scored vector instead of the request's top 30. A11 and A10.3 used that path for DLI-best.
  - *Scope.* The primary, A9, A10.1, A10.2 and A13 time DLI through `run_timed`, which asks for the top 30: not affected. CLI, C-CLI and HNSW do not
    use the setting. `dli_service_workload` has it off too, but no final-benchmark result comes from it.
  - *Local diagnostic*, recomputed from its raw rows (6 batches, 600 rows each, three passes): G1 recall and work equal on every row; "on" faster
    than both "off" passes at every batch and budget, 3.8-5.1x at budgets 5,000-28,000.
  - *Jobs:* arms, S and query ranges as in the note's table; staged commit `adb4c2c81`.
- **Clarifications to the note, fixed now.**
  1. "Recall" means G1 recall. The plain `recall30` differs between the settings on 16 of the diagnostic's 3,600 rows: among tied scores another
     copy is returned. Rule 2's equality share uses `scored_total` and `recall30_g1`.
  2. The note's "base commit `42999be7a` for both studies" is the reruns' base. The original A11 runs used `60b92b43e`. Between the two the search
     code changes only by the counter behind `vectors_scored` (A10.3). To disclose: A11's DLI-best is then timed with another binary than its CLI,
     C-CLI and HNSW runs. The A10.3 originals (`6f350a390`, `fe1c14a24`, `42999be7a`) have identical `lib/` and `src/`; the rerun changes test code only.
  3. **A14.1:** SC (latency) comes from the rerun; the released MC (writes and maintenance) stands, because the setting affects searches only. The
     rerun's MC is reported beside it. AC, QPS and every QF* involving DLI-best are recomputed from these.
  4. **All or nothing per study:** old and new DLI-best parts are never mixed in one estimate. A study is analysed only when all its rerun parts are
     admitted (4 for A11, 16 for A10.3).
  5. **Family D** keeps its size (18) and rules. Its latency rows with DLI-best are decided again on the rerun; the superseded values and decisions
     stay visible. The work rows keep the released values.
  6. **A14.3's** 16 rows do not use DLI-best and do not change; only its reference row and the sentences comparing with DLI-best do.
- **Input lists,** written before any rerun data: `a10/a11_inputs_topk.json` (22 runs) and `a10/a10_3_inputs_topk.json` (19 runs), from
  `a10/topk_make_inputs.py`. They are marked PENDING, which the analyzers refuse, until all 20 runs are admitted (`finalize`).
- **Until release,** DLI-best's latency in A11, A10.3, A14.1 and A14.3 is marked "being rerun" and must not be cited. Work and recall stand.

#### A17 update, 2026-12-23 (before this side computed or read any rerun latency, work or recall value): A11 admitted on its own
- **Change.** The last-but-one point above has both lists PENDING "until all 20 runs are admitted". That was stricter than clarification 4, which decides
  completeness per study. `finalize --study a11` now admits A11 with its 4 parts; A10.3 stays PENDING until its 16 parts are admitted. Clarification 4 is unchanged.
- **What was known.** The four A11 jobs (26702719-22) had ended with exit 0; this side had read only `COMPLETE.json`, `gates.json`, `setting-check.txt`, `hardware.txt`
  and the checksum result. The PostgreSQL side had already computed its A11 and A14.1 results and sent their hashes; they were not opened.
- **List:** `a10/a11_inputs_topk.json`, sha256 `752b28cc...`: 22 runs, 18 of them unchanged from `a11_inputs.json`.
- **Computation:** `a10/pbs/a11_topk_analyze.pbs`: `a11_analyze.py`, `a14_1_cli.py` and `analyze_final.py` unchanged; `a10/a11_topk.py` applies rule 2 (row equality, 1% on
  mean W@0.90) and clarification 3 (SC from the rerun, released MC). Output hashes are committed before the other side's are opened.

#### Date correction (recorded 2026-12-06)
A13.8 and A14 were first written with the date 2026-12-07; both were drafted and frozen on 2026-12-06 (the clock of
the MetaCentrum frontend and every job record of that day). The dates were corrected the same day; no content changed.

### C1 Correction, 2026-12-04 (after all results so far; author decision "option 1"): the 0.90 comparison made exact
- **Found by** the independent A12 check (PostgreSQL side, `429b6dae`): in W1 seed 20261201, HNSW, batch 3, the first
  grid point has 27,000 G1 hits of 30,000, a mean recall of exactly 0.90, which reaches the target under every rule
  in this document ("first grid point whose mean recall ≥ 0.90"). `analyze_final.py` averaged the per-query recalls in
  float64 along the query axis, got 0.8999999999999974 and moved to the next grid point.
- **What it is.** An implementation defect in deciding a frozen rule, not a change of the rule: the target stays 0.90.
  A batch mean is S / (n·k) with integer S, so a mean below 0.90 is below it by at least 1 / (n·k) ≥ 3.3·10⁻⁶ for any
  panel here, while the float error is ~10⁻¹⁵. `analyze_final.reaches` compares with 0.90 − 10⁻⁹, which equals the
  integer rule S·10 ≥ 9·n·k exactly; `interp` clamps its interpolation fraction at 1 for a bracket ending exactly at
  0.90; `a10_2_tools.knob` uses the integer rule directly. Test: `test_c1_exact_boundary` (a seeded 1,000-query panel
  whose exact mean is 0.90 and whose axis-0 float mean is 0.899999999999997).
- **What it can change.** Only cells where some batch's mean recall at some grid point is exactly 0.90: the W@0.90
  bracket (and, at the first grid point, the A2 upper-bound kind), the latency grid point, and through them R, its
  CIs and possibly a decision. A10.2's knobs are re-derived to confirm they do not change.
- **What is re-run** (`pbs/c1_rerun.pbs`, one job, the corrected estimator, the same frozen inputs): the primary (three
  manifests), A8, A9, A10.1 and A12, and the A10.2 knobs. Each output is diffed against its archived version
  (`c1_rerun.py diff`: every value with relative difference > 1e-12, every changed label or decision). Every change is
  reported with the corrected value; superseded values stay in the history. The independent analyzer re-checks the
  corrected outputs (A9.6d) before they replace the archived ones in any results document.
- A11, A10.3 and A13 analyses have not run yet; they use the corrected estimator from the start.
