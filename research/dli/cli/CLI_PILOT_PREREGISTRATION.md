# CLI selection pilot (preregistration)

**Status: FROZEN (2026-11-28; the author asked for the pilot after freezing spec v3)**, at the commit that adds this
line, before any pilot job runs.

- **The algorithm.** [CLI_SHARED_SPEC.md](CLI_SHARED_SPEC.md), frozen v3 (`2261ddded`, SHA-256 `8ad6afc0…`).
- **The parent protocol.** The final benchmark's §8 selection pilot (`research/dli/final_benchmark/PREREGISTRATION.md`)
  and its amendment A5 (CLI enters later on the same seeds and panels).

## 1. Question
Which b_max ∈ {500, 1,000, 2,000} does CLI use in the final benchmark? The pilot also records bracketing and
runtime, which set the CLI primary walltimes.

## 2. Implementation used, and its declared limit
- **What runs.** The Stage A core (`lib/segment/src/index/lmi_index/cli_core.rs`, harness
  `tests/cli_stage_a.rs::cli_stage_a_plan`): the whole algorithm of spec v3, in memory, over the plan's stored
  representation (rows f32-normalized, then Float16, `CLI_STORED_F16=1`).
- **What it does not include.** Qdrant's segment lifecycle (Stage B).
- **Why Stage A may select b_max.** The choice depends only on the algorithm's routing and partition, not on
  persistence or concurrency.
- **The condition on the final arm.** Before any CLI primary data, the native Stage B arm must reproduce Stage A on
  the pilot seed, as a gate in the later CLI amendment: per-batch bucket counts, maintenance paths and G1 curves
  within a frozen tolerance. If it does not, the pilot is repeated on Stage B.

## 3. Runs (seed 20261202, validation panels only, no test panel read)
| Workload | Plan | Panels | b_max |
|---|---|---|---|
| W1 Insert-only | `W1-20261202` | `val` (64) | 500, 1,000, 2,000 |
| W2 Constant-R | `W2-20261202` | `val` (64) | 500, 1,000, 2,000 |
| W3 Shift | `W3-20261202` | `mq_val`, `ids_val`, `ood_val` (64 each) | 500, 1,000, 2,000 |

- **The arm.** CLI: MLP routing, the entropy trigger and spec v3 defaults (hidden 128; 30 build and 20 fine-tune
  epochs; replay ⌊0.02 · live⌋; seed 42; growth at 10×).
- **The jobs.** Nine, one per (workload, b_max), each with 8 CPUs and a 24 h walltime.
- **CLI-I is not piloted.** It takes the chosen b_max.
- **The grid.** Budgets are the final benchmark's grid plus 2,000,000 (gate only).

## 4. Choice (as final-benchmark §8)
- **The rule.** The b_max with the lowest mean validation W@0.90 (G1 recall, first measured crossing, interpolated,
  never extrapolated) on W1 batches 1–20, over the batches where every candidate attains.
- **Ties** go to the lower total fine-tune seconds on W1. Stage A has no latency measure, which is declared.
- **Recording.** The choice is recorded in a dated CLI amendment, from validation data only.

## 5. Gates per job
- **Inputs.** The plan's 363 or 729 file hashes, its seed and scenario, and the 1M corpus prefix SHA-256
  `6e1c7237…`.
- **Unit tests.** `cli_core_synthetic_loop` passes inside the job (the `cli` known answers are library tests, run before staging).
- **During the run.** G2 membership inside every maintenance (`check_membership`), which aborts the run on
  failure.
- **After the run.** Completeness (every batch, panel, query and budget); the G1 known answer (mean G1 Recall@30 ≥
  0.999 at the exhaustive budget on every batch and panel); and monotone mean work along the grid.
- **Analysis.** `analyze_pilot.py`, with its known-answer test, committed before the jobs.
- **Failures.** A failed gate is reported, never silently rerun.

## 6. Reported, not decided
Bracketing per (workload, b_max, panel), the per-batch maintenance record (spec §7), fine-tune and wall seconds,
and peak memory.

## 7. Addendum A1 (2026-11-28, before any centroid-CLI pilot data): the centroid-routed CLI variant
- **The author's decision.** A second, exploratory CLI variant, **C-CLI**: spec v3 maintenance (splits, DEDRIFT,
  stored-label membership) with routing by each bucket's spherical k-means centroid instead of the MLP.
  - **Maintenance and triggers.** Centroids are replaced at each split or recluster, with no training. The drift
    trigger is growth only, because entropy is undefined for this router (`cli_core.rs`, `RoutingKind::Centroid`).
  - **Its basis.** The Stage A diagnostic `RESULTS_CENTROID_CONTROL.md`, which is descriptive. This variant is
    labelled exploratory everywhere it is reported.
- **Its pilot.** It mirrors §3–§5. The same three workloads and three b_max candidates, the same choice rule and gates,
  nine jobs with `ROUTING=centroid`. Its b_max is chosen independently of CLI's.
- **What stays.** The MLP pilot (§3) is unchanged. Its jobs are already running from staging `21cf4eaa1`.

## 8. Result: the CLI b_max choice (2026-11-28; validation data only, rule as §4)
- **The choice: CLI b_max = 500.** Mean validation W@0.90 (G1) on W1 batches 1–20, with every candidate attaining in
  every batch: 500 → **11,783**, 1,000 → 12,674, 2,000 → 18,641.
  - **The jobs.** 26082635, 26082637 and 26082639, all gates passing.
  - **The analysis.** `evidence/pilot-mlp-selection.json`, from `analyze_pilot.py` over the 8 completed runs.
- **An edge-of-grid limitation.** 500 is the smallest candidate. The grid is not extended, as the static arms were
  not (final-benchmark A1.2); this is reported as a limitation.
- **Bracketing and runtime.** All 8 completed runs (W1, W2, and W3 at 1,000 and 2,000) bracket 0.90 in every batch
  and panel. Stage A wall time is 0.04–0.65 h per run. W3 at 500 (26082645) is still running; it adds bracketing
  and runtime evidence only, and cannot change the choice, which depends on W1 alone.
- **CLI-I** uses b_max = 500. C-CLI takes its own choice from the addendum-A1 pilot.
- **Erratum.** §1's spec pin read `a2261ddde`, a transcription error. The frozen spec commit is
  `2261ddded71a438baccd1aa1858d6ebe5a80a382`, and its SHA-256 `8ad6afc0…` is unchanged.
- **The pilot is complete (2026-11-28).** W3 at 500 (26082645) completed with all gates passing. All 9 runs bracket
  0.90 in every batch and panel, with Stage A wall time of 0.04–0.65 h. The choice is unchanged: b_max = 500
  (`evidence/pilot-mlp-final.json`). The archive is `Research-Results/2026-11-28-cli-pilot-mlp/` (verified).

## 9. Result: the C-CLI b_max choice (2026-11-28; validation data only, rule as §4, addendum A1)
- **The choice: C-CLI b_max = 500.** Mean validation W@0.90 (G1) on W1 batches 1–20, with every candidate attaining
  in every batch: 500 → **5,085**, 1,000 → 7,296, 2,000 → 11,889.
  - **The jobs.** 26086853–26086861; all 9 gates pass, and all bracket 0.90 in every batch and panel.
  - **Wall time.** Stage A takes 0.07–1.68 h per run.
  - **Evidence.** `evidence/pilot-ccli-final.json`; the archive is `Research-Results/2026-11-28-cli-pilot-ccli/`
    (verified).
- **The same edge-of-grid limitation** applies as for CLI (§8).
- **Descriptive only, not an estimand.** At the same b_max on the same validation data, C-CLI's mean W1 W@0.90 is
  5,085 against CLI's 11,783. The comparison belongs to the primary.

## 10. The Stage B equivalence gate (2026-11-29, before any Stage B plan run)
- **The run.** CLI at b_max 500 (MLP, the entropy trigger and spec v3) on seed 20261202 W1, panel `val`, twice:
  - **Stage A:** `tests/cli_stage_a.rs::cli_stage_a_plan`, at the Stage B code revision. That revision has the
    per-maintenance RNG reseed and sorted sampling; the pilot runs of §3 used the earlier RNG, and their b_max choice
    is not revisited.
  - **Stage B:** `tests/cli_stage_b.rs`. Qdrant's own appendable Float16 Cosine segment, with points written through
    `upsert_point` and `delete_point`, CLI hosted in the LMI shell, maintenance under the segment and a forced flush
    after every batch.
- **Pass criteria, all of them:**
  1. **Batch-level agreement.** |ΔR@30 at 50K| ≤ 0.02 (G1 recall) in every batch.
  2. **Work.** The ratio of mean W@0.90 over batches 1–20, Stage B / Stage A, lies in [0.95, 1.05].
  3. **Structure.** The final bucket count is within ±5%, and the maintenance path (split or recluster) agrees in
     at least 18 of 20 batches.
  4. **Reload.** A Stage B segment reopened from disk at batches 1, 10 and 20 reloads a CLI state byte-identical to
     the live one.
- **Why there is a tolerance, not bit equality.** Qdrant normalizes with its SIMD path before Float16 storage, while
  Stage A normalizes with a scalar sum and then rounds to Float16. A few rows can therefore differ in the last
  Float16 bit.
- **The declared limit of this Stage B.** The harness drives one segment directly. Qdrant's collection, WAL and
  optimizer layers are not exercised. WAL replay safety rests on the idempotent `upsert` and on the segment-level G3
  tests.

## 11. Result of the Stage B equivalence gate (2026-11-29): FAILED on criterion 2
- **The runs.** Local, at revision `04d7d1d99` plus `tests/cli_stage_b.rs` (committed unchanged in `e0a3ec715`), with
  identical parameters for both stages. The evidence is `evidence/stage-b-equivalence-w1.json`.

| Criterion | Result | Pass |
|---|---|---|
| 1. Max \|ΔR@30 at 50K\| (G1) over 21 batches | 0.0104 (≤ 0.02) | yes |
| 2. Mean W@0.90, batches 1–20, B / A | **1.061** (allowed [0.95, 1.05]) | **no** |
| 3. Final buckets 3,450 → 3,428 (−0.6%); paths agree in 20 / 20 | | yes |
| 4. Reloads at batches 1, 10 and 20, byte-identical | 3 / 3 | yes |

- **What was observed, descriptively.**
  - **The build is identical:** batch 0 has W@0.90 = 3,483 in both stages.
  - **Structure stays aligned:** the maintenance path agrees in every batch, and bucket counts are within about 1%.
  - **The per-batch work ratio then fluctuates in both directions** (0.89–1.25). This is consistent with MLP
    fine-tuning amplifying last-bit differences in the stored Float16 rows: Qdrant's SIMD normalization against
    Stage A's scalar normalization. No systematic defect has been identified.
- **The consequence,** as §2 preregistered: "If it does not [reproduce Stage A], the pilot is repeated on Stage B."
  The tolerance is not changed after the data. The author decides between repeating the pilot on Stage B (9 MLP jobs;
  C-CLI's routing has no training) and any other course, recorded as a dated amendment.
- **Diagnostics run after this result, descriptive only.** C-CLI Stage A against Stage B, and Stage A against Stage A
  with seed 43, both reported in §12.

## 12. Diagnostics after the §11 failure (2026-11-29; descriptive, run after the gate result)
| Comparison (W1, seed-20261202 plan, b_max 500, panel `val`) | Mean W@0.90 ratio | Max \|ΔR@30 at 50K\| | Final buckets | Paths agree |
|---|---|---|---|---|
| MLP CLI, Stage B / Stage A, seed 42 (the §11 gate) | 1.061 | 0.010 | 3,428 / 3,450 | 20 / 20 |
| **MLP CLI, Stage A seed 43 / Stage A seed 42** (same code) | **1.185** | 0.014 | 3,259 / 3,450 | 19 / 19 |
| C-CLI (centroid, no training), Stage B / Stage A, seed 42 | 0.967 | 0.005 | 3,409 / 3,395 | 20 / 20 |

- **What these runs show.** MLP CLI's own run-to-run variation across seeds (about 18% in mean W@0.90) is roughly 3×
  the Stage A / Stage B difference (about 6%). Without training (C-CLI), the two stages agree within about 3%.
  - **So §10 criterion 2's 5% tolerance** was tighter than the algorithm's own seed variation.
  - **Stage B is within that variation;** no Stage B defect has been found.
- **A consequence for the pilot.** The pilot's b_max margin (500: 11,783 against 1,000: 12,674, about 7.5%) is
  smaller than this seed variation. The b_max choice therefore rests on one seed, and that is reported as a limitation.
- **The evidence.** `evidence/stage-b-diag-ccli.json` and `evidence/stage-b-diag-mlp-seed43.json`; local runs at
  `5e7c06693`.

## 13. Author decision (2026-11-29, after §11–§12, before any Stage B pilot data): repeat the pilot on Stage B
- **The decision.** As §2 preregistered, the MLP CLI selection pilot is repeated on Stage B (`tests/cli_stage_b.rs`).
  It covers the same plans, panels, candidates (b_max ∈ {500, 1,000, 2,000}), seed (20261202), rule (§4) and gates
  (§5). The jobs run `pbs/cli.pbs` with `STAGE=B`; that is 9 jobs.
- **The Stage B choice replaces the Stage A choice (§8) for CLI and CLI-I.** C-CLI keeps its §9 choice, because its
  Stage A and Stage B agree (§12).
- **The added Stage B gate per job:** the reload identity at batches 1, 10 and 20, asserted in the run.

## 14. Result: the Stage B b_max choice for CLI and CLI-I (2026-11-30; validation data only, rule as §4, decision §13)
- **The choice: CLI b_max = 500, on Stage B.** Mean validation W@0.90 (G1) on W1 batches 1–20, with every candidate
  attaining in every batch: 500 → **9,988**, 1,000 → 13,905, 2,000 → 18,712. It replaces §8 as §13 prescribes; the
  value is the same as Stage A's. CLI-I takes b_max = 500; C-CLI keeps its §9 choice (500).
- **The jobs.** 26132003–26132011 (staging `native-f60ef596d1c9`, commit `f60ef596d`), all exit 0, PBS walltime
  0.5–1.5 h each.
- **Gates.** All 9 runs pass (§5): checksums verified (`SHA256SUMS`), completeness, the G1 known answer (minimum
  1.0 at the exhaustive budget on every batch and panel), monotone work, and G2 inside every maintenance.
  - **The reload identity (§13)** held at every reload performed: batches 1, 10 and 20 on W1 and W2. The W3 plan
    has batches 0–19, so its runs reload at batches 1 and 10 only; batch 20 does not exist there.
- **Bracketing.** Every run brackets 0.90 in every batch and panel.
- **Fine-tune seconds on W1** (tie-break only, not used): 471, 187 and 90 s for 500, 1,000 and 2,000.
- **Evidence.** `evidence/pilot-stageb-final.json` (`41a18a76…`), from `analyze_pilot.py` (`2426ebc4…`, as
  committed) over the 9 runs on MetaCentrum. Raw runs stay on MetaCentrum storage.
- **Descriptive, not an estimand.** Stage B's W1 value at 500 (9,988) is below Stage A's (11,783), within the
  seed-to-seed variability seen in §12 (MLP seed 43 against 42: ratio 1.185).
- **The edge-of-grid limitation** of §8 still applies.
