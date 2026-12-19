# Independent analyzer for the PostgreSQL Task 4.3 studies (F-PG, M-PG, D-PG)

**Qdrant side, written 2026-12-07** at the author's request ("yes start the analyzer"), as the second analyzer of the
PostgreSQL repository's `docs/research/task43/TASK43_CROSS_CHECK_REQUEST.md` (the A9.6d / A10.4 rule: 1e-9 relative on
every value, identical decisions).

## Independence
- Written from that request and `docs/research/task43/PREREGISTRATION_TASK43_DRAFT.md` (with its dated notes of 6-7
  December: the F-PG latency estimator, F-PG-CLI, the D-PG HNSW-build note) only, read at PostgreSQL commit
  `c388532`. The PostgreSQL analysis code (`native/dli/experiments/analyze_task43.py`) was **not** opened.
- The bootstrap follows the shared convention both engines already agree on (Qdrant `analyze_final.ratio`); a test
  checks that this implementation reproduces it exactly on the same data. Latency follows the PostgreSQL protocol's
  approved order statistic s[floor(n/2)] (not `np.median`).
- **No PostgreSQL output exists at the time of this commit.** These hashes are committed before any is opened:

| File | sha256 |
|---|---|
| `t43_independent.py` | `f63be71d113d45d110bcbff9b28313129b16115b98af353fd7b8fddb0cb80075` |
| `test_t43_independent.py` | `1b1256427070a4e8e1fda46f3b1b9e8355c7e34882d17b87573f09df2477a802` |

## What it computes
- **F-PG:** F-PG-A (11, F-A rule), F-PG-B (22, work and latency), F-PG-IVF (22), F-PG-CLI (22), §5.2 + A2 + C1; the
  W1 correlated rows as descriptive; the index-only ratio beside every total-work ratio. Gates re-derived from the rows:
  hits recomputed from `ids` against the oracle tie sets and k_eff, `index_scored + rerank_scored == scored_total`,
  no duplicate (batch, query, budget) across windows and parts, G1 recall 1.0 at the exhaustive knob of every exhaustive
  arm on the independent sets.
- **D-PG:** the 18 comparisons (S = 8 "not run"); `scored_total == sum(shard_scored)`; the DLI-best exhaustive gate.
- **M-PG:** each build's knob (C1), F and the three budgets; and (added 2026-12-09) each capped evaluation, recomputed
  from its `eval/rows.jsonl`: per pass the mean G1 recall, p50/p95 client latency (order statistic s[⌊p·n⌋]) and mean
  scored work; answer consistency (hits and work equal across passes, equal to the build's hits and to the uncapped
  full-memory evaluation); the cap (the recorded cgroup limit and memory+swap limit equal to the budget recomputed here
  from B and F, verified by the host, peak charge not above it). Major faults, read bytes and cgroup peaks are carried
  as recorded measurements. No bootstrap: M-PG is descriptive. Runs on the MetaCentrum frontend (small files, seconds;
  author, 9 Dec: no job); D-PG runs locally (author), F-PG as a job.

## Tests and format check
- 7 tests on synthetic data with planted answers pass (C1 boundary, interpolation, upper bound, A2 bound rule, the
  latency order statistic, planted ratios and decisions, window and part merging with its gates, and exact agreement
  with the shared bootstrap).
- Format check on MetaCentrum (2026-12-07, nothing copied off): the six F-PG 1M timing runs (validation panel, 64
  queries, 21 batches) and the D-PG 100K gate (validation). Every gate passes: 0 hit, sum and duplicate mismatches, and
  every exhaustive arm's known answer holds in every batch. No ratio value was printed or recorded: these are
  validation rows and a format check only.

## Addition of 9 December 2026 (M-PG evaluations), before any PostgreSQL M-PG output was opened
Written from the protocol's "Memory — M-PG" section and its amendments (final B = 423,067,648 bytes) and the
cross-check request's M-PG list. A format check on one capped run (C-CLI f = ¼, 26399739, against the uncapped
26396395) printed only pass/fail flags: format readable, consistent, cap enforced. Tests: 8 of 8 pass (new:
`test_mpg_eval_recomputes_and_checks`).

| File | sha256 |
|---|---|
| `t43_independent.py` | `d44d215091c4c1d3a51a22d8e73dd976b17d562f90da244c77b6d5e5ccbcd851` |
| `test_t43_independent.py` | `2a3a05d45c878f63dd5506329de8792cf8b5202debb94f1d5c45b036772c19b1` |

## Dated note of 9 December 2026: input format (before running M-PG or opening any PostgreSQL M-PG output)
The PostgreSQL side published `mpg_inputs.json` (sha256 `510f7f946b2a4e7d5d1cecbd2e61df6b4078c6a1d2537c7708184feb7468e3c5`)
in a format that differs from what this analyzer read, and flagged the differences. Adapted, with no change to any
estimator, threshold or check:
- entries locate their run as `dir` (`path` still accepted);
- no top-level `B_bytes`: B is recomputed from the `base` section (six full-memory 1M runs) as max peak anonymous +
  max peak shared memory over their passes, the definition of the 8 December final-B amendment;
- the `base` runs are evaluated (recall, latency, consistency; no cap) and used as the uncapped reference for each
  arm's capped evaluations; each base knob is checked against the knob recomputed from the build;
- each capped evaluation's recomputed budget is compared with the list's `budget_bytes`;
- admission: every run's `SHA256SUMS` must verify and its own hash must equal the list's `sha256sums_sha256`.
F-PG (flagged at the same time): an entry's `batches` range (half-open `lo:hi`) is honoured; only those batches of
that window are read, so a cut window's half-written batch and a resumed window's overlap are not counted twice.
Tests: 10 of 10 (new: `test_mpg_published_format_and_B`, `test_fpg_batch_ranges`).

| File | sha256 |
|---|---|
| `t43_independent.py` | `56457de09d7223664667f0b383ab67ea38df50c6757442501fa2f830068a7293` |
| `test_t43_independent.py` | `dcd3128cb26980e349a1234d5563b5138068e75e6514d069286081ecf0085e30` |

## M-PG run of 9 December 2026 (before opening PostgreSQL's `MPG.json`)
On the MetaCentrum frontend, no job: `t43_independent.py` `56457de0…7293` on `mpg_inputs.json` `510f7f94…e3c5`,
8 min 57 s (most of it the checksum verification). Output `$ROOT/a10-20261202/t43-independent-qdrant/MPG_independent.json`,
sha256 `475a1020620af22129c477cfd5c228da20f672e36607cca9657d24baaf5a8e4a`. Summary line: B 423,067,648; all 30 runs
admitted (6 builds, 6 base, 18 capped); every capped evaluation consistent and its cap enforced.

## M-PG comparison, 9 December 2026: AGREED
After the hash above was committed, PostgreSQL's `MPG.json` (sha256 `b64713bd…c713`, equal to the published hash) was
compared with `compare_mpg.py` (sha256 `a697aee6a62a192885f92eba034e8f33d9013033d6c267e8676035337908b899`): **859 values, 0 disagreements at 1e-9 relative**
(B; per-arm base peaks; F, knob, knob recall and the three budgets per build; per capped evaluation and pass: queries,
recall, p50, p95, consistency, budget, limit, major faults, read bytes and every cgroup peak component). No entry of
theirs is missing from mine. Flags: all 30 runs admitted, every capped evaluation consistent (across passes, with the
build and with the uncapped base run), every cap enforced, every recomputed budget equal to the list's, every base
knob equal to the build's. M-PG is descriptive; no decisions. One attempt, no correction.

## Dated note of 9 December 2026: D-PG input format (before running D-PG or opening PostgreSQL's `DPG.json`)
PostgreSQL's analysis job 26415851 (exit 0) published `dpg_inputs.json` (sha256
`7eeb42fab0a0f6cc0b16aa82b8a00f7f8212cf7214f36d0511d00b2414d61b09`, from its `OUTPUT_SHA256SUMS`): 25 parts, each a
query range of one (arm, S). Adapted, with no change to any estimator, threshold or decision rule:
- entries locate their run as `dir` (`path` still accepted);
- each part reads only its `queries` range (half-open `lo:hi`); rows outside it are counted and fail the gate;
- admission without the whole directory: the run's `SHA256SUMS` hashes to the list's `sha256sums_sha256`, and the
  part's `<arm>/rows.jsonl` hashes to its `SHA256SUMS` entry.
Run locally (author, 9 Dec): only each part's `rows.jsonl` and `SHA256SUMS` (about 1.0 GB) are copied to a temporary
folder in WSL and deleted after the run. Tests: 11 of 11 (new: `test_dpg_parts_ranges_and_admission`).

| File | sha256 |
|---|---|
| `t43_independent.py` | `3c6d8658a5caa694fb015713e20114c4a8678e0a685c7ff325723906c756194a` |
| `test_t43_independent.py` | `e30e119964b3e896dc93beef5c58507d12cd26c8eecfeb04dd7e59ec8a7caef6` |

## D-PG run of 9 December 2026 (before opening PostgreSQL's `DPG.json`)
Locally in WSL (no job; author's choice), `t43_independent.py` as committed in `fafc6ea64`, on `dpg_inputs.json`
`7eeb42fa…1b09`, 10,000 resamples, 4 min 13 s. Output kept at `$ROOT/a10-20261202/t43-independent-qdrant/DPG_independent.json`,
sha256 `9a895284d5a7a588b95f17bbf8b00edaeb4f1ac73f56c8aeeec1485e9c740ced`. Gates: all six (arm, S) pass (admission,
query ranges, work sums, duplicates, DLI-best exhaustive known answer). Decision counts: worse 7, not decidable (upper
bound) 5, not run 6 (S = 8).

## D-PG comparison, 9 December 2026: AGREED
After the hash above was committed, PostgreSQL's `DPG.json` (sha256 `8d9e4bbb…7d6f`, equal to its `OUTPUT_SHA256SUMS`)
was compared with `compare_dpg.py` (sha256 `de4670282ad71b87be578a12f10f49532b7b64183eb646a854d10200355eab46`): **18 comparisons, 618 values, 0 disagreements at
1e-9 relative, identical decisions** (worse 7, not decidable (upper bound) 5, not run 6). Compared per comparison: the
decision, R, both intervals, attained batches and their list, upper-bound batches of each arm, rejected resamples and
every per-batch X and Y. One attempt, no correction. The local copy of the rows was deleted after the run.

## Addition of 9 December 2026: D-PG rerun check (before any rerun data existed)
For the author's single-cluster rerun (`DPG_LATENCY_DIAGNOSTIC_2026-12-09.md`; PostgreSQL note `4ef1a95`, jobs
26424103–26424127, all queued when this was written). `t43_independent.py dpg-rerun --orig-inputs <original
dpg_inputs.json> --inputs <rerun dpg_inputs.json>` independently repeats the PostgreSQL side's `dpg_rerun_check.py`:
every (arm, S, batch, budget, query) must have the same `scored_total` and `recall30_g1` in both, over the same keys;
per rerun part it reports the hosts and the median `shard_client_ns − shard_server_ns` per shard. Then the ordinary
`dpg` analysis runs on the rerun inputs (latency cells used; work cells must equal the agreed ones). Runs locally,
like the original D-PG check. Tests: 12 of 12 (new: `test_dpg_rerun_check`).

| File | sha256 |
|---|---|
| `t43_independent.py` | `252dbadcbb06019052ac58975672176825c72cece4e78229bd4c4d54f34176e6` |
| `test_t43_independent.py` | `4fae8df6efa59e84b6e43fa590b639d8fe665594bea433f28b8133b6dd53c7bf` |

## Dated note of 10 December 2026: F-PG input format (before running F-PG or opening any PostgreSQL F-PG output)
The PostgreSQL side published `fpg_inputs.json` (sha256 `6c67d586eab967bd7d68cad077d5bac504b5267411abb1ca2f9ed96e793b9ce8`;
363 windows, 78 cells, 2 replaced jobs not admitted). Each entry carries `dir`, `batches` (half-open lo:hi), `queries`
("all" or lo:hi; 32 half-panel entries) and `sha256sums_sha256`. Adapted, with no change to any estimator, threshold,
family or decision rule:
- each window reads only its `batches` and its `queries` range; rows of the right batches outside the query range
  are counted (`out_of_range`) and fail the gate;
- admission: each window's `SHA256SUMS` hashes to the list's value, and each `run/*/rows.jsonl` and
  `run/*/oracle.jsonl` hashes to its line in it.
Run as a MetaCentrum job (author's choice), `t43_independent_fpg.pbs`, which verifies the input list's and the
analyzer's hashes before running. Tests: 13 of 13 (new: `test_fpg_query_ranges_and_admission`).

| File | sha256 |
|---|---|
| `t43_independent.py` | `13ece7430e6d2b17d97616b5e053e1b460ff84ce9469f8adadb2b739640976b7` |
| `test_t43_independent.py` | `9cb8f6ba9fe3db6089ef0edcfb8791398e214b7ce0354780844364ce4b65a9dd` |
| `t43_independent_fpg.pbs` | `6a45c7c53fd8b153a102a3139326dcb4fc167919958eb891d6d3b1190f7f0be0` |

## F-PG run of 10 December 2026 (before opening PostgreSQL's `FPG.json`)
Job 26446734 (exit 0, about 1 h; analyzer `13ece743…b7b7` on `fpg_inputs.json` `6c67d586…9ce8`). Output
`$ROOT/a10-20261202/t43-independent-qdrant/fpg-20261210/FPG_independent-26446734.pbs-m1.metacentrum.cz.json`,
sha256 `02112576ff97722e05128d25a752de917d9cb7146b1eabea7c524f2f02ed8f6e`. Gates: all 78 (workload, arm, set) cells
pass (admission, batch and query ranges, work sums, hits against the oracle, duplicates, known answer). Decision
counts: F-PG-A supported 11; F-PG-B worse 7, not decidable (upper bound) 15; F-PG-IVF better 13, worse 6, equivalent 1,
inconclusive 2; F-PG-CLI better 17, equivalent 3, worse 2; correlated: descriptive 7, not attained 7.

## F-PG comparison, 10 December 2026: decision families AGREED; correlated rows: two coverage questions
After the hash above was committed, PostgreSQL's `FPG.json` (job 26446733, exit 0; sha256 `af7b83d9…cba5`, equal to its
`OUTPUT_SHA256SUMS`; its rebuilt input list equals the published `6c67d586…9ce8`) was compared with `compare_fpg.py`
(sha256 `9254256d399dfe2f255ecea70b2a6ce2c9ce94602372c8a0fbf164c4dc3a0f99`), matching comparisons by (workload, set, X, Y, metric): mine 91, theirs 87, 87 matched; 4,454 values.
- **F-PG-A (11), F-PG-B (22), F-PG-IVF (22), F-PG-CLI (22): AGREED.** Every decision, R, both intervals, attained
  batches, bound batches, rejected resamples, every per-batch X and Y and every index-only R and interval equal at
  1e-9. The only differing field is `decision_before_bound_rule`: empty in mine when no bound applies, equal to the
  final decision in theirs (62 cases, all identical decisions) — representation, not a value.
- **Correlated (descriptive, 10 matched rows): every R, interval and attained count equal.** Representation
  differences: label wording ("descriptive (correlated)" vs "descriptive"); `batches` = eligible batches in mine,
  attained batches in theirs; HNSW bound batches at correlated 0.01 recorded per batch in mine (`Y_kind`
  upper_bound at batches 1–2) and as `upper_bound_y` in theirs; mine also lists a per-batch X where Y is not attained.
- **Two coverage questions (no decision depends on them), for the PostgreSQL side and the author:** (1) index-only
  ratios on the correlated rows: mine computes them (cross-check request: "reported beside every total-work ratio"),
  theirs leaves them empty (5 rows); (2) correlated **latency** rows R(DLI-best, HNSW) and R(DLI-best, IVFFlat) at
  correlated 0.1 and 0.01: in mine (4 rows), absent in theirs. Which reading of the protocol holds decides whether
  these rows are reported; neither changes any decision.
One attempt, no correction.

## Author decisions of 11 December 2026 (PostgreSQL Task 4.3)
- **D-PG:** fallback applied (see `DPG_LATENCY_DIAGNOSTIC_2026-12-09.md`, "Outcome"); the rerun's latency is a
  descriptive sensitivity analysis. Its independent check (this analyzer's `dpg` on the rerun list `700da7bf…955c`) is
  descriptive and runs locally when the PostgreSQL side publishes its descriptive output; `dpg-rerun`'s exact
  equality is reported as failed by design, not used as a gate.
- **F-PG correlated rows:** include index-only ratios beside the correlated work rows and the 4 correlated latency rows
  (descriptive). The cross-check is repeated on those rows once the PostgreSQL side adds them.
- **A15-PG and A16-PG:** frozen by the author as drafted (PostgreSQL repo `docs/research/architecture/A15_PG_A16_PG_PROPOSAL_2026-12-11.md`).

## F-PG re-check of the 9 added descriptive rows, 11 December 2026: AGREED (F-PG complete)
PostgreSQL's new `FPG.json` (job 26457243; sha256 `4bce38a6651d18e72748f91062210c2c2f1dcfca58e6261a295fd0d534aa1664`, equal to its
`OUTPUT_SHA256SUMS`; input list unchanged `6c67d586…9ce8`) against my unchanged output `02112576…` (`compare_fpg.py`): **91 of
91 comparisons matched, 4,562 values**; the 77 decision comparisons unchanged and agreed; the 5 correlated index-only
ratios and the 4 correlated latency rows now present in both and **equal at 1e-9** (R and both intervals). Remaining
differences are representation only, as before: decision wording ("descriptive (correlated)" vs "descriptive"),
`batches` (eligible vs attained), per-batch entries for batches where neither arm attains (listed in mine, omitted in
theirs), HNSW bound batches at correlated 0.01 (per-batch `Y_kind` in mine, `upper_bound_y` [1, 2] in theirs), and
`decision_before_bound_rule` (empty in mine when no bound applies). **F-PG can be released.**

## D-PG descriptive rerun, run of 11 December 2026 (before opening PostgreSQL's `DPG-RERUN.json`)
Locally (author's choice), `t43_independent.py` `13ece743…b7b7` `dpg` on the rerun list `dpg_rerun_inputs.json`
`700da7bf…955c` (25 single-cluster parts). Output kept at `$ROOT/a10-20261202/t43-independent-qdrant/DPG_RERUN_independent.json`,
sha256 `ef6ade60edcd5771c7dc2adc9075404be31026e0d6cccc13f097ab39075eb220`. Gates: all six (arm, S) pass. Labels (descriptive
sensitivity analysis, no decisions by the author's rule of 11 Dec): worse 8, not decidable (upper bound) 4, not run 6.

## D-PG descriptive rerun comparison, 11 December 2026: AGREED
After the hash above was committed, PostgreSQL's `DPG-RERUN.json` (job 26457242, sha256 `41beee07d47c444ea936bc95b94e2f8da21f080cf8384160beef093a50c2efae`,
equal to its `OUTPUT_SHA256SUMS`) was compared with `compare_dpg.py`: 18 comparisons, 618 values; **every R, interval,
attained count, bound list and per-batch value equal at 1e-9**. The 12 differing entries are the decision labels only:
this analyzer applies the §5.2 rule, the PostgreSQL side labels every row "descriptive", as the author's rule for the
rerun requires (sensitivity analysis, no decisions). Single-cluster latency ratios (descriptive): DLI-best S = 2 / 1
1.166 [1.161, 1.171], S = 4 / 1 1.207 [1.203, 1.211]; HNSW 1.917, 2.425 (bounds); DLI-best / HNSW 5.605 (S = 2),
4.588 (S = 4). Every point estimate now lies inside its interval (cf. the original runs' stall). The local copy of the
rows was deleted after the run. One attempt, no correction.

## Attempts
Every run of this analyzer on PostgreSQL primary outputs will be listed here with its job, inputs and output hash.
- **F-PG, attempt 1 (2026-12-10 ~23:00 CET):** job 26446734 (`t43_independent_fpg.pbs`, 4 CPUs, 48 GB, 12 h) on the list
  `6c67d586…9ce8`, analyzer `13ece743…b7b7`; output in `$ROOT/a10-20261202/t43-independent-qdrant/fpg-20261210/`. Its hash is
  committed before PostgreSQL's F-PG output is opened.

## A15-PG independent recount (2026-12-14)
- **Request:** postgresql `docs/research/engineering/A15_PG_CROSS_CHECK_REQUEST.md` at `d73c607`. Inputs: the ten
  archives listed there under `$A10`; two (`26476060`, `26476063`) have only post-hoc checksum manifests (14 Dec).
- **Code:** `a15pg_recount.py` at `1347db751` (sha256 `8d0598b7…3b29`), written from the request and the frozen
  protocol only. Verifies each manifest's sha256 against the request and re-hashes every listed file (118), counts
  per (arm, kill point) from `run/trials.jsonl`, and re-derives each crash trial's class from its evidence
  (descriptive). Run on the MetaCentrum frontend, 14 Dec.
- **Output:** `a15pg_recount_qdrant.json`, sha256 `69181d7c605f6690bae200069187b828df838b3edfbcb7e6ba82d62fb96af249`,
  **committed before opening** `A15_PG_RESULTS.md`, the primary recount or any `classification.json`.
- **Superseded run:** the first run (code `921b3d9ed`) mis-parsed archive names (the job-id suffix contains a hyphen)
  and reported false scope problems; its output (sha `7200449f…`) was never committed or compared, and is kept on
  MetaCentrum as `superseded-run1-…`.
- **Not blind in full:** before this check the Qdrant side had seen pass totals of the A15-PG jobs in status messages
  (E1 and DLI-best all passing; compendium robustness table), not the per-class breakdown of the result set.
- **Comparison (after the hash commit, 14 Dec):** primary recount
  `/storage/brno2/home/nico/lmi-metacentrum/a15pg_recount_primary.json`, sha256 `1a55134c…8b95` (matches the request).
  **AGREE:** all 24 arm × kill-point cells identical in trials (8 each, 192), trials with `pass` true (192 of 192) and
  every class count. HNSW publication: the primary keeps it as a cell with 0 trials and one `not applicable`
  marker; this recount lists the same marker separately (representation only).
- **Class re-derivation (descriptive, not part of the test):** 191 of 192 rows match. The exception is E1 insert
  trial 7 (26476056): killed, `mid_statement` true, WAL written inside the statement (30.4 MB), but `xid_status`
  **committed**; recorded "kill after completion". This recount's rule checked WAL before the commit status and
  derived "mid-statement proven". The recorded class is the sounder reading (a committed xid means the statement
  finished before the kill), but the one-line rule in the request does not state the precedence. **Suggestion for the
  PostgreSQL side:** state in the protocol's class rule that a committed xid takes precedence over WAL written, and
  that `mid_statement` means the watcher fired while it saw the statement running, not that the kill landed inside
  it. No count changes either way: the class is not "mid-statement proven" in the recorded counts.
- **Integrity:** all ten manifests match the request; all 118 listed files re-hash correctly, including the two
  post-hoc manifests (which freeze the state of 14 Dec only, as the request says).

## W4/W5 analyzer with the 15 December IVFFlat rule (2026-12-15, before any W4/W5 output was opened)
- **Code:** `t43_w45.py` (sha256 `3a855938…0b32`), tests `test_t43_w45.py` (`64efd8f5…74a4`). Estimators, bootstrap and decision rules are
  imported unchanged from `t43_independent.py` (`13ece743…76b7`, the version used for the released analyses). Grids,
  family sizes (A 5, B 30) and gates are the freeze's. 48/48 tests pass (35 new, all on synthetic data).
- **Written from** PostgreSQL commit `1747905`: the freeze, the 14 December amendment, the recovery table,
  `IVFFLAT_EMPTY_2026-12-15.md`, DEC16 and DEC20. Raw field names come from the collection runner
  (`task43_dpg.py`, `task43_coordinator.py`, `task43_shard_query.py`, `distributed_coordinator.py` at `089e008`); the
  runner and dispatcher diffs of that commit were read.
- **Not opened:** `tools/pg_delete_analysis.py` and its test (`c2cd8a4`); also `tools/pg_ivf_empty.py`,
  `tools/pg_ivf_empty_report.py` and `IVFFLAT_EMPTY_COUNTS_2026-12-15.csv`, which implement or report the same rule.
- **Empty replies.** In the ten named windows only, `ids = []` is kept as an ordinary row (recall 0, work 0, its
  measured server time) if one audited "measured" record proves it: both aggregates null or both [], the single
  zero-call trace, executor count 0, the same server time. It is in every denominator and every bootstrap draw.
  `empty_counts.json` must list every (batch, probes) cell and equal the audited records, warm-up and measured apart.
- **Rejected (the whole input, nothing is analysed):** any other empty reply; ids with zero work; an empty reply with
  work or hits; a measured empty at 10,000 probes; a missing, repeated or malformed audit record; audit files outside
  the ten windows; missing or repeated rows; an input list that admits one of the ten original jobs, or that does not
  lead from each original to its replacement.
- **Disclosure:** the rule was changed after ten failures were seen. It goes beside every IVFFlat result of W4 and W5.
- **To settle with the PostgreSQL side before outputs are compared** (conventions the documents do not fix):
  1. In the bootstrap, when a batch of a resample misses 0.90 the resample is rejected and **no further batch is drawn
     for it** (Qdrant `analyze_final.ratio`). Drawing the remaining batches anyway gives other random streams, so the
     intervals would differ beyond 1e-9 whenever a resample is rejected.
  2. W4/W5 are descriptive. This output keeps the frozen rule's label in `decision` and adds `"descriptive": true`.
  3. `grid_point` is the knob value, not its index.
- **Limits:** IVFFlat's own-measure check at 10,000 probes is taken from the runner's `gates.json`; here only a full
  30 ids is required. W3 and A9 are not covered by this file.

## W3-W5, A9 and A14.3 analyzer (2026-12-15, before any of their outputs was opened): supersedes `t43_w45.py`
- **Code:** `t43_primary.py` (`62a6f93e…`), tests `test_t43_primary.py` (`766eb913…`). `t43_w45.py` (commit `9488c96dc`) was renamed and
  extended; it never ran on PostgreSQL data. Estimators are still `t43_independent.py` unchanged.
- **Written from** PostgreSQL `ANALYSIS_NOTE_2026-12-15.md` (`3fe9297`) on top of the documents listed above, plus the static
  driver `tools/pg_primary_static.py` for raw field names. **Not opened:** `pg_primary_analysis.py`,
  `pg_primary_inputs.py`, `pg_delete_analysis.py`, their tests, `pg_ivf_empty*.py`, the empty-counts CSV.
- **S-LMI and S-LMI/4 empty replies** (author decision after the rows were seen; disclose): `ids = []` is an ordinary row
  (recall 0, work 0, measured time) when index, executor, delta and total work are all zero, below 10,000 probes. No
  audit file exists for them. A nonempty reply needs positive total work; S-LMI/4 may answer from its delta alone. The
  ten-window IVFFlat rule is unchanged; every other empty reply rejects the input.
- **Now fixed by the note** (were open this morning): W4/W5 `decision = "descriptive"`; output and family names; W3
  batches 0-19; replication; `recall_50k` averages `exact` and `interpolated` only.
- **Settled 15 December, before outputs are compared (the author, for the PostgreSQL side): bootstrap draws.** Both sides
  draw one query sample per batch, shared by both arms, batches in ascending order; a resample stops as soon as either
  arm misses 0.90 in a batch, is rejected and counted, and the next resample continues from the same generator. This
  is what `t43_independent.ratio` does; no code change.
- **Still open, layout only:** `grid_point` is the knob value; diagnostics also list measured empties per batch and probes
  (`empty_replies`, not in the note).
- **Frozen family sizes are kept** where rows are unavailable: A9-A has 10 rows at size 14, A9-B 40 at size 56.

## A12-PG, F-PG matched cleanup and M-PG used footprint (2026-12-15): own outputs, before opening the PostgreSQL ones
- **Requests:** postgresql `A12_PG_AGREEMENT_REQUEST.md`, `fpg/SENSITIVITY_AGREEMENT_REQUEST.md`,
  `mpg/MPG_USED_CROSS_CHECK_REQUEST_2026-12-15.md`.
- **Code** (commit `d70a4e5c2`, written from the frozen protocols, DEC16 and the raw schemas): `t43_secondary.py`,
  `t43_mpg_used.py`; estimators `t43_independent.py` unchanged. 24 tests.
- **Run:** here, on 15 December. Raw rows were streamed over ssh, hashed against each archive's SHA256SUMS on the way and
  reduced in memory; no raw file was stored locally and no job was submitted.
- **Outputs** (`outputs-20261215/`, hashes in its `SHA256SUMS`): `FPG_SENS_independent.json` `f63f755d…9900`,
  `MATCHED_COST_independent.json` `7e3f5364…93ef`, `MPG_USED_independent.json` `aabee8ba…dff0`. A12-PG follows in its own
  commit, also before its PostgreSQL output is opened.
- **Gates passed:** list hashes pinned in the requests; 43 sensitivity and 23 original W2 control archives; every hit count of
  the sensitivity list re-derived from its oracle; DLI-best evidence identical to the released jobs; same plan; a VACUUM
  record for every batch 1-20; live sets equal between original and matched runs. Used footprint: U, F and both caps
  recomputed; cgroup limits; snapshot digest; answers and work equal to the build, the uncapped base and across passes.

### Comparison, 15 December 2026 (after commit `5e40c0df7`): F-PG matched cleanup and M-PG used footprint AGREED
The PostgreSQL files match their committed hashes (`FPG-SENS.json` `959232ad…`, `MATCHED-COST.json` `1268de16…`,
`MPG-USED.json` `09b16fef…`). Compared with `compare_json.py` (numbers at 1e-9 relative, the rest exactly):
- **FPG-SENS:** 3,237 numbers and 457 other values equal (largest relative difference 6.8e-16): all 20 rows, both intervals,
  bounds, attainment and every per-batch value. Their `index_only` also lists batches, decision, bounds and per-batch
  values; the 400 per-batch values and the bound lists equal this side's `per_arm`. `study` is worded differently.
- **MATCHED-COST:** 11,000 numbers and 1,224 other values equal (3.3e-12): all ten cells, 200 paired batches, no
  missing pair. Only the wording of `limitations` differs.
- **MPG-USED:** 448 numbers and 68 other values equal, no difference, after mapping the layout (this side nests arm/f
  and passes; theirs is a list of 12 original/sensitivity pairs).
- One run each, no correction on this side. **All three can be released, as descriptive results.**
- **To disclose with the released F-PG-IVF rows on W2 (not a change of them):** the ten released "better" verdicts were
  measured against an IVFFlat control that was never vacuumed. With matched cleanup the work ratio DLI-best / IVFFlat is
  above 1 at every selectivity (1.31 to 1.62, every 95% interval above 1.05); the latency ratio is below 1 at
  selectivity 1, 0.1 and 0.03 and above 1 at 0.3 and 0.01.

### A12-PG (2026-12-15): own output, before opening the PostgreSQL one
`A12_PG_independent.json` `98f3f6b5…25afa`, same code commit and method: 342 archives (the F-PG independent-selectivity
windows, D-PG, the D-PG rerun, six M-PG builds) plus 18 capped evaluations. Every row and batch file read matches its
SHA256SUMS. F-PG hits were not re-derived from the oracle here; that was done on the same archives in the F-PG check.

### A12-PG comparison, 15 December 2026 (after commit `bfcc9a1b5`): values agree, ONE FIELD DEFINITION TO SETTLE
`A12-PG.json` matches its committed hash (`afac786b…`). 84 cells, six proxies, 18 capped evaluations.
- **Open: `service.search_s`.** As compared, it differs in all 84 cells. Theirs is the mean over batches of the **median**
  query time; this side's is the mean over batches of the **mean** query time, so that `qps` = 1 / `search_s`. Both follow
  from the two sides' own per-batch values: 84/84 in each direction. DEC16 names the field without defining it. `qps` itself
  is equal in all 84 cells and follows the frozen definition ("reciprocal mean query seconds"). In their file
  `search_s` is therefore not 1 / `qps`. No other published value depends on it: the proxies use the median, as frozen, on
  both sides.
- **After mapping that field and the layout, 14,971 numbers and 1,958 other values are equal, no difference** (largest
  relative difference 3.4e-16). Layout: cap key `1` / `1.0`; this side's `composite_s` also lists batch 0; wording of `study`,
  `label`, `caveats` and `unknown`.
- **Release condition:** the request asks for identical values and no release on disagreement, so A12-PG waits for an agreed
  definition. Suggestion: keep both numbers unchanged and rename the fields (`search_p50_mean_s` for theirs,
  `search_mean_s` = 1 / qps for this side's). No output was changed or rerun here.

### A12-PG field rename (author's decision, 15 December 2026)
`service.search_s` is renamed on both sides, with no value changed: **`search_mean_s`** here (mean over batches of the mean
query time, 1 / `qps`) and **`search_p50_mean_s`** in the PostgreSQL output (mean over batches of the median). Each side
can derive the other's value from its own per-batch data: 84/84 both ways.
- Here: `t43_secondary.py` now writes `search_mean_s`. `outputs-20261215/A12_PG_independent_renamed.json`
  `b5b002daec1b71d13cb13fa17c3bebb15e9d0c82561d4ac1a9cb941fa9de3b31` is the committed output with the 84 keys renamed, not a rerun; the original `98f3f6b5…25afa` is kept unchanged.
- **Release:** after the PostgreSQL side publishes its renamed file with a new hash and that file is compared once here.

### A12-PG final comparison, 15 December 2026: AGREED
PostgreSQL's `A12-PG-renamed.json` (commit `83399cb`) has the announced hash
`606929aae0d97b86ba2c38a19f8328e1aa9d40f306f1338f96be7f7fada1f56a`. It equals the earlier `A12-PG.json` (`afac786b…`) with only
the 84 `search_s` keys renamed. Against `A12_PG_independent_renamed.json` (`b5b002da…3b31`):
- **14,887 numbers and 1,958 other values equal, no difference** (largest relative difference 3.4e-16).
- **The two search-time fields** hold different quantities by decision. Each was recomputed from the other side's
  per-batch values: `search_p50_mean_s` 84/84, `search_mean_s` 84/84.
- Layout mapped as recorded above: cap key `1` / `1.0`, batch 0 in this side's `composite_s` (no counterpart to compare),
  and the wording of `study`, `label`, `caveats` and `unknown` (read, consistent).
- **A12-PG can be released, as a descriptive result.** With it all three requests of 15 December are closed.

## A9-PG (2026-12-16): own output, before opening the PostgreSQL one
- **Request:** input list `a9-inputs.json` `158bcf143d1f38dc9a28e2f3252e413e4dcbf1bc46c74fd50d74361c092d1539` (375 runs, 63
  series, 120 comparisons), window plan `windows-v5.json` `a5633442…6eed`, rules at PostgreSQL commit `129d6b4`
  (`ANALYSIS_NOTE_2026-12-15.md`, unchanged since `3fe9297`; `A9_ANALYSIS_2026-12-16.md`). Both hashes verified.
- **Code:** `t43_primary.py` `62a6f93e…`, committed on 15 December (`533df7154`) before any output existed; unchanged.
  76 of 76 tests pass.
- **Run:** once, 16 December 12:17-13:12 CET, 10,000 resamples, seed 20261204. Raw rows were streamed over ssh, hashed
  against each archive's SHA256SUMS and reduced in memory; no raw file was stored locally and no job was submitted.
- **Admission:** all 375 archives passed (checksums, gates, hits re-derived from the oracle, every batch and query
  exactly once, live sets equal between arms). No correction, no exclusion.
- **Output:** `outputs-20261216/A9_PG_independent.json`
  `8439974e9347bfa6e10b93f4b1decec61a31bacc010fec42135fb5fb3ccadc3e`.
- **Not opened:** the PostgreSQL A9 output, `pg_primary_analysis.py`, `pg_primary_inputs.py`, `pg_delete_analysis.py` and their tests.
- No A9-PG result is stated until the two outputs are compared.

### A9-PG comparison, 16 December 2026: AGREED
PostgreSQL output `a9.json` `2386125da4e77b905fa828238274f18b2d9efb8932364c53600b9beabf0fa1a2` (job 26552772). Its hash was
committed at 14:12 CET (`4c4bd50`), after this side's at 13:13 (`ee7e09790`); the file was opened here only after the
release commit `32c1e68`. Both files hash to their committed values.
- **17,725 numbers agree** (largest relative difference 4.85e-15), and 2,697 other values and **all 120 decisions** are
  identical. This is a separate run of `compare_json.py` here, not a copy of the PostgreSQL record; the counts match it.
- **Layout mapped, no value changed:** `baseline` nested under `"0"` here (63); batches missing in one arm listed with null
  here (24); batch 0 in their `unattained_batches` (3 series); wording of the descriptive decision (4). Their per-batch index
  work (3,964) equals the `per_arm` values, and `decision_before_bound_rule` equals the final decision except in the four
  descriptive rows.
- **One difference their list omits:** `index_only` also carries `batches`, `decision` and the two upper-bound lists
  there (4 fields in 100 rows). They repeat the row's own batches and bounds, and the decision is always descriptive.
- **Results document** `docs/research/task43/A9_PG_RESULTS.md` (`32c1e68`): all 390 printed numbers, the decisions and the
  upper-bound marks (†) match this side's output.
- **Empty S-LMI/4 replies** (published only here, so not cross-checked): 341 measured queries in 8 of 10 series, all at 1, 2 or
  4 probes. S-LMI/4 reaches 0.90 at 8 probes or more in every batch, and at 16 or more in those 8 series, so they enter no reported work or latency.
- **A9-PG is released.**

## W3-W5 PostgreSQL (2026-12-17): own output, before opening the PostgreSQL one
- **Request:** input list `w3-w5-inputs.json` `ef9f35c080f8ceb9479925f6a75464abaab02637825d8f49637b3123da7d2f58` (226 runs, 40
  series, 56 comparisons, 21 replication rows), rules as frozen at PostgreSQL commit `68b421c`
  (`W3_W5_ANALYSIS_2026-12-16.md`). Hash verified. PostgreSQL output announced with hash `3817608b…a03a` (their `2b5eab1`).
- **Code:** `t43_primary.py` `62a6f93e…`, committed on 15 December (`533df7154`), unchanged. 76 of 76 tests pass.
- **Run:** once, 17 December 01:19-01:45 CET, 10,000 resamples, seed 20261204. Rows streamed over ssh, hashed against each
  archive's SHA256SUMS and reduced in memory; no raw file stored locally, no job submitted.
- **Admission:** all 226 archives passed. No correction, no exclusion.
- **Output:** `outputs-20261217/W3_W5_PG_independent.json`
  `651a7601cfb2ac7ccd0d11f2d02ced11ec53842f24a2f845342f4c86ec808ba8`.
- **Not opened:** the PostgreSQL W3-W5 output, `pg_primary_analysis.py`, `pg_primary_inputs.py`, `pg_delete_analysis.py` and their tests.
- No W3-W5 result is stated until the two outputs are compared.

### W3-W5 comparison, 17 December 2026: AGREED
PostgreSQL output `w3-w5.json` `3817608ba1a66985eb79d085796987f3bf1c0ae778688816078f1c051a16c03a` (job 26570671), equal to the hash
in their `2b5eab1`. Opened here only after this side's output was committed (`e16e28ba3`, 01:46 CET).
- **9,338 numbers agree** (largest relative difference 2.80e-15), with 1,526 other values, **all 56 decisions** (42 confirmatory,
  14 descriptive) and all 21 replication rows identical. One run, no correction.
- **Layout mapped, no value changed:** `baseline` nested under `"0"` here (10); `empty_replies` published only here (40).
- **Fields only in theirs:** `index_only` per-batch values (1,280, equal to this side's `per_arm`), batches and bound lists (equal to
  the row's own), the label "descriptive"; `decision_before_bound_rule` in the 42 W3 rows, equal to the decision in each.
- **Replication on W3:** 15 of 21 comparisons give the same decidable decision with both seeds. The six that do not: mq against
  E1; mq against IVFFlat, work and latency; ids against IVFFlat, latency; ood against E1; ood against S-LMI, work.
- **HNSW upper bounds:** HNSW already reaches 0.90 at its smallest setting in all 20 batches of W4 and W5, in 15 and 20 batches of
  W3 ids, and in 2 and 3 of W3 mq. Those HNSW ratios may be too small.
- **Empty replies** (counts published only here, so not cross-checked): 18 S-LMI in W3, 50 S-LMI and 18 IVFFlat in W4 and W5, all at
  1 probe. Where they occur, 0.90 is first reached at 32 probes or more, so they enter no reported work or latency.
- **Releasable.** Release and the results document are the PostgreSQL side's.

## Page-reuse check, PostgreSQL metric follow-up parts B1 and B2 (2026-12-17): analyzer, before its first run
- **Code:** `t43_reuse.py`, `test_t43_reuse.py` (10 tests pass).
- **Written from** the PostgreSQL branch `engineering/metrics-leak-20261216` at `92ffc2d`: `PROTOCOL_2026-12-16.md`, `ANALYSIS_B_2026-12-17.md`,
  `REUSE_FAILURE_2026-12-16.md`, `JOBS_2026-12-16.md`, and the collection drivers `pg_metrics.py` and `pg_metrics_mpg.py`. File schemas were
  listed from one archive of each kind as field names and types, without values.
- **Not opened:** `pg_reuse_analysis.py`, its test, its job script, its output and log.
- **Readings where the note leaves room** are listed at the top of the script.

| File | sha256 |
|---|---|
| `t43_reuse.py` | `61bde0cff906f172982ff0d4ca43a686533a8002408da7760ae145409c7981a6` |
| `test_t43_reuse.py` | `78aef176636bed8dbd0e1320eefae5d1e483f3a16885667bd0c94eaa646f91a3` |

**Correction, same day, before any result.** The first run (11:27 CET) stopped at the first archive's option check, with no output.
The check wrongly took every `recycle_*` option as part of page reuse; `recycle_postings` is on in both settings. It now tests the three options
the protocol names and requires all other index options to be equal in both settings. No estimator, threshold or other check changed.

| File | sha256 |
|---|---|
| `t43_reuse.py` | `5a3d5f012b0024556f2caf620f4508527493f0d89be99c2143cc8ad857ef0446` |
| `test_t43_reuse.py` | `83a14253ed7c1420dbdfe5eb7ac0315f6526868deb7c4a82ab1c18a2619592b7` |

**Second correction, same day, before any result.** The second run (11:28 CET) passed every B1 archive check and stopped in B2, again with no
output: the check of the driver's own summary assumed p50 = s[500], while the driver records the averaged median (`run_memory_eval.py`).
Only that check changed. The reported p50 is still s[500], as the note says.

| File | sha256 |
|---|---|
| `t43_reuse.py` | `6713da5dc14d42b5ca56ec84381cbac96ca1c4de98849175411895b4d678b028` |
| `test_t43_reuse.py` | `ff51fbc8515f6da2b8ba59bc3318000dcf7bd5439759b0d7a0acb1956ce30e3a` |

**Run:** third start, 17 December 11:29 CET, complete. Input list `8670c4ad…e0a4` verified; all 14 archives passed. Output
`outputs-20261217/REUSE_PG_independent.json` `825dd918ec0521d7a11bb11594b42406a9a99402962815cf840342fc48122829`, committed before the PostgreSQL output (`a6dbb50e…17b0`) was
opened. Separately checked: F recomputed from both snapshot archives' file sizes without `pg_wal` equals the list, and all six cap runs
restored those snapshots.

### Page-reuse comparison, 17 December 2026: AGREED
PostgreSQL `reuse.json` `a6dbb50e67e4b39a15846d82129fc305e31c1a2b1756d56699dc0cef683c17b0` (job 26572388), opened after this side's output was
committed (`10666224d`). `compare_reuse.py` maps both layouts: **1,138 numbers agree** (largest relative difference 2.9e-16), with 6 other values
including all four decisions. Nothing is left unmatched. Only in theirs: hosts, processors, page totals, vacuum counts, `same_publications`.
Only here: equality of answers as sets, the positions of differing models, the released values beside B2.
- **To disclose with B1, DLI-best W2:** the two orders differ more than the interval suggests: 0.943 with page reuse second and 1.015 with it
  first. The pooled 0.978 [0.977, 0.979] passes the rule as frozen, but the interval resamples queries only, not order or machine.
- **To disclose with B2:** recall and scored work equal the released runs, so new models are not a cause of difference. At f = 1/4 the warm p50
  is about 2.3 times the released value (E1 174 against 72 ms, DLI-best 116 against 51 ms). The cap is `B + f*F`, and F shrank by about
  a quarter, so the same f now means a smaller cap (1,418 against 1,759 MiB; 1,552 against 1,901). Both runs need about 1.8 GB of reads
  when the cap does not bind. It is a tighter cap, not evidence that page reuse slows searches.
- **Releasable** by the PostgreSQL side.

### W3-W5 results document checked, 17 December 2026
PostgreSQL `W3_W5_PG_RESULTS.md` (`8ab1364`): 249 printed values, decisions, replication marks and dagger marks match this side's output; the eight
Qdrant values and decisions match `derived/primary_W3W4W5.json` and `primary_W3r_W4.json`. One rounding slip in the summary (also in
`CROSS_ENGINE_SYNTHESIS.md`): "by 7-33%" should be 7-32%, as the smallest ratio is 0.67542.

## A14.3 PostgreSQL, distributed CLI (2026-12-17): own output, before opening the PostgreSQL one
- **Input list** `a14.3-inputs.json` `6c49194f2f02195d52533c4e40e346ddd3f3332bd1680aefebf43673cdca9b94` (71 runs), rules as frozen at PostgreSQL commit
  `53d7f9f` (`A14_3_ANALYSIS_2026-12-17.md`). Hash verified.
- **Code:** `t43_primary.py` `62a6f93e…`, unchanged since 15 December.
- **Run:** once, 17 December 11:25-11:32 CET, 10,000 resamples, seed 20261204. All 71 archives passed; no correction, no exclusion.
- **Output:** `outputs-20261217/A14_3_PG_independent.json` `a1b763430aa89bff9e9a82ee9873dd5694c4a777c322d1eb6be25ca108a12d3b`.
- **Not opened:** the PostgreSQL A14.3 output, its analyzer sources and tests.

### A14.3 first comparison, 17 December 2026: work agrees, four latency rows do not; error on this side
PostgreSQL `a14.3.json` `396e6a496d6d7b6bc65fed08021cb6bf74d1d66f432a4789642640276b057a3e` (hash from their `0e3f95b`), opened after this side's
output was committed (`c8d3b89c1`).
- **Agree:** every work value, all 16 decisions, and the latency rows against HNSW.
- **Differ:** the four latency ratios with S = 1 as denominator (CLI and C-CLI at S = 2 and 4) and the 40 per-batch S = 1 latencies behind them. The
  decisions are the same on both sides ("better").
- **Cause.** The frozen note (`ANALYSIS_NOTE_2026-12-15.md`, `3fe9297`, before any A14.3 result) says "A14.3: client time". This analyzer
  took the client time only for S > 1 and the server time at S = 1, as in the single-server studies. **The PostgreSQL output follows the note.**
- **Correction:** `t43_primary.py` uses the client time at every S, for A14.3 only; W3-W5 and A9 keep the server time, so their agreed outputs
  are not affected. One test added (87 pass). No estimator, rule or gate changed.
- **Disclosure:** the correction was made after the PostgreSQL values had been seen, and a diagnostic run in memory had shown that this one
  change removes every difference. The first output `a1b76343…2d3b` is kept as `A14_3_PG_independent_first.json`.

| File | sha256 |
|---|---|
| `t43_primary.py` | `10f1d00e3d150e39d384b6150332e2a509c146134d1277a1557efeaa2ef30fcc` |
| `test_t43_primary.py` | `933bbd24f1d7d12dda233f17bca7c137e84696551e8015ae0a4a1f65b2f76977` |

### A14.3 final comparison, 17 December 2026: AGREED after one correction on this side
- **Corrected run:** once, 11:40-11:47 CET. Output `outputs-20261217/A14_3_PG_independent.json`
  `6bfda366325ea3f19a9dd332083b2b21196f89bb8de0dfa691cf52f8923a4de8`. Against the first output only latency values with S = 1 changed.
- **2,338 numbers agree** with PostgreSQL's `a14.3.json` (`396e6a49…`), largest relative difference 5.9e-16, with 314 other values and **all 16
  decisions**.
- **Fields on one side only:** `index_only` per-batch values and bounds (320 values, equal to `per_arm`), `decision_before_bound_rule` (equal to the
  decision in all 16 rows); here the empty `fixed_work`, `replication` and `empty_replies`.
- **HNSW upper bounds:** HNSW reaches 0.90 at its smallest setting in all 20 batches at S = 2 and S = 4, so the ratios against HNSW may be too small.
- **Releasable.** State with it that the second analyzer's first output differed in four latency ratios and was corrected after comparison.

### A14.3-PG and page-reuse results documents checked, 17 December 2026
PostgreSQL `7b3cba9`: `A14_3_PG_RESULTS.md` (124 checks, including the Qdrant columns against `RESULTS_A14_3_DISTRIBUTED_CLI.md`) and
`PAGE_REUSE_RESULTS.md` (100 checks). Every printed table value, decision and dagger mark matches this side's outputs. All requested disclosures are there.
The PostgreSQL side's own repeat of both comparisons was still open when its documents were released.

## AG News and Llama on PostgreSQL (2026-12-18): own output, before opening the PostgreSQL one
- **Input list** `metrics-inputs.json` `41b126382d0be319b4b12d0bcd08f60e22df16489dcc5ec87706450e86247013` (46 runs), `windows.json` `c4194483…6b77`
  (the 46 windows plus 8 page-reuse jobs, not used here). Both hashes verified. Rules: `metrics/PROTOCOL_2026-12-16.md` part A and
  `metrics/ANALYSIS_A_2026-12-17.md` (PostgreSQL branch `engineering/metrics-leak-20261216`, `c1b7a27`).
- **Code:** `t43_primary.py` `326c563c677e4e0afc4e555c20a6d96afac165f6e82863d7d7503b5a11b34719`, committed before the run (`c7ba1636c`); 90 tests pass.
  Estimators and decision rules unchanged.
- **Run:** once, 18 December 16:30-16:36 CET, 10,000 resamples, seed 20261204. All 46 archives passed; no correction, no exclusion.
- **Output:** `outputs-20261218/METRICS_PG_independent.json` `f785e813bd02e68faefae22722e9d187524bb3d6d852ba8cbe3505495a6e2562`.
- **Not opened:** the PostgreSQL output, `tools/pg_metrics_analysis.py` and its test.
- **Limit:** hits are recomputed from the recorded tie sets; the tie width itself was not recomputed from the vectors here.

### AG News and Llama comparison, 18 December 2026: AGREED
PostgreSQL `metrics.json` `315eb575334298374a8a417c28f96ca446373c8790c34b51ccc27813df2ad53c` (job 26587853), opened after this side's output was
committed (`0a1ce414c`). `compare_metrics.py`: **3,156 numbers agree** (largest relative difference 4.7e-16) and **all 20 decisions**.
- **Two listed differences, no estimate affected:** for Llama HNSW their `unattained_batches` includes batch 0, this side lists batches 1-20 only.
  Both record batch 0 as unattained in the baseline.
- **One side only:** theirs has index-only bounds, decisions and per-batch values (the per-batch values equal `per_arm` here) and
  `decision_before_bound_rule`; here the empty-reply counts, tie-set check and unavailable list.
- **Tie sets:** the recorded sets are the same in all four arms for all 84,000 (dataset, workload, batch, query) combinations.
- **To disclose, Llama HNSW:** it never reaches 0.90, so there is no ratio. At ef 1,000, the largest setting, mean recall is 0.57-0.69 on W2 and
  falls from 0.55 to 0.38 over batches 1-20 on W1.
- **To disclose, Llama DLI:** at recall 0.90 DLI-best scores about 232,000 of 256,921 live rows at W1 batch 20 (E1 240,000, S-LMI/4 94,000) and
  17,700 of 25,692 at W2 batch 20. These are near-scans. On W2 the E1 and DLI-best work is identical, so R is exactly 1.
- **To disclose, AG News HNSW:** its smallest setting reaches 0.90 in all 20 batches, so the true ratios are larger than shown.
- **To disclose, S-LMI/4 on Llama W2:** 3 empty replies (batch 8, 1 probe), counted as recall 0 under the existing rule.
- **Releasable** by the PostgreSQL side.

### AG News and Llama results document checked, 19 December 2026
PostgreSQL `METRICS_PG_RESULTS.md` (`bce1e07`): 130 checks of its tables (ratios, intervals, decisions, dagger marks, per-arm means, the Qdrant column), 0 errors.
The statements on upper bounds, index-only work, Llama recall and scan shares match too. All requested disclosures are there. The PostgreSQL side's own repeat
of the comparison was still open.
