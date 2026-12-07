# A14.4 filtering for the CLI arms, results (Qdrant): Family F-CLI

**Status: COMPLETE (2026-12-07), exploratory.** Analysis agreed by two independent analyzers (A9.6d): the PostgreSQL
side's analyzer reproduced all 22 comparisons, 1,078 values plus 88 upper-bound batch lists, to 3.1e-13 relative
(limit 1e-9), with identical decisions (`../crosschecks/A14_CROSS_CHECK_REQUEST.md`; PostgreSQL repository
`docs/research/a14_independent/README.md`).
- **Protocol.** [PREREGISTRATION.md](../PREREGISTRATION.md) §A14 and A14.4 (frozen 2026-12-06, before any A14 data), with
  A10.1's design: test panels only, filtered G1 gold, W@0.90 (first crossing), R(X, Y) = mean_t W_X / mean_t W_Y over
  the batches t ≥ 1 where both arms reach 0.90, batch-stratified paired query bootstrap (10,000 resamples), one seed.
- **What is compared.** R(arm, DLI-best) on work (vectors scored), arm ∈ {CLI (MLP routing), C-CLI (centroid
  routing)}, at the 11 (workload, selectivity) cells of A10.1: W1 at s ∈ {1, 0.3, 0.1, 0.03, 0.01, 0.003}, W2 at the
  same without 0.003. s = 1 is the unfiltered control. The DLI-best values are A10.1's runs.
- **Family F-CLI is exploratory** (size 22): the §5.2 rule with A2 decides (*better* if the 95% CI upper bound is
  < 0.95, *worse* if the lower bound is > 1.05, *equivalent* inside [0.95, 1.05], otherwise *inconclusive*; under the
  upper-bound rule a decision that the bound could change is *not decidable (upper bound)*). There is no latency family:
  latency is from the in-process harness, as in A10.1.

## 0. Engineering, jobs, gates and analysis
- **The filtered CLI route** (A14.4). Before A14, a filtered CLI query fell through to exact search. The route added
  for A14 follows the DLI filtered-route contract of A10.1: buckets in the router's order, members tested through the
  payload index before scoring, widening while fewer than k_eff matches are found and the budget is not spent, and
  the static-LMI break-even rule choosing between the exact and routed plans. Its local test equals exact filtered
  search at full width (`lib/segment/tests/cli_filtered.rs`).
- **Runs.** 34 jobs (26336633–68), CLI and C-CLI on W1 and W2. The W1 runs are split into query ranges 0:500 and
  500:1000 to fit 24 h. Frozen input list [`../a10/a14_4_inputs.json`](../a10/a14_4_inputs.json).
- **Gates.** Every run was re-gated in the analysis job (admission): **34 of 34 pass** (A10.8 monotone work, filtered
  known answer 1.0 at the exhaustive budget, k_eff consistent with the plan, completeness).
- **Analysis.** `../a10/a14_4_analyze.py` at `97218572c` (estimator `../analyze_final.py`, unchanged), MetaCentrum job
  26364106. Output [`../derived/a14_4.json`](../derived/a14_4.json), sha256 `8d06460a…1d90`.

## 1. Results
Decisions: **better 12, equivalent 3, inconclusive 1, not decidable (upper bound) 6**. Every comparison has 20 batches
where both arms reach 0.90.

| Workload | s | CLI: R [95% CI] | CLI | C-CLI: R [95% CI] | C-CLI |
|---|---|---|---|---|---|
| W1 | 1 (control) | 0.723 [0.709, 0.739] | better | 0.290 [0.286, 0.295] | better |
| W1 | 0.3 | 0.792 [0.779, 0.806] | better | 0.323 [0.319, 0.328] | better |
| W1 | 0.1 | 0.563 [0.540, 0.585] | better | 0.237 [0.228, 0.245] | better |
| W1 | 0.03 | 1.047 [1.038, 1.056] | inconclusive | 0.430 [0.413, 0.445] | better |
| W1 | 0.01 | 1.020 [1.018, 1.021] | not decidable (upper bound) | 0.982 [0.980, 0.983] | not decidable (upper bound) |
| W1 | 0.003 | 1.098 [1.097, 1.100] | not decidable (upper bound) | 1.098 [1.097, 1.099] | not decidable (upper bound) |
| W2 | 1 (control) | 0.781 [0.770, 0.793] | better | 0.468 [0.461, 0.474] | better |
| W2 | 0.3 | 0.799 [0.789, 0.808] | better | 0.508 [0.503, 0.516] | better |
| W2 | 0.1 | 0.970 [0.958, 0.981] | equivalent | 0.372 [0.349, 0.392] | better |
| W2 | 0.03 | 0.997 [0.996, 0.998] | equivalent | 0.968 [0.967, 0.969] | equivalent |
| W2 | 0.01 | 1.035 [1.034, 1.037] | not decidable (upper bound) | 1.035 [1.034, 1.037] | not decidable (upper bound) |

- **The six not-decidable cells.** At s = 0.01 and 0.003, one or both arms already reach 0.90 at their cheapest grid
  point in some batches, so their W is an upper bound (A2). Before the bound rule the decisions were *equivalent* at
  s = 0.01 (all four cells) and *worse* at W1 s = 0.003 (both arms). The upper-bound batches (CLI-type arm, DLI-best):
  W1 s = 0.01: 6 and 2; W1 s = 0.003: 20 and 10; W2 s = 0.01: 20 and 16.

## 2. What it shows
- **C-CLI keeps its advantage under filters down to s = 0.03:** 0.24–0.51× DLI-best's work on W1 and W2 at
  s ≥ 0.1, and 0.43× on W1 at s = 0.03. On W2 at s = 0.03 it is equivalent (0.968).
- **CLI's advantage is smaller and disappears sooner:** 0.56–0.80× at s ≥ 0.3 (W1 and W2) and at W1 s = 0.1;
  equivalent on W2 at s = 0.1 and 0.03; inconclusive on W1 at s = 0.03 (1.047).
- **At the smallest selectivities the arms are close.** At s = 0.01 and 0.003 the CLI arms' work is within 2–10% of
  DLI-best's (R between 0.982 and 1.098), and the upper-bound rule leaves every such cell undecided. Why the work
  converges there is not measured.
- **Consistent with A8 and A10.1.** Unfiltered (s = 1), both CLI arms need less work than DLI-best (A8), and C-CLI
  less than CLI. Under filters, DLI-best's own edge over E1 holds down to s = 0.1 (A10.1); here the CLI arms' edge
  over DLI-best narrows over the same range.

## 3. What it does not claim
- One corpus (SISAP23 LAION 1M), one seed, one filter family independent of the vectors (A10.0), the W1 and W2
  workloads.
- Exploratory: a family without a confirmatory claim (A14.4).
- Work only; no latency comparison (in-process harness).
- HNSW is not in this family; for HNSW under filters see A10.1.
