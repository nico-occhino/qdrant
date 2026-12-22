# Dated note, 2026-12-22: rerun of DLI-best latency in A11 and A10.3 with top-k results

**Status: DRAFT, written before any rerun data.** To be adopted into `PREREGISTRATION.md` by its owner.

## Why
- A11 and A10.3 ran DLI-best with `materialize_topk: false`. The search then builds a full hit for every scored
  vector. The primary, A10.2 and the DLI timings of A13 build hits only for the 30 results asked for.
- The project's own 10M study (`search_optimization/07_RELEASE_RESULTS.md`) measured 130-138 ms against 25 ms for
  this setting, with the same answers and the same work.
- Found by an audit on 2026-12-22, **after** the A11 and A10.3 results were released and read. This is a correction of
  a configuration error, not a new choice of the best setting.

## What is rerun
| Study | Runs (DLI-best only) | Jobs |
|---|---|---:|
| A11 | W1 in query ranges 0:334, 334:667, 667:1000; W2 whole panel | 4 |
| A10.3 | S = 1 in eight parts of 125 queries; S = 2 and S = 4 in four parts of 250 | 16 |

Same plans, seed (20261201), panels, budgets, driver and gates. The only change to the measured system is
`materialize_topk: true`. Base commit `42999be7a` for both studies.

## Rules, fixed now
1. **Latency.** The rerun replaces DLI-best's latency in A11, A10.3 and what is derived from it (A14.1's
   production-path costs, the A14.3 reference row). The grid point is chosen by the rerun's own full-panel recall. The
   estimator, seed, resamples and decision rules do not change.
2. **Work and recall.** The released values stand. The share of (batch, query, budget) rows equal to the original runs
   is reported, as is the rerun's W@0.90. If mean W@0.90 differs from the original by more than 1%, the cause is
   investigated before release.
3. **Both versions stay visible.** The superseded latency is kept, labelled with its setting.
4. **Hosts.** A10.3 stays on AMD EPYC 7543, like its HNSW runs; otherwise the latency rows are descriptive. A11 stays
   descriptive and lists each part's CPU model.
5. **Failures** are reported before anything is resubmitted. Two-analyzer agreement applies before release.

## Local diagnostic (not a result)
One process, one collection state per batch, timed with the setting off, on, and off again. It uses its own plan
(990,000 rows, seed 20261222, 100 queries), not a benchmark plan. The cause is accepted if, at every evaluated batch,
recall and work are equal in all three passes and "on" is faster than both "off" passes.
