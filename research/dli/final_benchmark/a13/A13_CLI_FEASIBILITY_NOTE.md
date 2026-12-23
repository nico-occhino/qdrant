# A13: the CLI arms do not fit the job windows (draft note for the author, 2026-12-08)

**Status: decided 2026-12-09 — A13.11 (b_max 10,240 for CLI and C-CLI, b = 10,000 for E1 and DLI-best).** Kept as the measured evidence. Original status line: DRAFT, not a protocol change. Written before any A13 CLI or C-CLI row exists (their pilots never started).
Nothing in PREREGISTRATION.md changes until the author decides; the decision is then recorded there as a dated note.

## What was found
Measured on A11's 1M W1 runs (job 26270267 CLI, 26270272 C-CLI, first query part), on the **same CPU model as the A13
pilots** (AMD EPYC 9554), from each run's `batches.jsonl` (writes seconds per 45,000 inserted points):

| Batch | Live | Buckets (C-CLI / CLI) | C-CLI ms per insert | CLI ms per insert |
|---:|---:|---:|---:|---:|
| 1 | 145,000 | 517 / 519 | 1.01 | 0.31 |
| 5 | 325,000 | 1,118 / 1,097 | 1.87 | 0.40 |
| 10 | 550,000 | 1,870 / 1,896 | 2.96 | 0.40 |
| 15 | 775,000 | 2,664 / 2,688 | 4.35 | 0.59 |
| 20 | 1,000,000 | 3,409 / 3,436 | 5.58 | 0.66 |

- The cost of one insert grows **linearly with the number of buckets**: a least-squares line gives
  C-CLI ≈ 0.11 ms + 1.59 µs per bucket, CLI ≈ 0.24 ms + 0.12 µs per bucket. Each insert is routed over every bucket
  (centroid scores for C-CLI, the MLP's output layer for CLI), one point at a time (the harness inserts one point per
  update for reproducible offsets).
- At b_max = 500 the bucket count grows with the data (about one bucket per 290 live points at 1M), so the total
  write time grows with the **square** of the corpus size.

## Projection (writes only; maintenance and evaluation come on top)

| Corpus | C-CLI | CLI |
|---|---:|---:|
| 10M | ~76 h | ~6 h |
| A13 pilot, batches 0–5 (32.5M) | ~800 h | ~62 h |
| A13, 100M | ~7,500 h | ~580 h |

These are extrapolations of a fitted line (from 3,400 buckets to about 340,000), not measurements; the order of
magnitude is the point. Maintenance also grew with size at 1M (C-CLI 30 → 219 s per batch).

## Consequence
Neither CLI arm can complete A13 by the results freeze (about 10 January 2027), in 24 h windows or otherwise. Even the
pilot cannot reach batch 5 within one 24 h job. The pilots 26394580 (CLI) and 26394581 (C-CLI) were put on hold while
queued (author, 2026-12-08); they never started.

## Options for the author
1. **Drop CLI and C-CLI from A13** (reverting A13.10's addition), stated as a limit with this measurement. Family
   CLI-100M is reported "not run (infeasible: insert cost grows with the bucket count, measured)". A13's other families
   are unchanged. *Recommended:* it costs nothing and the reason is itself a finding about the CLI design at scale.
2. **CLI at 10M only** (C-CLI not run): about 6 h of writes plus maintenance, in one or two windows, on the A13.8
   10M plan. It answers "does the CLI direction hold at 10×" for the MLP-routed arm only. Needs a dated amendment
   with its own family and a 10M plan job.
3. **Engineering first:** route inserts in batches (matrix–matrix, all threads) while applying them one by one, so
   offsets stay reproducible. This might give 20–50×, which is still not enough for C-CLI at 100M, and it changes the
   harness after A13.10 was frozen (needs a parity gate). Not recommended before the freeze.

## Related check (not a problem now)
- **DLI-best and E1** add a 100,000-bucket level once the live set passes 50M (level capacity b·aⁱ with b = 5,000,
  a = 10). Its k-means trains on the 1M-point sample cap: about 25× the work of the 10,000-bucket level, which took
  1,337 s at 10M (16 CPUs, older CPU). Expect several hours for that one build, inside one window; the window plan must
  leave room for it. It will be sized from the pilots' measured build times.
- **HNSW** pilot (26394579): batch 0 (10M) ingested in 801 s, batch 1 in 349 s; on course to finish in about 2–3 h.

## Correction, 2026-12-09 02:05 CET (measured on the old-code CLI pilot 26394580, b_max 500, grogu4)
- The pilot ran to batch 1 and was deleted as decided. Batch 0 (build on 10M): 40,000 buckets built (2·n / b_max),
  **5,461 left after the first maintenance step** removed the empty ones: the MLP router assigned no point to about
  86% of its outputs, so buckets average about 1,800 points, not about 290. Batch 1 (to 14.5M, 5,993 buckets):
  writes 1,558 s for 4.5M inserts = **0.35 ms per insert**, maintenance 215 s.
- So the CLI (MLP) projection above (about 580 h at 100M) was too pessimistic: it assumed the bucket count grows as at
  1M (one per about 290 points). The C-CLI projection rests on centroid routing, which does not collapse this way; it
  is not re-measured here. The A13.11 decision follows the prior theses' 100M settings and does not depend on the CLI
  projection. The MLP collapse at 10M (86% empty outputs) is descriptive and worth reporting with CLI at scale.

## Correction, 2026-12-23: the section above is wrong (A13 E-25)
- The pilot's CLI index held 1,365,334 of the 10M points, one Qdrant segment. It built 2 x 1,365,334 / 500 = 5,461 buckets, about 250 points each. **No bucket was left empty: the router did not collapse.**
- The 0.35 ms per insert is not the cost of CLI inserts at 10M, since most points never reached the index. The first projection (about 580 h) is therefore not refuted by it.
