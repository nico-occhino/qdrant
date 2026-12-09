# Status for the supervisor meeting (as of 2026-12-08)

Thesis: *Integration and Evaluation of Learned Indexes in Vector Database Systems*. Submission 2027-03-10; results
freeze about 2027-01-10. Every result below is released only after two independent analyzers agree (1e-9 relative,
identical decisions); every study was preregistered before its data ([PREREGISTRATION](dli/final_benchmark/PREREGISTRATION.md)).
Numbers are in the linked documents, not repeated here.

## 1. Done and released (Qdrant)
| Study | Question | Document |
|---|---|---|
| Primary (W1–W5, two seeds) | Is DLI-best cheaper than its predecessor E1, and how does it compare with S-LMI, IVF and HNSW, under inserts, deletes and shift? | [RESULTS_PRIMARY](dli/final_benchmark/results/RESULTS_PRIMARY.md) |
| A8 | CLI and C-CLI (collection-level learned index) against the same arms | [RESULTS_A8_CLI](dli/final_benchmark/results/RESULTS_A8_CLI.md) |
| A9 | Do the directions hold on other datasets? | [RESULTS_A9_CROSS_DATASET](dli/final_benchmark/results/RESULTS_A9_CROSS_DATASET.md) |
| A10.1 / A10.2 / A10.3 | Filtering; memory budgets (on-disk vectors); multi-node cluster (S = 1, 2, 4) | [FILTERING](dli/final_benchmark/results/RESULTS_A10_FILTERING.md), [MEMORY](dli/final_benchmark/results/RESULTS_A10_MEMORY.md), [DISTRIBUTED](dli/final_benchmark/results/RESULTS_A10_DISTRIBUTED.md) |
| A11 | Latency on the production search path | [RESULTS_A11_LATENCY](dli/final_benchmark/results/RESULTS_A11_LATENCY.md) |
| A12 | Secondary measures (maintenance cost, break-even query frequency) | [RESULTS_A12_SECONDARIES](dli/final_benchmark/results/RESULTS_A12_SECONDARIES.md) |
| A14.1 / A14.2 / A14.4 | The CLI arms in A12, memory budgets and filtering | [A14_1](dli/final_benchmark/results/RESULTS_A14_1_A12_CLI.md), [A14_2](dli/final_benchmark/results/RESULTS_A14_2_MEMORY_CLI.md), [A14_4](dli/final_benchmark/results/RESULTS_A14_4_FILTERING_CLI.md) |
| A15 / A16 | Crash injection (every trial passed); snapshots, restore and shard transfer (two defects found and fixed) | [INTEGRATION_STATUS](INTEGRATION_STATUS.md), [A16](dli/final_benchmark/results/RESULTS_A16_SNAPSHOTS_TRANSFER.md) |

Comparison with the earlier FI MU theses: [COMPARISON_WITH_PRIOR_THESES](dli/final_benchmark/results/COMPARISON_WITH_PRIOR_THESES.md).
What the thesis may claim, claim by claim: [EVIDENCE_INDEX](EVIDENCE_INDEX.md).

## 2. Running (Qdrant)
- **A14.3, the CLI arms on the multi-node cluster.** Every run has measured except one resumed part (job 26394660,
  queued). Seven runs were hit by a MetaCentrum DNS outage and a walltime cut on 7 Dec; their data was recovered under
  a dated note written before the analysis (A14.6). Then: analysis, independent check, results document.
- **A13, scale at 100M** (the SISAP 2024 LAION 100M corpus, now readable through the CODA group's folder; thank you
  for the access). Data verified, plan and gold built, parity gates passed. Six selection pilots are queued (one per
  arm: DLI-best, E1, HNSW, IVF rebuilt every 5 batches, CLI, C-CLI). Then a dated grid note, then the ingest and
  evaluation windows (≤ 24 h each; IVF up to 60 h). The analysis code is written and tested before any data.
- **Update, 9 December:** A14.3's analysis is complete and waits for the independent check. A13 now uses the bucket
  sizes the earlier theses used at 100M (10,000 points per bucket for the DLI, 10,240 for the CLI; amendment A13.11),
  because the 1M sizes would have made the CLI insert cost explode; the CLI write path was made 12–20× faster with
  bit-identical results, and every gate has passed so far.
- **Stop rule:** if A13's test runs cannot finish by the freeze, A13 is reported as not completed and the 1M results
  stand.

## 3. PostgreSQL side
- As the second analyzer it has independently confirmed Qdrant's released analyses (e.g. A10.3 and A11).
- **F-PG (the PostgreSQL main benchmark):** wave 1 is mostly done. Some 24 h windows were cut at the walltime and 9
  windows stopped at a delete-cleanup gate (fixed with one extra VACUUM, resumed from where they stopped). The
  remainder was re-planned (363 jobs, about 4,230 node-hours), expected to finish 13–18 Dec.
- **M-PG (memory)** running; **D-PG (multi-node)** rerun queued, gate 2026-12-20; page-leak re-measurement queued.
- **Task 4.3** (does the result hold across engines): answered on Qdrant (A10.3); the PostgreSQL answer follows D-PG.

## 4. Questions for the supervisor
1. A13 at 100M uses 16 CPUs and 192 GB per job and many windows. Is that use of the group's MetaCentrum share
   acceptable through December? A fallback at 10M is preregistered (A13.8) if not.
2. Scope check: Phase 3 (dynamic learned index in Qdrant), the CLI, the PostgreSQL integration and the original
   contribution. Is anything here expected that is missing, or anything that could be cut to protect the deadline?
3. The thesis text: which chapters should be sent first for review, and when?

## 5. Timeline
| Date | Milestone |
|---|---|
| ~9–10 Dec | A14.3 analysis and independent check |
| 13–18 Dec | F-PG complete (PostgreSQL) |
| 20 Dec | D-PG gate (PostgreSQL) |
| December | A13 pilots → grid note → windows |
| ~10 Jan 2027 | Results freeze |
| 10 Mar 2027 | Submission |
