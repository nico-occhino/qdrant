# Final benchmark: index

Back to [research/README.md](../../README.md). The governing text is [PREREGISTRATION.md](PREREGISTRATION.md) (it stays
at this path: job scripts and Rust sources cite it). Every amendment is a dated section there, marked as written
before or after data.

## Layout
| Folder | Contents |
|---|---|
| `PREREGISTRATION.md` | Protocol §1–§13, amendments A1–A16, notes A13.6a–A13.11, A14.5, A14.6, correction C1 |
| [protocol/](protocol/) | The freeze record and the drafts that became A9 and A10 (kept as written) |
| [results/](results/) | Every released results document, the comparison with the prior theses, the C1 census; and one skeleton marked DRAFT (A13), which holds no values |
| [crosschecks/](crosschecks/) | Requests to the independent analyzer and their outcomes |
| `a9/`, `a10/`, `a13/` | Scripts, job scripts (`pbs/`), input lists, manifests and engineering notes of A9, A10–A12/A14/A16, A13 |
| `a15/`, `a16/` | Per-trial and per-run records of the crash-injection and snapshot/transfer tests |
| `derived/` | Small derived outputs behind the released numbers (each with its sha256 in the results document) |
| `pbs/` | The primary's job scripts |

## Results, in protocol order
| Study | Document | Protocol | Verification |
|---|---|---|---|
| Selection pilot, W1 | [results/RESULTS_SELECTION_W1.md](results/RESULTS_SELECTION_W1.md) | A3 | complete |
| Selection pilot, W2–W3 | [results/RESULTS_SELECTION_STAGE2.md](results/RESULTS_SELECTION_STAGE2.md) | A3–A4 | complete |
| Primary (5 workloads, 2 seeds, 5 arms) | [results/RESULTS_PRIMARY.md](results/RESULTS_PRIMARY.md) | §1–§13, A1–A7 | agreed via the C1 census |
| A8, CLI arms in the primary | [results/RESULTS_A8_CLI.md](results/RESULTS_A8_CLI.md) | A8 | agreed via the C1 census |
| A9, seven more datasets | [results/RESULTS_A9_CROSS_DATASET.md](results/RESULTS_A9_CROSS_DATASET.md) | A9 | two analyzers |
| A10.1, filter selectivity | [results/RESULTS_A10_FILTERING.md](results/RESULTS_A10_FILTERING.md) | A10.1 | two analyzers |
| A10.2, memory budget | [results/RESULTS_A10_MEMORY.md](results/RESULTS_A10_MEMORY.md) | A10.2 | cross-checked (descriptive) |
| A10.3, multi-node cluster | [results/RESULTS_A10_DISTRIBUTED.md](results/RESULTS_A10_DISTRIBUTED.md) | A10.3 | two analyzers; DLI-best latency being rerun (A17) |
| A11, production-path latency | [results/RESULTS_A11_LATENCY.md](results/RESULTS_A11_LATENCY.md) | A11 | two analyzers; DLI-best latency being rerun (A17) |
| A12, secondaries and amortized cost | [results/RESULTS_A12_SECONDARIES.md](results/RESULTS_A12_SECONDARIES.md) | A12 | two analyzers |
| A14.1, A12 for the CLI arms | [results/RESULTS_A14_1_A12_CLI.md](results/RESULTS_A14_1_A12_CLI.md) | A14.1 | two analyzers; DLI-best latency being rerun (A17) |
| A14.2, memory budget for the CLI arms | [results/RESULTS_A14_2_MEMORY_CLI.md](results/RESULTS_A14_2_MEMORY_CLI.md) | A14.2, A14.5 | two analyzers |
| A14.4, filtering for the CLI arms | [results/RESULTS_A14_4_FILTERING_CLI.md](results/RESULTS_A14_4_FILTERING_CLI.md) | A14.4 | two analyzers |
| A16, snapshots and shard transfer | [results/RESULTS_A16_SNAPSHOTS_TRANSFER.md](results/RESULTS_A16_SNAPSHOTS_TRANSFER.md) | A16 | engineering pass/fail |
| A15, crash injection | `../../INTEGRATION_STATUS.md` §6; records in `a15/` | A15 | engineering pass/fail |
| C1, the exact 0.90 rule | [results/C1_CENSUS_CHECK.md](results/C1_CENSUS_CHECK.md) | C1 | two analyzers |
| Against the prior theses | [results/COMPARISON_WITH_PRIOR_THESES.md](results/COMPARISON_WITH_PRIOR_THESES.md) | — | draft; numbers re-checked 7 Dec |

**Running (8 Dec):**
- **A14.3** (distributed CLI): **released 9 Dec** after the independent check agreed:
  [results/RESULTS_A14_3_DISTRIBUTED_CLI.md](results/RESULTS_A14_3_DISTRIBUTED_CLI.md).
- **A13** (100M), under **A13.11** (9 Dec: bucket size 10,000 for E1/DLI-best and b_max 10,240 for CLI/C-CLI, the prior
  theses' 100M settings): every A13.6a parity gate passed; the C-CLI code-equality gate passed (new batched CLI
  placement reproduces 72,000 old rows exactly); pilots running or queued (HNSW done). Analyzer `a13/a13_analyze.py`.
  Skeleton: [results/RESULTS_A13_SCALE_100M.md](results/RESULTS_A13_SCALE_100M.md); feasibility evidence
  [a13/A13_CLI_FEASIBILITY_NOTE.md](a13/A13_CLI_FEASIBILITY_NOTE.md).

Both skeletons are filled only after two-analyzer agreement.

## Engineering notes (beside their code)
- [a9/A9_ENGINEERING.md](a9/A9_ENGINEERING.md): the cross-dataset study's pipeline.
- [a10/A10_2_ENGINEERING.md](a10/A10_2_ENGINEERING.md): memory-budget evaluation.
- [a10/A10_3_ENGINEERING.md](a10/A10_3_ENGINEERING.md): the multi-node server runs (also used by A14.3).
- [a13/A13_ENGINEERING.md](a13/A13_ENGINEERING.md): the 100M plan, resume across jobs, parallel evaluation, CLI arms.

## Cross-checks
- [crosschecks/A14_CROSS_CHECK_REQUEST.md](crosschecks/A14_CROSS_CHECK_REQUEST.md): A14.1, A14.2, A14.4 agreed; A14.3
  pending.
- Earlier checks are recorded in each results document's status line and in the PostgreSQL repository
  (`docs/research/`).
