# The dynamic learned index (DLI) and the CLI in Qdrant: index

Back to [research/README.md](../README.md). The final benchmark has its own index:
[final_benchmark/README.md](final_benchmark/README.md). Folders are listed in the order the work happened. Statuses are
as recorded in each document; "historical" means a record kept as written, superseded by later work.

## Design and November development (12 – 28 November)
- **[design/](design/)**, the first design layer (12–17 Nov). Mostly historical: the integration as built is described
  in `../INTEGRATION_STATUS.md`.
  - [ADR_001_DLI_HIERARCHY_PLACEMENT.md](design/ADR_001_DLI_HIERARCHY_PLACEMENT.md): levels as Qdrant segments.
  - [ARCHITECTURE_COMPARISON.md](design/ARCHITECTURE_COMPARISON.md), [QDRANT_ARCHITECTURE_AUDIT.md](design/QDRANT_ARCHITECTURE_AUDIT.md).
  - Contracts: [DLI_SYSTEM_SPECIFICATION.md](design/DLI_SYSTEM_SPECIFICATION.md),
    [DLI_GENERATION_AND_PUBLICATION_SPEC.md](design/DLI_GENERATION_AND_PUBLICATION_SPEC.md),
    [DLI_COMPACTION_SPEC.md](design/DLI_COMPACTION_SPEC.md), [DLI_SEARCH_SPEC.md](design/DLI_SEARCH_SPEC.md),
    [DLI_RECOVERY_MATRIX.md](design/DLI_RECOVERY_MATRIX.md).
  - Context: [LITERATURE_AND_REFERENCE.md](design/LITERATURE_AND_REFERENCE.md),
    [MUNI_METHODOLOGY_COMPARISON.md](design/MUNI_METHODOLOGY_COMPARISON.md), [OPEN_QUESTIONS.md](design/OPEN_QUESTIONS.md).
- **[history/](history/)**, the continuation-by-continuation record. Historical.
  - [DEVELOPMENT_JOURNAL.md](history/DEVELOPMENT_JOURNAL.md) (the detailed DLI log; the project-wide account is
    `../DEVELOPMENT_JOURNAL.md`).
  - [TEST_MATRIX.md](history/TEST_MATRIX.md), [IMPLEMENTATION_REPORT.md](history/IMPLEMENTATION_REPORT.md),
    [FINAL_IMPLEMENTATION_STATUS.md](history/FINAL_IMPLEMENTATION_STATUS.md) (superseded by
    `../INTEGRATION_STATUS.md`).
  - Small studies: [SISAP23_300K_FIRST_RUN.md](history/SISAP23_300K_FIRST_RUN.md),
    [DLI_POST_UPDATE_STUDY.md](history/DLI_POST_UPDATE_STUDY.md),
    [DLI_CONTROLLED_MAINTENANCE_STUDY.md](history/DLI_CONTROLLED_MAINTENANCE_STUDY.md).

## Scaling and search optimisation at 10M (14 – 18 November)
- [sisap23_10m/](sisap23_10m/): the first complete 10M track
  ([SISAP23_10M_SCALING_STUDY.md](sisap23_10m/SISAP23_10M_SCALING_STUDY.md)), maintenance and query cost, size-tiered
  diagnostic.
- [search_optimization/](search_optimization/): numbered notes 01–10 and HYPOTHESES (storage, routing, scoring,
  release study, recall frontier, held-out diagnosis).
- [unified_architecture/](unified_architecture/): the architecture decision, quantization and partition studies, the
  [INDEPENDENT_CODE_AUDIT.md](unified_architecture/INDEPENDENT_CODE_AUDIT.md).
- [advanced_search/](advanced_search/): bounded controls and native quantized scoring.
- [selection_frontier/](selection_frontier/): candidate selection, and H-10M
  ([TEN_MILLION_VECTOR_ANALYSIS.md](selection_frontier/TEN_MILLION_VECTOR_ANALYSIS.md); the draft thesis section in
  `ten_million/`).
- [concurrency/CONCURRENT_WORKLOAD_REPORT.md](concurrency/CONCURRENT_WORKLOAD_REPORT.md): readers under a writer, 0
  visibility violations.

## Towards DLI-best (20 – 26 November)
| Folder | Protocol | Results | Status |
|---|---|---|---|
| [emma_path/](emma_path/) (E1, Sommerová-faithful) | [PREREGISTRATION.md](emma_path/PREREGISTRATION.md), [PHASE3_PREREGISTRATION.md](emma_path/PHASE3_PREREGISTRATION.md) | [RESULTS_PILOT.md](emma_path/RESULTS_PILOT.md), [RESULTS_10M.md](emma_path/RESULTS_10M.md), [MULTILEVEL_DIAGNOSIS.md](emma_path/MULTILEVEL_DIAGNOSIS.md) | complete |
| [static_qdrant_vs_dli/](static_qdrant_vs_dli/) | [PREREGISTRATION.md](static_qdrant_vs_dli/PREREGISTRATION.md), [DESIGN.md](static_qdrant_vs_dli/DESIGN.md) | [PILOT_RESULTS.md](static_qdrant_vs_dli/PILOT_RESULTS.md), [PILOT2_RESULTS.md](static_qdrant_vs_dli/PILOT2_RESULTS.md) | complete |
| [policy_replay/](policy_replay/) | [PREREGISTRATION.md](policy_replay/PREREGISTRATION.md) | [RESULTS_POLICY_REPLAY.md](policy_replay/RESULTS_POLICY_REPLAY.md) | final |
| [allocation_tiebreak/](allocation_tiebreak/) | [PREREGISTRATION.md](allocation_tiebreak/PREREGISTRATION.md) | [RESULTS_TIEBREAK.md](allocation_tiebreak/RESULTS_TIEBREAK.md) | final |
| [dli_best/](dli_best/) | [INTEGRATION_PILOT.md](dli_best/INTEGRATION_PILOT.md) | [RESULTS_INTEGRATION_PILOT.md](dli_best/RESULTS_INTEGRATION_PILOT.md) | complete |

Each folder also holds its REPRODUCE notes (where present), job scripts (`pbs/`) and derived data (`derived/`).

## The CLI (Jakubík's continually learned index), 23 November → now: [cli/](cli/)
- Specification: [CLI_SHARED_SPEC.md](cli/CLI_SHARED_SPEC.md) (shared with PostgreSQL) and
  [CLI_SPEC_QDRANT_RESPONSE.md](cli/CLI_SPEC_QDRANT_RESPONSE.md).
- Design in Qdrant: [CLI_QDRANT_DESIGN.md](cli/CLI_QDRANT_DESIGN.md) (Stages A–B) and [CLI_STAGE_C.md](cli/CLI_STAGE_C.md)
  (collection level).
- Pilot: [CLI_PILOT_PREREGISTRATION.md](cli/CLI_PILOT_PREREGISTRATION.md) and
  [RESULTS_CENTROID_CONTROL.md](cli/RESULTS_CENTROID_CONTROL.md).
- [CLI_PRIMARY_AMENDMENT_DRAFT.md](cli/CLI_PRIMARY_AMENDMENT_DRAFT.md) is superseded by A8 in the final benchmark.
- The CLI's results in the final benchmark are A8, A11, A14 and A16, listed in
  [final_benchmark/README.md](final_benchmark/README.md).
