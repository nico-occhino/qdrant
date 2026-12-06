# Integration status: learned indexes in Qdrant and PostgreSQL (Tasks 4.1 and 4.2)

**As of 2026-12-06.** This document replaces `research/dli/FINAL_IMPLEMENTATION_STATUS.md` (a November record of the
DLI continuations, kept as history). It states what each integration does, the evidence behind each claim, and what
is not supported. Performance is not covered here; it is in the results documents (`dli/final_benchmark/RESULTS_*`).
The PostgreSQL column summarises the PostgreSQL repository (`postgresql-cli-20261128`, `native/*/README.md`,
`docs/research/`), which is the record for that engine.

## 1. Classification
- **Qdrant: research integration, feature-gated.** Static LMI, the dynamic learned index (E1, DLI-best) and the
  collection-level CLI (CLI, C-CLI) run inside Qdrant's own storage, write path, optimizer, persistence, search and
  cluster layers. They are enabled by build features (`lmi-training`, `dli-research`, `cli-research`) and by
  experimental collection settings passed as JSON text. A default build is unchanged and upstream-compatible.
- **PostgreSQL: research integration as native access methods** (`lmi`, `dli` with a temporal format, CLI) in
  PostgreSQL 18.6 with pgvector 0.8.7, with WAL logging, MVCC visibility, transactional publication and a planner cost
  estimator. Built from source for each runtime (since 6 Dec, inside a pinned container for the cluster).

## 2. Qdrant (Task 4.2)

| Capability | Static LMI | DLI (E1, DLI-best) | CLI / C-CLI (Stage C) |
|---|---|---|---|
| Index lives in Qdrant's segments, scored by Qdrant's scorer | yes (`Indexes::Lmi`) | yes (learned levels as segments, Plain buffer) | yes (an LMI shell segment hosts the CLI) |
| Built and maintained by the database | optimizer builds; DB samples, clusters, trains (libtorch) | automatic maintenance owner: compaction, publication, consolidation, vacuum | maintenance step (explicit, automatic cadence, or the research endpoint) |
| Configuration through the API | `lmi_config` on the vector | `dli_experimental` in `CreateCollection` (REST, gRPC, Raft) | `cli_experimental` in `CreateCollection` (REST, gRPC, Raft) |
| Request budget and work counter | `hnsw_ef` mapping | `SearchParams.dli_budget`; `usage.hardware.dli_scored` | the same |
| Filtered search | adaptive (exact or routed) | filtered DLI route (A10.1) | filtered CLI route (A14.4, 6 Dec) |
| Persistence and clean reopen | yes, without retraining; corrupt state rejected | yes; stale or corrupt state falls back and is reconstructed | yes; state persisted at every flush; torn state rejected on open |
| Snapshot / restore | tested (E2) | not tested | not tested |
| Multi-node cluster (one shard per node) | not tested | yes (A10.3: 19 runs, S = 1, 2, 4) | in progress (A14.3 gate) |
| Abrupt kill (SIGKILL) and restart | not tested | A15, in progress | A15, in progress |

**Evidence (tests and jobs):**
- Static LMI: 36 integration tests and the v1.19 patch series (`muni-integration-repo`); the v1.20 port reproduced
  9,980 of 9,980 result rows; segment suites `lmi_static_v120`, `lmi_shell_v120`, `lmi_training_v120`,
  `lmi_filtered_v120`.
- DLI: the DLI-filtered and collection suites (`collection --features testing,lmi-training,dli-research -- dli lmi`);
  the A10.3 feasibility gate (24,192 of 24,192 rows equal to the in-process reference on a 2-node cluster); every
  final-benchmark job's in-job gates (ledger, known answer, completeness).
- CLI: `lib/segment/tests/cli_segment.rs` (live set = visible points; exhaustive = brute force; reopen byte-identical;
  unflushed step invisible after reload; torn state refused), `lib/segment/tests/cli_filtered.rs` (filtered route =
  brute force at full width), `lib/collection/src/tests/lmi_lifecycle/cli_collection.rs` (collection lifecycle, exact
  reopen, automatic cadence, generic optimizers refused); a local server holding 2 shards equals the in-process
  2-shard harness on 384 of 384 rows (A14.3).
- Concurrency: one study (Tier A, the geometric DLI): 0 visibility violations with 1, 4 and 8 readers under a writer.

## 3. PostgreSQL (Task 4.1), from the PostgreSQL repository

| Capability | `lmi` (static) | `dli` (temporal) | CLI |
|---|---|---|---|
| Native access method, WAL-logged | yes | yes | yes |
| MVCC visibility, VACUUM, update/delete | yes | yes (tested) | yes (deferred cleanup) |
| Transactional publication | rebuild (REINDEX) | transactional selector; committed and interrupted publications recovered (tests) | transactional selector |
| Planner | default planner rejects it at full probes | cost estimator: chosen unforced at bounded budgets | as `dli` |
| Background maintenance | — | worker after commit (locked variant chosen) | out-of-process trainer |
| Trained publication survives restart | — | yes (6,000-vector gate, generation 1 → 2, 6 Dec) | — |
| Router identity with Qdrant | 0 ULP on 128 probes | routers importable (Q4 parity: identical results) | — |

Untested there (stated in `native/dli/README.md`): posting/directory corruption and mixed-generation fault injection,
long-running writer contention, search during maintenance. Open: the drained-buffer page leak fix is not re-measured;
filtered queries can underfill (costing stays conservative).

## 4. Not supported (limits of both integrations)
- **Qdrant scope:** one dense Float16 cosine vector per collection; no quantization, named multi-vectors or sparse
  vectors; a CLI collection keeps one segment with the generic optimizer disabled; replication factor 1.
- **Distributed lifecycle:** shard transfer, replication, resharding and cluster snapshots of DLI and CLI collections
  are not exercised (shards stay on their node).
- **Concurrency:** sustained concurrent service was not run (A12.1e deviation); the CLI maintenance step holds the
  segment write lock (the stall is measured, not reduced); PostgreSQL's writer p99 reached 4.3 s under maintenance.
- **API:** experimental settings are JSON text behind research features; no typed public API or OpenAPI schema.

## 5. What the thesis may claim
- A learned index (static and dynamic) and a continually learned index can be integrated as database-owned physical
  indexes in both a vector database and a relational database: built, maintained, persisted, recovered after a clean
  restart and searched through each engine's own paths, with filters, and (Qdrant) across a real multi-node cluster.
- Crash consistency under abrupt termination: only what A15 shows once complete (Qdrant), and the recovery tests the
  PostgreSQL repository lists. Nothing beyond the tested failure points.
- Not: production readiness, concurrent-service behaviour, or distributed lifecycle operations.

## 6. A15 crash injection (Qdrant)
In progress; protocol in `dli/final_benchmark/PREREGISTRATION.md` A15 (written before any trial). Results will be
added here with every trial.
