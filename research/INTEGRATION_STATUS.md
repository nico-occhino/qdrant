# Integration status: learned indexes in Qdrant and PostgreSQL (Tasks 4.1 and 4.2)

**As of 2026-12-07.** This document replaces `research/dli/history/FINAL_IMPLEMENTATION_STATUS.md` (a November record of the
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
  PostgreSQL 18.6 with pgvector 0.8.7, with WAL logging, MVCC visibility, transactional publication; a temporal planner
  cost estimator exists only on an unmerged engineering branch (§3). Built from source for each runtime (since 6 Dec, inside a pinned container for the cluster).

## 2. Qdrant (Task 4.2)

| Capability | Static LMI | DLI (E1, DLI-best) | CLI / C-CLI (Stage C) |
|---|---|---|---|
| Index lives in Qdrant's segments, scored by Qdrant's scorer | yes (`Indexes::Lmi`) | yes (learned levels as segments, Plain buffer) | yes (an LMI shell segment hosts the CLI) |
| Built and maintained by the database | optimizer builds; DB samples, clusters, trains (libtorch) | automatic maintenance owner: compaction, publication, consolidation, vacuum | maintenance step (explicit, automatic cadence, or the research endpoint) |
| Configuration through the API | `lmi_config` on the vector | `dli_experimental` in `CreateCollection` (REST, gRPC, Raft) | `cli_experimental` in `CreateCollection` (REST, gRPC, Raft) |
| Request budget and work counter | `hnsw_ef` mapping | `SearchParams.dli_budget`; `usage.hardware.dli_scored` | the same |
| Filtered search | adaptive (exact or routed) | filtered DLI route (A10.1) | filtered CLI route (A14.4, 6 Dec) |
| Persistence and clean reopen | yes, without retraining; corrupt state rejected | yes; stale or corrupt state falls back and is reconstructed | yes; state persisted at every flush; torn state rejected on open |
| Snapshot / restore | tested (E2) | yes (A16: collection and shard snapshots, also during writes; fixed 7 Dec) | yes (A16, the same tests) |
| Shard transfer between nodes (`move_shard`) | not tested | yes (A16: `snapshot` and `stream_records`, quiet and under writes, 4/4) | yes (A16, 4/4) |
| Multi-node cluster (one shard per node) | not tested | yes (A10.3: 19 runs, S = 1, 2, 4) | yes: 2-node gate equals the in-process reference on 24,192/24,192 rows for CLI and C-CLI (A14.3); main runs at S = 1, 2, 4 complete; results released 9 Dec (RESULTS_A14_3_DISTRIBUTED_CLI.md) |
| Abrupt kill (SIGKILL) and restart | not tested | yes (A15: 8/8 trials, incl. kills during publication) | yes (A15: CLI and C-CLI, 32/32 each, incl. kills during a step) |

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
  2-shard harness on 384 of 384 rows, and on MetaCentrum the 2-node gate equals the in-process reference on 24,192 of
  24,192 rows for both CLI and C-CLI (A14.3, jobs 26347786/89).
- Snapshots and shard transfer: `lib/collection/src/tests/lmi_lifecycle/snapshot_restore.rs` (collection snapshot and
  shard-snapshot restore equal the source on every answer, score and work count; snapshots during writes keep the
  learned topology) and the A16 two-node runs (section 7).
- Concurrency: one study (Tier A, the geometric DLI): 0 visibility violations with 1, 4 and 8 readers under a writer.

## 3. PostgreSQL (Task 4.1), from the PostgreSQL repository

| Capability | `lmi` (static) | `dli` (temporal) | CLI |
|---|---|---|---|
| Native access method, WAL-logged | yes | yes | yes |
| MVCC visibility, VACUUM, update/delete | yes | yes (tested) | yes (deferred cleanup) |
| Transactional publication | rebuild (REINDEX) | transactional selector; committed and interrupted publications recovered (tests) | transactional selector |
| Planner | default planner rejects it at full probes | research branch / Task 4.3 build: no temporal cost estimator; the index plan is forced and audited. A cost estimator chosen unforced at bounded budgets exists only on `engineering/dli-planner-20261124` (not merged) | its own generic cost estimate (`cli_scan.c`), not as `dli` |
| Background maintenance | — | research branch: external maintainer process, one per index. The in-server worker (locked variant, chosen after the five-pair study) exists only on the planner branch | out-of-process trainer |
| Trained publication survives restart | — | yes, for a disposable 6,000-vector local fixture (generation 2 after an immediate stop, 6 Dec); not tested at scale | — |
| Router identity with Qdrant | 0 ULP on 128 probes | routers importable (Q4 parity: identical results) | — |

Untested there (stated in `native/dli/README.md`): posting/directory corruption and mixed-generation fault injection,
long-running writer contention, search during maintenance.
- **Page leak (corrected 18 December):** the Task 4.3 build contains the drained-buffer fix (`b658474`, `c97983c`, `9400b52`), but no Task 4.3
  run switched it on, so E1 and DLI-best keep unreachable pages (2,039,405 at 10M before the fix; 11,082 on a local 60,000-row stream).
  An earlier version of this line said that the fix was only on the engineering branches. With reuse on (ArXiv, 1M) the index is 11–36%
  smaller, answers and work are identical and latency stays within 5%, so no rerun is needed. For DLI-best with deletes the build's fix was
  incomplete; the repair is on a separate PostgreSQL branch (`task43/PAGE_REUSE_RESULTS.md`).
- **Task 4.3 (updated 12 Dec):** all three released. M-PG (9 Dec); D-PG work (9 Dec) and latency under the
  preregistered fallback with a cross-cluster limitation, plus a descriptive single-cluster rerun (11 Dec); F-PG
  (11 Dec, 91 of 91 comparisons). Every check by Qdrant's independent analyzer. Cross-engine reading:
  `dli/final_benchmark/results/CROSS_ENGINE_TASK43.md`.
- **Robustness (local engineering tests on the sealed Task 4.3 build, 11 Dec; PostgreSQL
  `ENGINEERING_CRASH_WAL_TESTS_2026-12-11.md`):** crash recovery 100 of 100 trials, MVCC visibility 0 violations in
  3,200 reads under a writer and the maintainer, WAL consistency checking on a streaming standby passes. The 1M versions
  (A15-PG, A16-PG) were frozen by the author on 11 Dec. **A16-PG complete (12 Dec, 10/10):** streaming replicas
  with `wal_consistency_checking` replay with 0 inconsistencies and identical pages, and replicas and point-in-time
  recovery answer exactly as the primary, for every arm; a logical dump keeps rows but not learned state (a CLI index
  is not restored by `pg_restore`). **A15-PG** (crash injection at 1M): E1 and DLI-best 80/80 passed, the other arms
  running.
- Filtered queries can underfill (costing stays conservative).

*Column corrected 2026-12-07 from the PostgreSQL session's audit (PostgreSQL repository `5c343af`): two rows had
described the planner branch, which is not merged and not in the Task 4.3 build.*

## 4. Not supported (limits of both integrations)
- **Qdrant scope:** one dense Float16 cosine vector per collection; no quantization, named multi-vectors or sparse
  vectors; a CLI collection keeps one segment with the generic optimizer disabled; replication factor 1.
- **Distributed lifecycle:** shard transfer is tested (A16, two nodes on one machine); replication, resharding, partial
  snapshot recovery and cluster snapshots of DLI and CLI collections
  are not exercised (shards stay on their node).
- **Concurrency:** sustained concurrent service was not run (A12.1e deviation); the CLI maintenance step holds the
  segment write lock (the stall is measured, not reduced); PostgreSQL's writer p99 reached 4.3 s under maintenance.
- **API:** experimental settings are JSON text behind research features; no typed public API or OpenAPI schema.

## 5. What the thesis may claim
- A learned index (static and dynamic) and a continually learned index can be integrated as database-owned physical
  indexes in both a vector database and a relational database: built, maintained, persisted, recovered after a clean
  restart and searched through each engine's own paths, with filters, and (Qdrant) across a real multi-node cluster.
- Recovery from an abrupt process kill at the tested points (A15, Qdrant: no lost acknowledged write, correct answers
  after restart, maintenance resumes), and the recovery tests the PostgreSQL repository lists. Not power loss, not
  filesystem faults, not every interleaving.
- Snapshot, restore and shard transfer of DLI and CLI collections keep the learned index and every acknowledged write
  (A16); a snapshot of a DLI or CLI collection holds back segment updates while it copies (writes queue in the WAL).
- Not: production readiness, concurrent-service behaviour, replication or resharding.

## 6. A15 crash injection (Qdrant), 2026-12-06
**Result: every arm passes every trial under the protocol's criteria.** Protocol: `dli/final_benchmark/PREREGISTRATION.md`
A15 (written before any trial). Driver: `dli/final_benchmark/a10/crash_injection.py`. Trial records (every run, including
the superseded ones): `dli/final_benchmark/a15/<run>/trials.jsonl` and `summary.json`.
- **Setup.** One research server (`--features cli-research`, built from commit `13901809f`; binary sha256
  `e6190eab…`), local disk, SIGKILL then restart on the same storage. Collections configured as the harness's arms.
  Synthetic plans of `a10_3_synthetic_plan.py` (seed 1, 4 batches, 16 queries): 12,000 rows (plan sha256 `da7ca143…`)
  and, for DLI-best, 60,000 rows (`d7cb14f0…`).

| Arm | Plan | K1 after an acknowledged write | K2 during DLI maintenance | K3 during a CLI step (7 delays × 4 batches) | End of plan | Restart time |
|---|---|---|---|---|---|---|
| DLI-best | 60K | 4 / 4 | 4 / 4 (observed in every batch) | — | pass | 1.0–3.3 s |
| CLI (MLP routing) | 12K | 4 / 4 | — | 28 / 28 | pass | 0.4–1.1 s |
| C-CLI (centroid routing) | 12K | 4 / 4 | — | 28 / 28 | pass | ≤ 1.1 s |

In every trial: the server restarted and loaded the collection with no maintenance error (criterion 1), every write
acknowledged before the kill was present and nothing else (2), the learned search at the exhaustive budget had G1 recall
30 against Qdrant's exact search for every query (3), and the plan then completed with maintenance working (4).

**Earlier runs, kept and reported (`a15/*-strict`, `a15/dli-12k-run1-strict`):**
- **DLI-best, 12K plan:** K1 4/4 and end of plan passed, but K2 was never observed: maintenance finished before a
  once-per-write poll saw it. The driver then watched the maintenance state every 20 ms during each write, and the plan
  was enlarged to 60K so a publication lasts long enough to be killed. The kill point, not the criteria, changed.
- **First 60K DLI-best run and first CLI run, with a stricter checker than the protocol:** criterion 3 compared plain
  top-30 sets instead of the protocol's G1 recall. DLI-best passed 8/8 even so. CLI failed 5 of 32 trials, all on query
  8 at batches 0–1, where point 1593 (31st) and point 481 (30th) score 1.36·10⁻⁵ apart, below the G1 tie tolerance
  ε = 768·2⁻²⁴ ≈ 4.6·10⁻⁵: the CLI's exhaustive search and Qdrant's exact scorer break that tie differently. The failures
  begin exactly when the CLI is first built (K3 delays ≥ 200 ms in batch 0) and do not depend on the kill. The checker
  was corrected to the protocol's G1 definition and every arm was rerun; recovery and durability passed in every trial
  of every run.
- **One attempt did not start any trial:** the driver read `/readyz` as JSON and timed out on the first start.

**What it shows and what it does not.** The DLI and CLI integrations recover from an abrupt process kill at the tested
points (after acknowledged writes, during DLI publication, during a CLI maintenance step) with no lost acknowledged write
and correct answers. It does not test power loss or a kill of the operating system (the page cache survives a process
kill), filesystem faults, or every interleaving inside a publication; and it runs on synthetic plans of 12K–60K points.

## 7. A16 snapshots and shard transfer (Qdrant), 2026-12-07
**Result: two defects found and fixed in-process; then every cluster run passes every criterion (8/8).** Protocol:
`dli/final_benchmark/PREREGISTRATION.md` A16 (written before any cluster run). Records: `dli/final_benchmark/a16/`; results document `dli/final_benchmark/results/RESULTS_A16_SNAPSHOTS_TRANSFER.md`.
- **Defects (in-process tests, before the fixes).** (1) A DLI shard restored from a snapshot answered by exact search
  and would have retrained every level: the hierarchy descriptor (`dli_hierarchy.json`) was neither archived in shard
  snapshots nor moved on restore, and a stale one was left in a replaced shard. (2) A snapshot taken while writes
  arrived left its temporary segment in the shard (DLI 3 → 5 segments, CLI 1 → 2), outside the DLI hierarchy and
  against the CLI's one-segment design. The CLI's own state was already in its segment's file list, so a quiet CLI
  snapshot restored correctly before any fix.
- **Fixes (commit `b27b02a1c`).** The shard snapshot archives the descriptor from the active hierarchy, only if no
  publication happened during the copy (otherwise none, and the restored shard fails closed as before); the restored
  shard validates it as on any load. `LocalShard::move_data` moves it and `clear` removes a stale one. For DLI and CLI
  collections the snapshot holds back segment updates during the copy (writes are logged in the WAL and applied
  after), so the temporary segment stays empty and is dropped. Cost: writes stall for the length of the copy.
- **Cluster runs** (two research-server nodes on one machine; 2,700 live points, 32-d; one shard moved):

| Arm | Method | Writes during transfer | Transfer | Every acknowledged write present | G1 = 10 at the exhaustive budget | Learned routing on the target | Identical to the source |
|---|---|---|---|---|---|---|---|
| DLI | snapshot | no | 1.9 s | yes | yes | yes | yes (every answer, score, work count) |
| DLI | snapshot | 3,360 points | 3.9 s | yes | yes | yes | — |
| DLI | stream_records | no | 0.5 s | yes | yes | yes (hierarchy rebuilt) | not required |
| DLI | stream_records | 1,310 points | 0.5 s | yes | yes | yes | — |
| CLI | snapshot | no | 0.7 s | yes | yes | yes | yes |
| CLI | snapshot | 1,470 points | 0.9 s | yes | yes | yes | — |
| CLI | stream_records | no | 0.5 s | yes | yes | after the first step | not required |
| CLI | stream_records | 1,200 points | 0.5 s | yes | yes | after the first step | — |

**What it shows and what it does not.** With the `snapshot` method a DLI or CLI shard moves with its trained state
and answers exactly as before; with `stream_records` only the points move and the target builds its own learned index
(a CLI target answers by exact search until its first maintenance step). Qdrant logged one transient forwarding warning
at the target's promotion in two runs under writes, with no lost write. Not tested: replication factor > 1, resharding,
partial snapshot recovery, nodes on separate machines, large collections, and the length of the write stall a snapshot
of a large DLI or CLI collection causes.

