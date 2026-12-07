# CLI Stage C: Jakubík's CLI at collection level in Qdrant

Started 2026-12-03 at the author's request ("the collection-level CLI ... the job needs to be completed"). It raises
Stage B (CLI hosted in one appendable segment's LMI shell, driven directly by a test harness) to an ordinary Qdrant
collection, so that the CLI is used through Qdrant's collection, WAL and update paths, and its search latency can be
measured on the production search path. It changes no algorithm: the CLI core and its maintenance step are Stage B's.

## What was added

| Piece | Where |
|---|---|
| Features `cli-research` in `collection`, `storage` and the root crate (implies `dli-research` and `segment/cli-research`) | `Cargo.toml` files |
| Collection setting `cli_experimental` (`CliExperimentalConfig`: the CLI parameters and an optional `maintain_every_points`); `CreateCollection.cli_experimental` as JSON text, validated, carried by Raft | `config.rs`, `collection_meta_ops.rs`, consensus, TableOfContent |
| The shard's appendable segments are LMI shells (`Indexes::Lmi {}`) when the setting is present, at shard build and wherever the base segment config is derived | `CollectionConfigInternal::apply_cli_shell`, `LocalShard` build |
| The shard's maintenance owner `CliMaintenance`: `step` (attach on first use, then `cli_maintain`, under the segment write lock, then a flush); `observe` after every successful update (automatic cadence); diagnostics | `collection_manager/cli_maintenance.rs`, `UpdateTracker`, `CollectionUpdater` |
| Activation checks: no DLI on the same collection, replication factor 1, one dense Float16 cosine vector without `lmi_config`, no quantization or sparse vectors, one segment, `max_optimization_threads = 0` (no optimizer may rebuild the CLI segment); refused otherwise | `LocalShard::activate_configured_cli` |
| Request budget: `SearchParams.dli_budget` (Stage B's `hnsw_ef` mapping stays as the fallback); work: the vectors CLI scored, added to `HwMetric::DliScored` (`usage.hardware.dli_scored`, summed over shards) | `lmi_index/mod.rs` |
| Telemetry: `local.cli` per shard (attached, steps, running, buckets, last maintenance record, errors) | shard telemetry |
| Test hooks `local_cli_step_for_test`, `local_cli_diagnostics_for_test` | `ShardReplicaSet` |

## Design decisions

- **Maintenance is one critical section, as in Stage B.** The step holds the segment write lock for attach or
  maintain and the flush; updates and searches wait. The stall is recorded in each `MaintenanceRecord`. The four-phase
  commit protocol of the design note (train without a lock) is not implemented; this is declared.
- **Cadence.** The thesis cadence is one step per plan batch, called explicitly by the harness (as Stage B). For a
  plain server, `maintain_every_points` runs a step after the shell's live count has changed by at least that many
  points since the last step. Production cadences are out of scope.
- **The CLI is built from data.** As in Stage B, the first step builds the CLI over the points already written; until
  then the shell answers by exact search.
- **Recovery.** The shell persists its CLI state at every segment flush, before the "persisted" marker; on reopen the
  segment reloads it, and WAL replay re-applies later writes through the CLI before the maintenance owner is
  installed. A crash between a step and its flush reloads the previous generation, which is a valid CLI state.
- **Filters** take Qdrant's exact path, as in Stage B.

## Tests (`lib/collection/src/tests/lmi_lifecycle/cli_collection.rs`)

Through an ordinary `Collection` with 2 local shards, client updates and collection search:
1. **Lifecycle:** before the first step every shell answers by exact search; the first step builds a CLI on both
   shards; at an exhaustive budget the answer equals Qdrant's exact search and the work equals the live count; a small
   budget scores fewer vectors; after more inserts and deletes and a second step, still exact at the exhaustive budget
   and no deleted point returned.
2. **Reopen:** after `stop_gracefully` and `Collection::load`, every shard's CLI is reloaded, and answers and work
   are identical at three budgets; later writes go through the reloaded CLI.
3. **Automatic cadence:** with `maintain_every_points = 500`, three 500-point updates run at least two steps without
   an explicit call.
4. **Refusal:** a configuration with generic optimizer threads is refused with the CLI activation error.

The collection DLI/LMI/hardware suite still passes with `cli-research` on (64 tests including these 3), and the
default, `dli-research` and `cli-research` server builds compile.

## The collection-level workload and its equivalence with Stage B

`cli_collection_workload` (`dli_sisap_scaling_benchmark.rs`) is Stage B's protocol through the collection: per
batch, writes through the update path, one explicit maintenance step, the live set checked against the plan, then
every query at every budget through `Collection::search` with `dli_budget` (rows policy `cli_budget`, work from
`dli_scored`), and with `DLI_P3_TIMED=1` a warm pass and a timed pass (`timed_rows.jsonl`).

- **A finding: within one upsert, Qdrant orders new points by hash.** `upsert_points_impl` collects an operation's
  points into an `AHashMap` (randomised per process) and inserts the new ones in that order, so internal offsets
  differ between runs. The CLI's build reads points in offset order, so batched writes gave a different CLI on every
  run (two runs agreed on 640 of 864 rows). The harness therefore writes **one point per update, in plan order**, as
  Stage B does. Qdrant's upsert is not changed: every arm and every frozen result depends on it. A client that batches
  its writes gets a different, equally valid CLI instance; this is declared.
- **Equivalence (synthetic plan, 20,000 random 768-d rows, 3 batches, 16 validation queries, 18 budgets, b_max 500,
  MLP routing; a pipeline check):** two Stage C runs agree on all 864 rows, and Stage C equals Stage B's segment-level
  run on all 864 rows, work and G1 recall alike. The collection layer changes nothing in what CLI computes.
- **Cost of single-point writes:** about 0.35 ms per point locally (about 6 min per 1M points).

## What remains (C6): done since

- **Done.** The amendment (`PREREGISTRATION.md` A11, frozen 2026-12-03) and its jobs: the collection-level CLI
  timed on the production path (`RESULTS_A11_LATENCY.md`).
- **Added after Stage C.** The CLI in A12 and every Task 4.3 question (A14: filtered CLI route, research step
  endpoint, multi-node runs), crash injection (A15), snapshots and shard transfer (A16), and the 100M arms (A13.10:
  resume across jobs and parallel evaluation in `cli_collection_workload`).
