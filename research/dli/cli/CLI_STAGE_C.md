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

## What remains (C6)

- A harness path `DLI_P3_SYSTEM=cli` through the collection (a CLI collection replays the plan; one explicit step per
  batch; frontier and timed replay through `Collection::search` with `dli_budget`).
- A preregistered amendment before any data: what the collection-level CLI runs measure (latency on the production
  path; work compared with Stage B's), on which workloads and seeds, and the gates.
