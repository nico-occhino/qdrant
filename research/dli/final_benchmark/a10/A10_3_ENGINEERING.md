# A10.3 multi-node engineering (PREREGISTRATION.md §A10.3)

Started 2026-12-02 at the author's request. Feasibility gate due **2026-12-14**; if it is not met, A10.3 falls back to
the frozen local-shard design.

## Milestones

| # | Item (A10.3 "What this needs") | Status |
|---|---|---|
| M1 | Server build: `qdrant` with `--features dli-research` (root feature forwards to `storage` and `collection`) | code done |
| M2 | Research collection setting at creation: `CreateCollection.dli_experimental` | code done |
| M3 | Budget through the API: `SearchParams.dli_budget`, REST and gRPC (internal forwarding included) | code done |
| M4 | Work in the response: `HardwareUsage.dli_scored`, summed over shards | code done |
| M5 | Per-node DLI telemetry (publications, failures, learned queries, fallbacks); harness S-shard reference and its config dump; REST driver | done; local tests pass (below) |
| M6 | Multi-node PBS job (Raft bootstrap from `$PBS_NODEFILE`), then the 2-node gate on the 100K smoke plan | next |

## Design decisions (and where they differ from the A10.3 wording)

- **M2. The DLI config travels as JSON text.** `CreateCollection` derives `Eq` and `Hash`, which
  `DliExperimentalConfig` cannot. The field holds the config's JSON; it is parsed and validated (`parse_dli_experimental`)
  when the internal collection config is built, both on the TableOfContent path and in the consensus state machine.
  Raft carries the text to every peer, and each new LocalShard activates the DLI (`activate_configured_dli`). The
  field exists only in `dli-research` builds; the public API of a default build is unchanged.
- **M3. The request carries the budget only, not the policy.** The routing policy is already a collection setting
  (`DliExperimentalConfig.routing_policy`), and each A10.3 job runs one fixed arm, so a per-request policy adds
  nothing. This narrows "a research field in SearchParams carrying the DLI budget and policy" to the budget. The DLI
  search path still rejects (exact fallback) any other non-default search parameter.
  - `dli_budget` is a plain (not feature-gated) `SearchParams` field and gRPC field 7, ignored unless the collection
    runs the DLI, because `SearchParams` lives in `segment`, below the feature boundary.
- **M4. Work is a hardware-usage metric.** "Work is the sum of the per-shard counters returned in a research response
  field": the field is `usage.hardware.dli_scored` (REST) / `HardwareUsage.dli_scored = 12` (gRPC), a new
  `HwMetric::DliScored`. Qdrant already sums hardware usage over local and remote shards (remote shards return it over
  internal gRPC), so the coordinator's response carries the cluster total. Requires `service.hardware_reporting: true`.
  - **Its value is the harness's `scored_total`** (`original_scored + plain_scored`, plus the quantized and
    filtered-exact counters, which are zero in A10.3) from the request's route trace. A request with `dli_budget`
    is always traced.
  - **It is added only when the learned answer is returned.** An exact fallback adds nothing; the driver requires zero
    fallbacks (telemetry, M5), so a fallback can never be mistaken for cheap learned work.

## Gate (frozen, A10.3)

By 2026-12-14: a 2-node PBS job runs the research server, creates a 2-shard DLI collection, ingests the 100K smoke
plan, and at the exhaustive budget (a) G1 known answer 1.0 equal to the in-process harness on the same plan, and
(b) the summed `dli_scored` equal to the in-process 2-shard total on the same queries.

## Further changes found necessary while testing (2026-12-02/03)

- **Several DLI shards.** `configure_dli_experimental` required `shard_number == 1`. Everything it builds is per
  LocalShard (maintenance, search config, `dli_hierarchy.json` in the shard directory), so the condition is now
  replication factor 1 only; replicas, and with them shard transfer and replica recovery, remain unsupported.
- **Fallback work is counted.** A shard with only the Plain buffer (fewer points than the buffer capacity, e.g.
  every shard in batch 0) cannot route; the server answers by exact native search. With `dli_budget` set, that
  search is profiled and its scored vectors are added to `DliScored`, so the work is the vectors actually scored.
  Its fallback reason is now `no_learned_member` (it was the generic `topology`). The reference and the driver allow
  only `no_learned_member` and `no_learned_bucket` (the budget selects only the Plain buffer); any other fallback
  fails the run.
- **Settling as the harness does.** DLI maintenance does not re-observe after a run, so the harness calls
  `observe` itself while settling. The driver triggers the same observation through the API with a no-op delete by
  filter (`has_id: [0]`, never a point id), which reaches every shard's updater.
- **One insert chunk = one request.** The harness applies each buffer-capacity chunk as one update; the driver does
  the same, which needs `service.max_request_size_mb` above the chunk's JSON size (about 40 MB for 5,000 768-d
  points).

## Local tests (synthetic plan: 20,000 random 768-d rows, 3 batches, 16 validation queries; pipeline checks only)

- **In-process reference, reproducibility.** Two runs of `dli_a10_3_reference` (DLI-best, 2 shards, budgets 500,
  1000, 2000, 5000, 2,000,000) in separate processes: all 240 rows equal on work and G1 recall; recall 30/30 at the
  exhaustive budget; batch 0 is the expected `no_learned_member` exact search (2,000 vectors per query); batches 1
  and 2 route with no fallback.
- **Local 2-node cluster** (research `qdrant` binary, `cluster.enabled`, 2 peers on one host, one shard per peer;
  queries sent to peer 1, which forwards to peer 2 over internal gRPC): `a10_3_driver.py` rows equal the in-process
  reference on all 240 rows, work (`usage.hardware.dli_scored`) and recall alike.
- **Suite.** The collection DLI/LMI/hardware tests pass (61).

## Main runs (started 2026-12-04, author: "start the A10.3 scripts")

The gate job (26249143, resubmitted as 26270001 with `place=scatter`) checks the 100K smoke plan only. The frozen
estimands (Family D, 18) need the primary W1 plan, the test panel, both arms and S ∈ {1, 2, 4}. What was added:

| Piece | Where | State |
|---|---|---|
| HNSW work through the API: `HwMetric::VectorsScored` → `usage.hardware.vectors_scored` (gRPC `HardwareUsage` field 13), summed over shards like `dli_scored` | `segment_search.rs` (research builds), api, storage | done |
| Its definition equals the final benchmark's HNSW work: the per-segment `TaskScoringProfileGuard` count (graph traversal, entry points, plain scans; builds excluded) | `tests::hw_metrics::test_vectors_scored_equals_guarded_segment_search` | test passes (ef 30 and 100 with graph search forced, exact search; indexed segment plus unindexed tail) |
| The arm's server config from the harness itself (`DLI_A10_3_CONFIG_ONLY=1`, DLI-best or HNSW) | `dli_a10_3_reference` | done |
| Driver: `--arm hnsw` (optimizers concurrent, batch settles as `settle_static_optimizers` on every node; exact-search known-answer row; segment topology per batch), `--queries lo:hi`, `--timed` (warm + timed pass, answers asserted equal) | `a10_3_driver.py` | done |
| Gates: ledger, completeness, known answer, work recorded (no zero-work row), DLI route | `a10_3_run_gates.py` (+ tests) | done |
| Family D analysis (18; S = 8 reported as not run; query parts merged) | `a10_3_analyze.py` (+ tests) | done |
| Job | `pbs/a10_3_run.pbs` (S whole nodes, one CPU model checked across the job's nodes) | written |
| Synthetic plan for local pipeline tests | `a10_3_synthetic_plan.py` | done |

- **Why a new counter.** A11 found that its HNSW work field was zero: the process-wide `SCORING_SUCCESSES` counter
  counts only plain scans and only with `QDRANT_MEASURE_SCORING`; HNSW graph search records only the task-local
  guard. A request-scoped metric filled from that guard is what the primary's HNSW harness measured, and Qdrant sums
  it over local and remote shards.
- **One CPU model per job** is checked at start (the job stops otherwise). Across jobs (S = 1 against S = 4) the
  node type can differ unless the placement pins one cluster; that is an author decision (queue time against a
  latency confound), recorded with the submissions.

### Local end-to-end test of the main-run pipeline (2026-12-04)

Synthetic plan (`a10_3_synthetic_plan.py`: 12,000 random 768-d rows, 3 batches, 16 test queries), the research
server built from this tree, the harness's own arm config, the driver with `--timed`, then `a10_3_run_gates.py`:

| Arm | Nodes | Gates | Notes |
|---|---|---|---|
| HNSW | 1 | pass | graph used: ef 30/64/128 score 1,180/2,136/3,578 of 11,410 live; exact search scores 11,410; topology logged (plain tail + indexed segment) |
| HNSW | 2 | pass | exact search = 5,368 + 6,042 = 11,410 (summed over both shards); ef rows also 11,410: each ~5,700-point synthetic shard is below Qdrant's full-scan threshold, so Qdrant scans it (cannot occur at 1M: the smallest shard is ~25,000 points, W1 batch 0 at S = 4) |
| DLI-best | 1 | pass | no fallback outside `no_learned_member`/`no_learned_bucket` |
| DLI-best | 2 | pass | work summed over both shards; both shards publish |

Pipeline checks only; no measurement uses these numbers. Each shard runs Qdrant's own optimizer thresholds, so the
per-shard unindexed tail (A10.1 §3) can differ with S; it is logged per batch (`topology`) and reported with the
results.
